"""Recompensas limpias y comentadas para Franka Pick-and-Place Pro."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils import index_fill_
from isaaclab.utils.math import combine_frame_transforms, quat_apply

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _to_torch(x):
    """Devuelve el tensor de PyTorch tanto para vistas Warp/Newton (.torch) como tensores normales."""
    return x.torch if hasattr(x, "torch") else x


def reach_object(
    env: ManagerBasedRLEnv,
    std: float,
    asset_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Premia acercar el punto medio de los dedos al centro del objeto."""
    asset = env.scene[asset_cfg.name]
    obj = env.scene[object_cfg.name]
    tips = _to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids]
    center = tips.mean(dim=1)
    dist = torch.linalg.norm(center - _to_torch(obj.data.root_pos_w), dim=-1)
    return 1.0 - torch.tanh(dist / std)


def gripper_top_down(
    env: ManagerBasedRLEnv,
    hand_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="panda_hand"),
) -> torch.Tensor:
    """Premia que la pinza (eje +Z de panda_hand) apunte verticalmente hacia abajo (eje -Z global)."""
    robot = env.scene[hand_cfg.name]
    hand_quat = _to_torch(robot.data.body_quat_w)[:, hand_cfg.body_ids].reshape(env.num_envs, 4)
    z_local = torch.zeros((env.num_envs, 3), device=env.device)
    z_local[:, 2] = 1.0
    z_world = quat_apply(hand_quat, z_local)
    # 1.0 cuando apunta directo hacia abajo, 0.0 cuando esta horizontal o hacia arriba
    align = (-z_world[:, 2]).clamp(min=0.0)
    return align


def table_clearance_penalty(
    env: ManagerBasedRLEnv,
    min_z: float,
    body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["panda_link[2-6]", "panda_hand"]),
) -> torch.Tensor:
    """Penaliza (valor positivo * peso negativo) si codo, muneca o mano bajan demasiado cerca de la mesa."""
    robot = env.scene[body_cfg.name]
    body_z = _to_torch(robot.data.body_pos_w)[:, body_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3]
    violation = (min_z - body_z).clamp(min=0.0)
    return violation.sum(dim=1)


class lift_object(ManagerTermBase):
    """Premia elevar el objeto respecto a su altura minima (reposo en mesa) del episodio."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.min_z = torch.full((env.num_envs,), float("inf"), device=env.device)

    def reset(self, env_ids=None):
        index_fill_(self.min_z, env_ids, float("inf"))

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        minimal_lift: float,
        std: float,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ) -> torch.Tensor:
        z = _to_torch(env.scene[object_cfg.name].data.root_pos_w)[:, 2]
        torch.minimum(self.min_z, z, out=self.min_z)
        return torch.tanh((z - self.min_z - minimal_lift).clamp(min=0.0) / std)


class carry_to_goal_sticky(ManagerTermBase):
    """Premia acercar el objeto a la meta una vez que ya fue levantado al menos una vez."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.min_z = torch.full((env.num_envs,), float("inf"), device=env.device)
        self.lifted_once = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        index_fill_(self.min_z, env_ids, float("inf"))
        index_fill_(self.lifted_once, env_ids, False)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        std: float,
        minimal_lift: float,
        command_name: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ) -> torch.Tensor:
        robot = env.scene[asset_cfg.name]
        obj_pos = _to_torch(env.scene[object_cfg.name].data.root_pos_w)
        torch.minimum(self.min_z, obj_pos[:, 2], out=self.min_z)
        self.lifted_once |= (obj_pos[:, 2] - self.min_z) > minimal_lift
        command = env.command_manager.get_command(command_name)
        des_pos_w, _ = combine_frame_transforms(
            _to_torch(robot.data.root_pos_w), _to_torch(robot.data.root_quat_w), command[:, :3]
        )
        dist = torch.linalg.norm(obj_pos - des_pos_w, dim=1)
        return (1.0 - torch.tanh(dist / std)) * self.lifted_once.float()


class placed_settled(ManagerTermBase):
    """1 cuando el objeto fue levantado con pinza, esta quieto en la meta y la mano ya se aparto."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.min_z = torch.full((env.num_envs,), float("inf"), device=env.device)
        self.grasped_lift = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        index_fill_(self.min_z, env_ids, float("inf"))
        index_fill_(self.grasped_lift, env_ids, False)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        tol: float,
        minimal_lift: float,
        command_name: str,
        thumb_name: str,
        finger_names: list[str],
        sensor_names: list[str],
        hand_cfg: SceneEntityCfg,
        min_hand_dist: float,
        max_speed: float,
        contact_threshold: float = 0.01,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ) -> torch.Tensor:
        from ... import mdp

        robot = env.scene[asset_cfg.name]
        obj = env.scene[object_cfg.name]
        obj_pos = _to_torch(obj.data.root_pos_w)
        speed = torch.linalg.norm(_to_torch(obj.data.root_lin_vel_w), dim=-1)
        torch.minimum(self.min_z, obj_pos[:, 2], out=self.min_z)

        grasp = mdp.contacts(env, contact_threshold, thumb_name, finger_names)
        self.grasped_lift |= ((obj_pos[:, 2] - self.min_z) > minimal_lift) & grasp

        command = env.command_manager.get_command(command_name)
        des_pos_w, _ = combine_frame_transforms(
            _to_torch(robot.data.root_pos_w), _to_torch(robot.data.root_quat_w), command[:, :3]
        )
        dist = torch.linalg.norm(obj_pos - des_pos_w, dim=1)
        touching = mdp.contact_count(env, contact_threshold, sensor_names) > 0.0
        tips = _to_torch(robot.data.body_pos_w)[:, hand_cfg.body_ids]
        hand_dist = torch.linalg.norm(tips.mean(dim=1) - obj_pos, dim=-1)

        ok = (dist < tol) & self.grasped_lift & ~touching & (hand_dist > min_hand_dist) & (speed < max_speed)
        return ok.float()


class retreat_to_home(ManagerTermBase):
    """Una vez colocado y soltado el objeto en la meta, premia volver a la postura inicial segura (home)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.min_z = torch.full((env.num_envs,), float("inf"), device=env.device)
        self.grasped_lift = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        index_fill_(self.min_z, env_ids, float("inf"))
        index_fill_(self.grasped_lift, env_ids, False)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        tol: float,
        minimal_lift: float,
        std: float,
        command_name: str,
        thumb_name: str,
        finger_names: list[str],
        sensor_names: list[str],
        max_speed: float,
        contact_threshold: float = 0.01,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        arm_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names="panda_joint[1-6]"),
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ) -> torch.Tensor:
        from ... import mdp

        robot = env.scene[asset_cfg.name]
        obj = env.scene[object_cfg.name]
        obj_pos = _to_torch(obj.data.root_pos_w)
        speed = torch.linalg.norm(_to_torch(obj.data.root_lin_vel_w), dim=-1)
        torch.minimum(self.min_z, obj_pos[:, 2], out=self.min_z)

        grasp = mdp.contacts(env, contact_threshold, thumb_name, finger_names)
        self.grasped_lift |= ((obj_pos[:, 2] - self.min_z) > minimal_lift) & grasp

        command = env.command_manager.get_command(command_name)
        des_pos_w, _ = combine_frame_transforms(
            _to_torch(robot.data.root_pos_w), _to_torch(robot.data.root_quat_w), command[:, :3]
        )
        dist = torch.linalg.norm(obj_pos - des_pos_w, dim=1)
        touching = mdp.contact_count(env, contact_threshold, sensor_names) > 0.0
        settled = (dist < tol) & self.grasped_lift & ~touching & (speed < max_speed)

        arm_pos = _to_torch(robot.data.joint_pos)[:, arm_cfg.joint_ids]
        home_pos = _to_torch(robot.data.default_joint_pos)[:, arm_cfg.joint_ids]
        joint_err = torch.linalg.norm(arm_pos - home_pos, dim=-1)
        return (1.0 - torch.tanh(joint_err / std)) * settled.float()
