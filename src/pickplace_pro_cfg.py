"""Franka Pick-and-Place Pro: config unica, limpia, con fisica corregida y multiples formas."""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim import MeshCuboidCfg, MeshCylinderCfg
from isaaclab.utils import clone, configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_tasks.utils import PresetCfg

from ... import lift_env_cfg as lift
from .agents.rsl_rl_ppo_cfg import FrankaPPORunnerCfg
from .franka_env_cfg import FINGER_SENSORS, GRASPABLE_OBJECT_PREGRASPS, THUMB_SENSOR, FrankaLiftEnvCfg
from .pickplace_pro_rewards import (
    carry_to_goal_sticky,
    gripper_top_down,
    lift_object,
    placed_settled,
    reach_object,
    retreat_to_home,
    table_clearance_penalty,
)

# Cambia solo esta linea para subir dificultad de formas:
#   "cubes"         -> cubos de 4, 5 y 6 cm
#   "simple_shapes" -> cubo 5 cm, cubo 4 cm, caja rectangular y capsula (recomendado)
#   "all_shapes"    -> las 8 formas de Isaac Lab (incluye esfera, placa delgada y barras largas)
SHAPE_SET = "all_shapes"


def _select_shapes(shape_set: str):
    if shape_set == "cubes":
        sizes = (0.04, 0.05, 0.06)
        shapes = [MeshCuboidCfg(size=(s, s, s), **lift.OBJECT_PHYSICS) for s in sizes]
        extra_grasps = [
            (clone(MeshCuboidCfg(size=(s, s, s), **lift.OBJECT_PHYSICS)), s / 2 + 0.001, (0.0, 0.0, 0.0, 1.0))
            for s in sizes
            if s != 0.05
        ]
        return shapes, extra_grasps

    if shape_set == "simple_shapes":
        # 0 = cubo 5x5x5 cm, 1 = caja rectangular 2.5x5x5 cm + cubo 4x4x4 cm + cilindro real r=2.5 h=5.5 cm
        shapes = [clone(GRASPABLE_OBJECT_PREGRASPS[i][0]) for i in (0, 1)]
        cube_4 = MeshCuboidCfg(size=(0.04, 0.04, 0.04), **lift.OBJECT_PHYSICS)
        cyl = MeshCylinderCfg(radius=0.025, height=0.055, **lift.OBJECT_PHYSICS)
        shapes.extend([cube_4, cyl])
        extra_grasps = [
            (clone(cube_4), 0.021, (0.0, 0.0, 0.0, 1.0)),
            (clone(cyl), 0.026, (0.0, 0.0, 0.0, 1.0)),
        ]
        return shapes, extra_grasps

    if shape_set == "all_shapes":
        shapes = [clone(s) for s, _, _ in GRASPABLE_OBJECT_PREGRASPS]
        shapes.append(MeshCylinderCfg(radius=0.025, height=0.055, **lift.OBJECT_PHYSICS))
        return shapes, []

    raise ValueError(f"SHAPE_SET desconocido: {shape_set}")


@configclass
class FrankaPickPlaceProEnvCfg(FrankaLiftEnvCfg):
    """Mismas observaciones/acciones que robust1 (compatible con model_26500.pt), fisica y conducta corregidas."""

    def __post_init__(self):
        super().__post_init__()

        # 1) Fisica corregida: gravedad completa, sin curriculo del Lift, inercia realista (antes era +0.01!).
        self.curriculum = None
        self.events.variable_gravity.params["gravity_distribution_params"] = (
            [0.0, 0.0, -9.81],
            [0.0, 0.0, -9.81],
        )
        self.events.object_physics_inertia.params["inertia_distribution_params"] = (0.0001, 0.0003)

        # Friccion amplia del objeto (buena generalizacion entre materiales)
        mat = self.events.object_physics_material.params
        mat["static_friction_range"] = [0.35, 1.2]
        mat["dynamic_friction_range"] = [0.35, 1.2]

        # 2) Limites de seguridad del objeto
        self.terminations.object_out_of_bound.params["in_bound_range"] = {
            "x": (-1.5, 0.5),
            "y": (-2.0, 2.0),
            "z": (0.15, 2.0),
        }

        # 3) Arranque sobre la mesa (sin spawn en la mano)
        reset_terms = self.events.conditional_reset.params["terms"]
        reset_terms.pop("reset_object_to_target", None)
        reset_terms["reset_object"].params["pose_range"] = {
            "x": [-0.2, 0.2],
            "y": [-0.05, 0.25],
            "z": [0.0, 0.12],
            "roll": [0.0, 0.0],
            "pitch": [0.0, 0.0],
            "yaw": [-3.14, 3.14],
        }

        # 4) Formas variadas segun SHAPE_SET
        shapes, extra_grasps = _select_shapes(SHAPE_SET)
        for name in ("shapes", "default"):
            getattr(self.scene.object.spawn, name).assets_cfg = [clone(s) for s in shapes]
        # reset_object_to_target desactivado: admite cualquier forma (cilindros, cajas, etc.)

        # 5) Meta sobre la mesa (separada del arranque, 1 sola por episodio)
        ranges = self.commands.object_pose.ranges
        ranges.pos_x = (0.35, 0.65)
        ranges.pos_y = (0.05, 0.30)
        ranges.pos_z = (0.28, 0.29)
        ranges.roll = (0.0, 0.0)
        ranges.pitch = (0.0, 0.0)
        ranges.yaw = (0.0, 0.0)
        self.commands.object_pose.resampling_time_range = (100.0, 100.0)

        # 6) Ruido + latencia ligera (0-33 ms) en percepcion para mejor robustez
        obs = self.observations
        obs.policy.object_quat_b.noise = Unoise(n_min=-0.02, n_max=0.02)
        obs.policy.object_quat_b.delay_min_lag = 0
        obs.policy.object_quat_b.delay_max_lag = 1
        obs.proprio.joint_pos.noise = Unoise(n_min=-0.01, n_max=0.01)
        obs.proprio.joint_vel.noise = Unoise(n_min=-0.05, n_max=0.05)
        obs.proprio.hand_tips_state_b.noise = Unoise(n_min=-0.005, n_max=0.005)
        obs.perception.object_point_cloud.noise = Unoise(n_min=-0.003, n_max=0.003)
        obs.perception.object_point_cloud.delay_min_lag = 0
        obs.perception.object_point_cloud.delay_max_lag = 1

        # 7) Recompensas corregidas (agarre top-down, elevacion segura, suavidad y retorno a home)
        self.rewards.success.params["rot_std"] = None
        self.rewards.success.weight = 1.0
        if self.rewards.orientation_tracking is not None:
            self.rewards.orientation_tracking.weight = 0.0

        self.rewards.action_rate.weight = -0.001
        self.rewards.joint_vel.weight = -0.001

        self.rewards.reach_object = RewTerm(
            func=reach_object,
            weight=2.0,
            params={"std": 0.1, "asset_cfg": SceneEntityCfg("robot", body_names=".*finger")},
        )
        self.rewards.reach_wide = RewTerm(
            func=reach_object,
            weight=1.0,
            params={"std": 0.5, "asset_cfg": SceneEntityCfg("robot", body_names=".*finger")},
        )
        self.rewards.lift_object = RewTerm(
            func=lift_object,
            weight=2.5,
            params={"minimal_lift": 0.03, "std": 0.06},
        )
        self.rewards.carry_to_goal = RewTerm(
            func=carry_to_goal_sticky,
            weight=8.0,
            params={"std": 0.3, "minimal_lift": 0.05, "command_name": "object_pose"},
        )
        self.rewards.placed = RewTerm(
            func=placed_settled,
            weight=15.0,
            params={
                "tol": 0.05,
                "minimal_lift": 0.04,
                "command_name": "object_pose",
                "thumb_name": THUMB_SENSOR,
                "finger_names": FINGER_SENSORS,
                "sensor_names": FINGER_SENSORS + [THUMB_SENSOR],
                "hand_cfg": SceneEntityCfg("robot", body_names=".*finger"),
                "min_hand_dist": 0.12,
                "max_speed": 0.02,
            },
        )
        self.rewards.retreat_to_home = RewTerm(
            func=retreat_to_home,
            weight=8.0,
            params={
                "tol": 0.05,
                "minimal_lift": 0.04,
                "std": 2.5,
                "command_name": "object_pose",
                "thumb_name": THUMB_SENSOR,
                "finger_names": FINGER_SENSORS,
                "sensor_names": FINGER_SENSORS + [THUMB_SENSOR],
                "max_speed": 0.02,
            },
        )
        self.rewards.gripper_top_down = RewTerm(
            func=gripper_top_down,
            weight=0.6,
            params={"hand_cfg": SceneEntityCfg("robot", body_names="panda_hand")},
        )
        # Mesa top surface = 0.255 m -> mantener eslabones y muneca al menos 5 cm arriba (0.305 m)
        self.rewards.table_clearance = RewTerm(
            func=table_clearance_penalty,
            weight=-5.0,
            params={
                "min_z": 0.305,
                "body_cfg": SceneEntityCfg("robot", body_names=["panda_link[2-6]", "panda_hand"]),
            },
        )

    def play_mode(self):
        super().play_mode()
        for group in (self.observations.policy, self.observations.proprio, self.observations.perception):
            group.enable_corruption = True


@configclass
class FrankaPickPlaceProPPORunnerCfg(PresetCfg):
    """Mismo PPO, con nombre de experimento limpio."""

    default = replace(FrankaPPORunnerCfg().default, experiment_name="pickplace_pro_franka", algorithm=replace(FrankaPPORunnerCfg().default.algorithm, schedule="fixed", learning_rate=5e-5, entropy_coef=0.0005))

