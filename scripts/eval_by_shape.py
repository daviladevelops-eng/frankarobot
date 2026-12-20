"""Benchmark determinista forma por forma para Franka Universal Pick-and-Place (pro_v7)."""

from __future__ import annotations

import warp as wp
wp.config.enable_backward = False

import argparse
import contextlib
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.utils.math import combine_frame_transforms

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl as cli_args
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import add_common_play_args, apply_env_overrides, close_env, create_isaaclab_env, set_hydra_args

SHAPE_NAMES = [
    "Cube 5x5x5 cm",
    "Box 2.5x5x5 cm",
    "Bar 2.5x2.5x5 cm",
    "Thin Slab 1x5x5 cm",
    "Sphere r=2 cm",
    "Capsule r=2.5 h=10 cm",
    "Long Capsule r=2.5 h=20 cm",
    "Thin Rod r=1 h=20 cm",
    "Cylinder r=2.5 h=5.5 cm",
]


def _to_torch(x):
    return x.torch if hasattr(x, "torch") else x


def main():
    parser = argparse.ArgumentParser(description="Per-shape deterministic benchmark for Isaac-PickPlacePro-Franka.")
    add_common_play_args(parser, agent_default="rsl_rl_cfg_entry_point", agent_help="Agent cfg entry point.")
    parser.add_argument("--out_dir", default=r"C:\Users\davil\franka-universal-pickplace-rl\docs")
    parser.add_argument("--tol", type=float, default=0.05)
    parser.add_argument("--min_lift", type=float, default=0.04)
    parser.add_argument("--min_hand_dist", type=float, default=0.12)
    parser.add_argument("--max_speed", type=float, default=0.02)
    cli_args.add_rsl_rl_args(parser)
    add_launcher_args(parser)
    args_cli, _ = setup_preset_cli(parser, sys.argv[1:])
    set_hydra_args([])

    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    num_shapes = len(SHAPE_NAMES)
    assert args_cli.num_envs % num_shapes == 0, f"num_envs debe ser multiplo de {num_shapes}"
    per_shape = args_cli.num_envs // num_shapes

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed
        configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)

        env = create_isaaclab_env(
            args_cli.task, env_cfg, args_cli,
            convert_marl_to_single_agent=isinstance(env_cfg, DirectMARLEnvCfg),
        )
        cleanup.callback(lambda: close_env(env))
        env = wrap_rsl_rl_env(env, agent_cfg)

        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        runner.load(args_cli.checkpoint, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        task = env.unwrapped
        dev = task.device
        n = task.num_envs
        assert n == args_cli.num_envs, f"Esperaba {args_cli.num_envs} envs, pero hay {n}"
        robot = task.scene["robot"]
        obj = task.scene["object"]
        finger_ids = [i for i, name in enumerate(robot.body_names) if "finger" in name]

        obs, _ = env.reset()
        running = torch.ones(n, dtype=torch.bool, device=dev)
        min_z = torch.full((n,), float("inf"), device=dev)
        lifted_once = torch.zeros(n, dtype=torch.bool, device=dev)
        placed_ever = torch.zeros(n, dtype=torch.bool, device=dev)
        time_to_place = torch.full((n,), float("nan"), device=dev)
        ep_reward = torch.zeros(n, device=dev)
        last_err = torch.zeros(n, device=dev)
        oob = torch.zeros(n, dtype=torch.bool, device=dev)
        abnormal = torch.zeros(n, dtype=torch.bool, device=dev)

        with torch.inference_mode():
            for step in range(task.max_episode_length):
                t_sec = (step + 1) * task.step_dt

                # Medir ANTES de env.step() para capturar el estado real antes del auto-reset
                obj_pos = _to_torch(obj.data.root_pos_w)
                obj_spd = torch.linalg.norm(_to_torch(obj.data.root_lin_vel_w), dim=-1)
                cmd = task.command_manager.get_command("object_pose")
                des_pos, _ = combine_frame_transforms(
                    _to_torch(robot.data.root_pos_w), _to_torch(robot.data.root_quat_w), cmd[:, :3]
                )
                pos_err = torch.linalg.norm(obj_pos - des_pos, dim=1)
                tips = _to_torch(robot.data.body_pos_w)[:, finger_ids]
                hand_dist = torch.linalg.norm(tips.mean(dim=1) - obj_pos, dim=-1)

                torch.where(running, torch.minimum(min_z, obj_pos[:, 2]), min_z, out=min_z)
                lifted_once |= running & ((obj_pos[:, 2] - min_z) > args_cli.min_lift)
                settled = (
                    running
                    & lifted_once
                    & (pos_err < args_cli.tol)
                    & (obj_spd < args_cli.max_speed)
                    & (hand_dist > args_cli.min_hand_dist)
                )
                first_ok = settled & ~placed_ever
                placed_ever |= settled
                time_to_place = torch.where(first_ok, torch.full_like(time_to_place, t_sec), time_to_place)
                last_err = torch.where(running, pos_err, last_err)

                obs, step_rew, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                ep_reward += step_rew * running

                ended = running & dones.bool()
                if ended.any():
                    oob |= ended & task.termination_manager.get_term("object_out_of_bound")
                    abnormal |= ended & task.termination_manager.get_term("abnormal_robot")
                    running &= ~ended
                    if not running.any():
                        break

        # Agregar resultados por bloque contiguo de envs (spawn_multi_asset con random_choice=False)
        results = []
        print("\n| Shape | Envs | Strict Placed % | Final Err Median (cm) | Time to Place (s) | Drop/OOB % | Mean Reward |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for s_idx, s_name in enumerate(SHAPE_NAMES):
            a = s_idx * per_shape
            b = (s_idx + 1) * per_shape
            p_rate = 100.0 * placed_ever[a:b].float().mean().item()
            oob_rate = 100.0 * oob[a:b].float().mean().item()
            abn_rate = 100.0 * abnormal[a:b].float().mean().item()
            med_err_cm = 100.0 * last_err[a:b].median().item()
            ok_times = time_to_place[a:b][placed_ever[a:b]]
            med_time = ok_times.median().item() if ok_times.numel() > 0 else float("nan")
            m_rew = ep_reward[a:b].mean().item()
            row = {
                "shape": s_name,
                "envs": per_shape,
                "strict_placed_pct": round(p_rate, 2),
                "median_final_err_cm": round(med_err_cm, 2),
                "median_time_to_place_s": round(med_time, 2) if med_time == med_time else None,
                "oob_pct": round(oob_rate, 2),
                "abnormal_pct": round(abn_rate, 2),
                "mean_reward": round(m_rew, 2),
            }
            results.append(row)
            t_str = f"{med_time:.2f}" if med_time == med_time else "-"
            print(f"| {s_name} | {per_shape} | {p_rate:.1f}% | {med_err_cm:.2f} | {t_str} | {oob_rate:.1f}% | {m_rew:.1f} |")

        overall = {
            "total_envs": n,
            "strict_placed_pct": round(100.0 * placed_ever.float().mean().item(), 2),
            "median_final_err_cm": round(100.0 * last_err.median().item(), 2),
            "median_time_to_place_s": round(time_to_place[placed_ever].median().item(), 2) if placed_ever.any() else None,
            "oob_pct": round(100.0 * oob.float().mean().item(), 2),
            "abnormal_pct": round(100.0 * abnormal.float().mean().item(), 2),
            "mean_reward": round(ep_reward.mean().item(), 2),
        }
        print(
            f"| **ALL 9 SHAPES (Overall)** | **{n}** | **{overall['strict_placed_pct']:.1f}%** | "
            f"**{overall['median_final_err_cm']:.2f}** | **{overall['median_time_to_place_s']:.2f}** | "
            f"**{overall['oob_pct']:.1f}%** | **{overall['mean_reward']:.1f}** |"
        )

        os.makedirs(args_cli.out_dir, exist_ok=True)
        json_path = os.path.join(args_cli.out_dir, "benchmark_by_shape.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"checkpoint": args_cli.checkpoint, "overall": overall, "per_shape": results}, f, indent=2)

        # Grafica PNG por forma
        order = sorted(results, key=lambda r: r["strict_placed_pct"])
        names = [r["shape"] for r in order]
        pcts = [r["strict_placed_pct"] for r in order]
        errs = [r["median_final_err_cm"] for r in order]
        colors = ["#10b981" if p >= 90 else "#2563eb" if p >= 80 else "#f59e0b" if p >= 65 else "#ef4444" for p in pcts]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=160, sharey=True)
        fig.patch.set_facecolor("#ffffff")
        for ax in (ax1, ax2):
            ax.set_facecolor("#f8fafc")
            ax.grid(axis="x", alpha=0.3, linestyle="--")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

        bars1 = ax1.barh(names, pcts, color=colors, edgecolor="#0f172a", linewidth=0.4)
        ax1.set_xlim(0, 108)
        ax1.axvline(overall["strict_placed_pct"], color="#0f172a", linestyle="--", linewidth=1.2,
                    label=f"Overall: {overall['strict_placed_pct']:.1f}%")
        for b, p in zip(bars1, pcts):
            ax1.text(min(p + 1.5, 101), b.get_y() + b.get_height()/2, f"{p:.1f}%", va="center", fontsize=9, fontweight="bold")
        ax1.set_xlabel("Strict Placed Success Rate (%)")
        ax1.set_title("Success Rate by Object Shape\n(lift>4cm, dist<5cm, speed<2cm/s, hand>12cm)")
        ax1.legend(loc="lower right")

        bars2 = ax2.barh(names, errs, color="#64748b", edgecolor="#0f172a", linewidth=0.4)
        ax2.axvline(5.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Tolerance (5.0 cm)")
        for b, e in zip(bars2, errs):
            ax2.text(e + 0.15, b.get_y() + b.get_height()/2, f"{e:.2f} cm", va="center", fontsize=9)
        ax2.set_xlabel("Median Final Position Error (cm)")
        ax2.set_title("Placement Precision by Shape\n(Lower is Better)")
        ax2.legend(loc="lower right")

        fig.suptitle(
            f"Franka Universal Pick-and-Place (pro_v7) — Deterministic Benchmark ({n} episodes, 100/shape)",
            fontsize=13, fontweight="bold", y=0.97
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        png_path = os.path.join(args_cli.out_dir, "benchmark_by_shape.png")
        fig.savefig(png_path, dpi=160)
        print(f"\nGuardado: {png_path}")
        print(f"Guardado: {json_path}")


if __name__ == "__main__":
    main()
