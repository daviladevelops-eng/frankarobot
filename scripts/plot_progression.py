import glob
import os
import sys

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("FALTA_MATPLOTLIB")
    sys.exit(2)

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

log_root = r"C:\Users\davil\IsaacLab\logs\rsl_rl\pickplace_pro_franka"
out_png = r"C:\Users\davil\franka-universal-pickplace-rl\docs\training_progression.png"

runs_meta = [
    ("pro_v1", "pro_v1 (4 shapes, physics fix)",      "#64748b", "-",  1.8, 1.0),
    ("pro_v2", "pro_v2 (reward hack -> rollback)",     "#ef4444", "--", 1.5, 0.85),
    ("pro_v3", "pro_v3 (balanced rewards)",            "#10b981", "-",  2.0, 1.0),
    ("pro_v4", "pro_v4 (40% capsule -> rollback)",     "#f97316", "--", 1.5, 0.85),
    ("pro_v5", "pro_v5 (real cylinder + lr=5e-5)",     "#2563eb", "-",  2.4, 1.0),
    ("pro_v6", "pro_v6 (all 9 shapes, phase 1)",       "#8b5cf6", "-",  2.0, 1.0),
    ("pro_v7", "pro_v7 (all 9 shapes, final)",         "#06b6d4", "-",  2.4, 1.0),
]

def smooth(vals, w=15):
    if len(vals) < w:
        return vals
    out = []
    for i in range(len(vals)):
        a = max(0, i - w + 1)
        out.append(sum(vals[a:i+1]) / (i - a + 1))
    return out

loaded = []
print(f"\n{'Run':8s} {'Steps':>14s} {'Succ%':>8s} {'Reward':>8s} {'Placed':>8s} {'Home':>7s} {'ActRate':>9s} {'Std':>7s} {'OOB%':>7s}")
print("-" * 86)

for key, label, color, ls, lw, alpha in runs_meta:
    matches = sorted(glob.glob(os.path.join(log_root, f"*{key}*")))
    if not matches:
        continue
    run_dir = matches[-1]
    evs = glob.glob(os.path.join(run_dir, "events.out.tfevents.*"))
    if not evs:
        continue
    ea = EventAccumulator(evs[0], size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags().get("scalars", []))

    def get_xy(tag, scale=1.0):
        if tag not in tags:
            return [], []
        sc = ea.Scalars(tag)
        return [s.step for s in sc], [s.value * scale for s in sc]

    sx, sy = get_xy("Metrics/success_rate", 100.0)
    rx, ry = get_xy("Training/mean_reward")
    px, py = get_xy("Episode_Reward/placed")
    hx, hy = get_xy("Episode_Reward/retreat_to_home")
    ax, ay = get_xy("Episode_Reward/action_rate")
    tx, ty = get_xy("Model/mean_policy_std")
    ox, oy = get_xy("Episode_Termination/object_out_of_bound", 100.0)

    loaded.append({
        "key": key, "label": label, "color": color, "ls": ls, "lw": lw, "alpha": alpha,
        "succ": (sx, sy), "rew": (rx, ry), "home": (hx, hy), "std": (tx, ty), "act": (ax, ay)
    })
    steps_str = f"{sx[0]}->{sx[-1]}" if sx else "-"
    print(f"{key:8s} {steps_str:>14s} {sy[-1]:7.1f}% {ry[-1]:8.2f} {py[-1]:8.2f} {hy[-1]:7.3f} {ay[-1]:9.4f} {ty[-1]:7.3f} {oy[-1]:6.2f}%")

# Grafica de 2x2 estilo paper/portafolio
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})
fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=160)
fig.patch.set_facecolor("#ffffff")

panels = [
    (axes[0, 0], "succ", "Success Rate (%)", "Success Rate (%)"),
    (axes[0, 1], "rew",  "Mean Episode Reward", "Mean Reward"),
    (axes[1, 0], "home", "Post-Place Retreat-to-Home Reward", "retreat_to_home"),
    (axes[1, 1], "std",  "Policy Exploration Std (Lower = More Precise)", "Mean Policy Std"),
]

for ax, field, title, ylabel in panels:
    ax.set_facecolor("#f8fafc")
    for d in loaded:
        xs, ys = d[field]
        if not xs:
            continue
        ax.plot(xs, smooth(ys, 20), label=d["label"], color=d["color"],
                linestyle=d["ls"], linewidth=d["lw"], alpha=d["alpha"])
    ax.set_title(title)
    ax.set_xlabel("Training Iteration (continued from robust1 @ 26.5k)")
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0, 0].set_ylim(0, 102)
axes[0, 0].axhline(97.1, color="#2563eb", linestyle=":", linewidth=0.9, alpha=0.5)
axes[0, 0].axhline(85.0, color="#06b6d4", linestyle=":", linewidth=0.9, alpha=0.5)

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True,
           facecolor="#f8fafc", edgecolor="#cbd5e1", bbox_to_anchor=(0.5, 0.01))

fig.suptitle(
    "Franka Emika Panda — Universal Pick-and-Place RL Progression (Isaac Lab / MuJoCo Warp)",
    fontsize=14, fontweight="bold", y=0.97
)
plt.tight_layout(rect=[0, 0.09, 1, 0.94])
fig.savefig(out_png, dpi=160)
print(f"\nGrafica guardada en: {out_png}")
