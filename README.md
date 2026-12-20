How to Reproduce
1. Register the task in Isaac Lab
Copy src/pickplace_pro_cfg.py and src/pickplace_pro_rewards.py into:
source/isaaclab_tasks/isaaclab_tasks/core/lift/config/franka/
Add to that folder's __init__.py:
Python
gym.register(
    id="Isaac-PickPlacePro-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pickplace_pro_cfg:FrankaPickPlaceProEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.pickplace_pro_cfg:FrankaPickPlaceProPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
2. Train
Bash
uv run isaaclab train --rl_library rsl_rl --task Isaac-PickPlacePro-Franka --num_envs 2048 --max_iterations 2500 --run_name pro_run
3. Visualize (9 shapes simultaneously)
Bash
uv run isaaclab play --task Isaac-PickPlacePro-Franka --rl_library rsl_rl --num_envs 9 visualizer=viser --checkpoint path/to/model.pt
4. Run per-shape deterministic benchmark
Bash
uv run python scripts/eval_by_shape.py --task Isaac-PickPlacePro-Franka --num_envs 900 --checkpoint path/to/model.pt
Control & Simulation Specs
Simulator: Isaac Lab with Newton / MuJoCo Warp solver
Physics / Control: dt = 1/120 s, decimation = 4 → 30 Hz policy rate
Algorithm: PPO (RSL-RL), Actor/Critic MLP [512, 256, 128] (ELU), history_length = 5
Action space: RelativeJointPositionAction (scale = 0.1)
Roadmap (v2.0)
Sim-to-Real perception: Replace full synthetic point cloud and per-finger contact force observations with teacher-student distillation into an RGB-D / occluded depth camera policy.
Thin-object specialization: Improve the Thin Rod (r=1 cm, h=20 cm) strict placement rate from 29% toward 70%+ via targeted grasp alignment and gentler release dynamics.
Zero-shot evaluation: Test on unseen procedural geometries (cones, mugs, L-brackets).
'@ | Out-File -FilePath (Join-Path $repo "README.md") -Encoding utf8
2) .gitignore limpio
@'
pycache/
*.py[cod]
*.log
*.bak
.DS_Store
Thumbs.db
.venv/
.tfevents
'@ | Out-File -FilePath (Join-Path $repo ".gitignore") -Encoding utf8
3) Licencia MIT
@'
MIT License
Copyright (c) 2026 [Your Name]
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
'@ | Out-File -FilePath (Join-Path $repo "LICENSE") -Encoding utf8