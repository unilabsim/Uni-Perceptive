<h1 align="center">UniPerceptive</h1>

<h3 align="center">Unitree G1 perceptive navigation on UniLab</h3>

<p align="center">Languages: English | <a href="README_zh.md">简体中文</a></p>

<p align="center">
  <a href="https://pypi.org/project/unilab/"><img src="https://img.shields.io/pypi/v/unilab" alt="UniLab PyPI"></a>
  <a href="#highlights"><img src="https://img.shields.io/badge/scan-16%C3%9732%20rays-blue" alt="16 by 32 rays"></a>
  <a href="#highlights"><img src="https://img.shields.io/badge/action-base%20velocity-green" alt="base velocity"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 License"></a>
</p>

UniPerceptive is a perceptive-navigation task for the Unitree G1 on **UniLab**, simulated in **MuJoCo**. A PPO policy reads a torso ray scan and outputs a 3-D base-velocity command. A frozen official Unitree ONNX locomotion policy tracks that command with 29 joint targets.

### Highlights

- **Navigation above a frozen gait**: the learned policy chooses where to walk. Its actor reads the scan, the body-frame goal, gravity, angular velocity, and the previous command, then outputs a 3-D base velocity. Joint targets come from the official Unitree ONNX policy, which this repository does not train.
- **The scan is the observation**: 16×32 rays sit on the torso, stay aligned with yaw, pitch down 15°, and reach 3 m. They hit the floor and the obstacle boxes. Normalized distances are part of the actor input. Playback draws those hits and the goal marker from the same scan.
- **The episode is manager terms**: each reset samples a goal and places three boxes. Progress, arrival, collision, falling, time, and command smoothness are separate reward terms. Success, collision, and falling end the episode. `uniperceptive train` and `uniperceptive eval` run this task on UniLab.

<p align="center">
  <img src="docs/assets/navigation_play.gif" alt="G1 walking through orange obstacle boxes" width="95%">
</p>

<p align="center"><em>MuJoCo playback of the iteration-4500 policy. Orange boxes are obstacles, red markers are goals, and the green scan is the torso raycaster.</em></p>

The low-level graph is the official Unitree G1 velocity ONNX (`policy.onnx` + `deploy.yaml`) and is not trained here.

## Repository Structure

```text
uniperceptive/
├── src/uniperceptive/
│   ├── tasks/navigation/
│   │   ├── manager_terms.py        # velocity command, ONNX gait, goal and obstacle placement
│   │   ├── mdp.py                  # observations, reward, reset, contact latch
│   │   ├── ray_observation.py      # 16×32 forward scan
│   │   └── low_level.py            # frozen Unitree ONNX, 98-D observation
│   ├── conf/ppo/task/g1_navigation_raycast_unitree/
│   │   ├── base.yaml               # scene, observations, rewards
│   │   └── mujoco.yaml             # MuJoCo owner
│   ├── assets/robots/g1/navigation_unitree/
│   │   ├── g1.xml, scene fragments # robot, floor, three obstacle boxes
│   │   └── policy/                 # policy.onnx, deploy.yaml
│   ├── scripts/
│   │   ├── convert_instinct_navigation_checkpoint.py  # external checkpoint conversion
│   │   ├── migrate_core_run_config.py
│   │   └── play_ray_probe.py       # live 16×32 scan while playing
│   └── cli.py                      # uniperceptive train / eval
├── docs/assets/                    # playback MP4 and GIF
├── tests/
├── pyproject.toml
├── LICENSE, NOTICE
└── README.md, README_zh.md
```

Registered task name: `G1NavigationRayCastUnitree`.

## Data flow

```text
16×32 ray distances + goal + gravity + angular velocity + last action
        │
        ▼
PPO actor  ──►  3-D base velocity          (once per 0.1 s)
        │
        ▼
Unitree ONNX  ──►  29 joint targets        (once per 0.02 s, five times)
        │
        ▼
MuJoCo step  ──►  new torso pose  ──►  next ray scan
```

Rewards, episode length, and resets stay on the 0.1 s boundary. Contact with a box during any of the five chunks counts for that decision.

## Installation

Requires Linux, Python 3.11–3.13, and [uv](https://docs.astral.sh/uv/). Training also needs a CUDA GPU. Run every command from the repository root.

```bash
git clone https://github.com/unilabsim/Uni-Perceptive.git
cd Uni-Perceptive
uv sync --locked
uv run --locked uniperceptive train --help
```

`uv sync --locked` installs `unilab[mujoco,ray,unirl]==1.6.4` and `rsl-rl-lib==5.5.2` from PyPI, with `unisim-core` pinned to `2.9.0`. This RSL-RL version supports UniLab 1.6.4's `action_std` logging argument. The repository includes the robot XML, meshes, and `policy.onnx`.

## Training

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive train \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.no_play=true
```

Logs and checkpoints are written to `logs/rsl_rl_ppo/G1NavigationRayCastUnitree/<timestamp>_mujoco/`. The PPO rollout is 24 decisions of 0.1 s (2.4 s). Override `algo.num_envs` and `algo.max_iterations` for a shorter smoke run:

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive train \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.no_play=true algo.num_envs=64 algo.max_iterations=50
```

The default `--sim mujoco` owner runs the MuJoCo CPU backend. For the faster GPU backend, train with `--sim mjwarp`: the `mjwarp.yaml` owner switches physics to mujoco-warp and the low-level controller to the GPU-native Torch MLP (`unitree_torch`), with 256 parallel environments by default. Logs and checkpoints go to `<timestamp>_mjwarp/`:

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive train \
  --algo ppo --task g1_navigation_raycast_unitree --sim mjwarp -- \
  training.no_play=true
```

Checkpoints are not committed. They ship as GitHub release assets on the [`checkpoints-v1` release](https://github.com/unilabsim/Uni-Perceptive/releases/tag/checkpoints-v1), following [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic).

## Evaluation and playback

```bash
# Latest checkpoint in the newest run directory.
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  algo.load_run=-1 algo.checkpoint=-1

# The iteration-4500 run used for the GIF above.
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.play_only=true training.play_steps=400 \
  algo.load_run=2026-11-04_04-08-58_mujoco algo.checkpoint=4500
```

`training.play_only=true` writes `play_video.mp4` next to the checkpoint and does not open a window.

Add these overrides to draw the red goal marker and the torso ray hits in that video. `show_rays` draws nothing unless `log_goal` is also set:

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.play_only=true training.play_steps=400 \
  algo.load_run=2026-11-04_04-08-58_mujoco algo.checkpoint=4500 \
  env.actions.navigation.log_goal=true \
  env.actions.navigation.show_rays=true
```

Runs trained while this task still lived inside UniLab snapshot the import path `unilab.tasks.navigation`. Rewrite that path once, then play:

```bash
uv run python -m uniperceptive.scripts.migrate_core_run_config \
  logs/rsl_rl_ppo/G1NavigationRayCastUnitree/2026-11-04_04-08-58_mujoco
```

A checkpoint that has weights and no `run_config.json` skips the contract check when `algo.load_run` is an absolute path:

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.play_only=true training.play_steps=400 \
  algo.load_run=/absolute/path/to/converted algo.checkpoint=5000
```

## Released checkpoint

The `checkpoints-v1` release also ships the faster MJWarp policy (`g1_navigation_mjwarp_4999.tar.gz`, run `2026-11-19_06-49-09_mjwarp`, iteration 4999). Download and verify it, then evaluate with `--sim mjwarp`:

```bash
uv run python -m uniperceptive.scripts.download_navigation_checkpoint

CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mjwarp -- \
  training.play_only=true training.play_steps=400 \
  algo.load_run=checkpoints/g1_navigation_mjwarp algo.checkpoint=4999
```

`play_ray_probe.py` draws the 16×32 distance image the policy actually sees during an interactive window. Close the window to stop.

## Results

Three archived server runs each trained G1 raycast navigation for **5,000 PPO iterations**, with **256 parallel environments** and **24 steps per iteration** (30.72M environment steps). Uni-Perceptive's MJWarp run averaged **3,975 environment steps/s**, **1.37 s collection time per iteration**, and **2.2 h total training time**. InstinctMJ recorded **1,991 environment steps/s**, **2.96 s**, and **4.4 h**. The MuJoCo CPU run recorded **1,613 environment steps/s**, **3.61 s**, and **5.3 h**.

![G1 navigation training summary for InstinctMJ, Uni-Perceptive MuJoCo and MJWarp](docs/assets/navigation_results.png)

The late-training success fractions were **99.96% / 99.09% / 98.38%** for InstinctMJ / MuJoCo / MJWarp, computed from termination counters after iteration 4,500. The plots below show recorded return, action standard deviation, throughput, and episode length.

![G1 navigation training curves from three archived TensorBoard runs](docs/assets/navigation_training_curves.png)

### Playback checks

| checkpoint | origin | what was checked |
|---|---|---|
| `model_4500.pt` | this task, run `2026-11-04_04-08-58_mujoco`, iteration 4500 | loads, walks toward goals, steps around boxes; GIF above |
| `model_5000.pt` | converted external checkpoint | loads and rolls out on the same scene |
