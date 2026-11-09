<h1 align="center">UniPerceptive</h1>

<h3 align="center">InstinctMJ perceptive navigation on UniLab</h3>

<p align="center">Languages: English | <a href="README_zh.md">简体中文</a></p>

<p align="center">
  <a href="https://github.com/project-instinct/InstinctMJ"><img src="https://img.shields.io/badge/source-InstinctMJ-black" alt="InstinctMJ"></a>
  <a href="https://pypi.org/project/unilab/"><img src="https://img.shields.io/pypi/v/unilab" alt="UniLab PyPI"></a>
  <a href="#highlights"><img src="https://img.shields.io/badge/scan-16%C3%9732%20rays-blue" alt="16 by 32 rays"></a>
  <a href="#highlights"><img src="https://img.shields.io/badge/decision-0.1%20s-green" alt="0.1 s decision"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 License"></a>
</p>

UniPerceptive is an independent downstream reproduction of InstinctMJ's `Instinct-G1-RayCaster-Obstacle-Avoidance-Unitree-v0` on **UniLab**, for Unitree G1 obstacle avoidance on **MuJoCo**. A PPO policy outputs a 3-D base-velocity command from a torso ray scan. A frozen official Unitree ONNX locomotion policy turns that command into 29 joint targets at 50 Hz.

### Highlights

- **Raycast obstacle avoidance**: 16×32 torso rays, pitched down 15°, 3 m range. The policy walks to a sampled goal and sidesteps the boxes that block the scan.
- **InstinctMJ timing**: one environment step is the 0.1 s decision. Inside it, five 0.02 s physics chunks each refresh the frozen ONNX policy, and obstacle contact is latched across the whole window.
- **Two checkpoints, one scene**: play a policy trained in this task, or a checkpoint converted from an InstinctMJ run, on the same G1 scene and the same ONNX low-level policy.

<p align="center">
  <a href="docs/assets/navigation_play.mp4"><img src="docs/assets/navigation_play.gif" alt="G1 walking through orange obstacle boxes" width="95%"></a>
</p>

<p align="center"><em>MuJoCo playback of the iteration-4500 policy. Orange boxes are obstacles. Click the image to view the MP4.</em></p>

Source: [InstinctMJ](https://github.com/project-instinct/InstinctMJ), task `Instinct-G1-RayCaster-Obstacle-Avoidance-Unitree-v0`. The low-level graph is the official unitree G1 velocity ONNX (`policy.onnx` + `deploy.yaml`) and is not trained here. The implementation depends on UniLab `main` (the `advance_physics` hook from [PR #2592](https://github.com/Motphys/UniLab/pull/2592)).

## Repository Structure

```text
uniperceptive/
├── src/uniperceptive/
│   ├── tasks/navigation/
│   │   ├── manager_terms.py        # 0.1 s env, ONNX interleave, goal and obstacle placement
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
│   │   ├── convert_instinct_navigation_checkpoint.py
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

Linux, Python 3.10–3.13, and [uv](https://docs.astral.sh/uv/). Training needs a CUDA GPU. Run every command from the repository root.

```bash
git clone https://github.com/unilabsim/Uni-Perceptive.git
cd Uni-Perceptive
uv sync
uv run uniperceptive train --help
```

`uv sync` installs `unilab[mujoco,ray]` from `Motphys/UniLab` `main`. That branch already has `advance_physics` ([#2592](https://github.com/Motphys/UniLab/pull/2592)), the training-teardown fix ([#2600](https://github.com/Motphys/UniLab/pull/2600)), and the `uni_ray` caster alias ([#2601](https://github.com/Motphys/UniLab/pull/2601)). Robot XML, meshes, and `policy.onnx` are already in this repository; there is no separate asset download.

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

Checkpoints are not committed. They are published as GitHub release assets once this repository exists, using the same `/releases/download/checkpoints-v1/<file>.pt` links as [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic).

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

Runs trained while this task still lived inside UniLab snapshot the import path `unilab.tasks.navigation`. Rewrite that path once, then play:

```bash
uv run python -m uniperceptive.scripts.migrate_core_run_config \
  logs/rsl_rl_ppo/G1NavigationRayCastUnitree/2026-11-04_04-08-58_mujoco
```

A checkpoint converted from InstinctMJ has weights and no `run_config.json`. Pass the directory as an absolute `algo.load_run`; playback then skips the contract check:

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.play_only=true training.play_steps=400 \
  algo.load_run=/absolute/path/to/instinct_converted algo.checkpoint=5000
```

`play_ray_probe.py` draws the 16×32 distance image the policy actually sees during an interactive window. Close the window to stop.

## Results

Playback was checked on MuJoCo against UniLab `main` after [#2592](https://github.com/Motphys/UniLab/pull/2592), [#2600](https://github.com/Motphys/UniLab/pull/2600), and [#2601](https://github.com/Motphys/UniLab/pull/2601). No success-rate table is reported here yet.

| checkpoint | origin | what was checked |
|---|---|---|
| `model_4500.pt` | this task, run `2026-11-04_04-08-58_mujoco`, iteration 4500 | loads, walks toward goals, steps around boxes; GIF above |
| `model_5000.pt` | converted from an InstinctMJ checkpoint | loads and rolls out on the same scene |
