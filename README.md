# Perceptive-UniLab

> G1 perceptive navigation (raycast obstacle avoidance) reproduced on [UniLab](https://github.com/Motphys/UniLab) with the frozen official unitree ONNX low-level locomotion backend.

<!-- TODO(final README): Highlights, showcase GIF, architecture/data-flow diagram,
     reproduction (train/eval/download release checkpoints), throughput comparison.
     Follow the Uni-SuperMimic README structure; keep an English/Chinese pair
     (README_zh.md). -->

## Status

Scaffold in progress. Task code ported from the UniLab `perception` branch;
checkpoints ship as GitHub release assets (not in git).

## Install

```bash
uv sync --extra mujoco
```

`unilab` currently resolves from git (`Motphys/UniLab` main, which contains
the `advance_physics` hook and playback support merged in PR #2592). Switch to
the PyPI pin `unilab[mujoco,ray]>=1.6.0` after the next UniLab release.

## Train and evaluate

```bash
perceptive-rl train --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.no_play=true
perceptive-rl eval --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  algo.load_run=-1
```

The thin CLI delegates to UniLab's training entrypoints and only contributes
this package's Hydra owner tree.
