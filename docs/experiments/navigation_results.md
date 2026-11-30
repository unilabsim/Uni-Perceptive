# G1 navigation results / G1 导航结果

The README figures are static exports of the three-run comparison originally
presented in the navigation-training Canvas. Values are recomputed from the
archived TensorBoard files and run summaries. The checked-in numeric snapshot is
[`navigation_results.json`](../assets/navigation_results.json).

## Source runs

All runs used server lyg2246, 256 environments, 24 steps per PPO iteration,
and 5,000 iterations, totaling 30,720,000 environment steps.

- InstinctMJ, seed 42, GPU MuJoCo Warp, official Unitree ONNX controller,
  `2026-10-23_04-12-37_UnitreeNavigationStage1`.
- Uni-Perceptive MuJoCo, seed 1, CPU simulation, official Unitree ONNX controller,
  `2026-11-10_03-40-34_mujoco`.
- Uni-Perceptive MJWarp, seed 1, GPU simulation and Torch low-level controller,
  `2026-11-19_06-49-09_mjwarp`. The implementation is archived at
  [0009feb](https://github.com/unilabsim/Uni-Perceptive/tree/0009feb).

The two Uni-Perceptive runs record an RTX 5090 and Xeon Platinum 8380 in
`run_config.json`. These experiments used their original dependency versions.
The current main-branch installation pins UniLab 1.6.4 and RSL-RL 5.5.2;
the figures describe the archived experiments.

## Metric definitions

- **Mean logged throughput** is the arithmetic mean of `Perf/total_fps` across
  all logged iterations. Collection and learning times are also means over
  their complete scalar series.
- **Training time** uses `training_wall_time_sec` from Uni-Perceptive's
  `run_summary.json`. InstinctMJ uses the final elapsed-time coordinate of
  `Train/time/mean_reward_0`.
- **Late** selects recorded iterations strictly greater than 4,500. Return,
  episode length, and action standard deviation are arithmetic means over
  this window.
- **Success / collision fractions** divide the sum of the respective late
  termination counters by the sum of all late termination counters. These
  are training statistics. InstinctMJ records per-step means; Uni-Perceptive
  accumulates 32-step windows. Fractions normalize each run's counter scale.
- **Curves** use the nearest recorded point every 50 iterations, plus iterations
  10 and 4,990. The lines have no smoothing.

Each framework/backend has one run. InstinctMJ counts obstacle collisions in
the torso subtree; Uni-Perceptive counts whole-body obstacle collisions.
The runs occurred on different dates on a shared server. These measurements
retain each run's network, entropy, controller, and seed settings.

## Differences from the original Canvas

The export consistently uses the window `iteration > 4500`. It gives MJWarp
success 98.38% and mean return 16.53. The Canvas's approximate values were
98.39% and 16.54. InstinctMJ's late mean action standard deviation is 1.39;
the Canvas showed its final-point value 1.42 in that summary row.
The seed labels are 42 / 1 / 1.

中文口径说明：汇总图中的“末段”统一取第 4,500 轮之后的记录均值，成功占比由
训练终止计数计算。原 Canvas 中部分末点数值与末段均值混用，此次已根据原始
日志统一。每组为单次训练，碰撞判定范围不同。完整历史分析见
[`navigation_training_comparison_zh.md`](navigation_training_comparison_zh.md)；
该旧文档记录了前两组实验。

## Regenerate

Render both PNGs from the checked-in snapshot with Python, matplotlib and NumPy.

```bash
python tools/render_navigation_results.py
```

To recompute the snapshot, install TensorBoard as well and pass the original run
directories in the order InstinctMJ, Uni-Perceptive MuJoCo, Uni-Perceptive MJWarp.

```bash
python tools/render_navigation_results.py --logs \
  /path/to/2026-10-23_04-12-37_UnitreeNavigationStage1 \
  /path/to/2026-11-10_03-40-34_mujoco \
  /path/to/2026-11-19_06-49-09_mjwarp
```
