# G1 导航训练对比：InstinctMJ 与 Uni-Perceptive

记录日期：2026-11-12

本文对比两次 Unitree G1 射线避障导航的 PPO 训练：InstinctMJ 原仓库的 Stage 1 训练，以及 Uni-Perceptive 在 UniLab 上的训练。两次训练的规模相同：256 个并行环境，每次迭代 24 个环境步，共 5000 次迭代。训练结果从两边的 TensorBoard 事件文件读出，没有另外跑评测。吞吐另外在本机做了复测和耗时分解，见“本机吞吐复测”一节。

## 实验对象

| | InstinctMJ | Uni-Perceptive |
|---|---|---|
| 运行目录 | `InstinctMJ/logs/instinct_rl/g1_navigation_raycast_unitree/2026-10-23_04-12-37_UnitreeNavigationStage1/` | `Perceptive-UniLab/logs/rsl_rl_ppo/G1NavigationRayCastUnitree/2026-11-10_03-40-34_mujoco/` |
| 最终 checkpoint | `model_5000.pt` | `model_4999.pt` |
| 训练框架 | instinct_rl + mjlab | rsl-rl + UniLab，MuJoCo 后端 |
| 训练机器 | lyg2246，显存 31.4 GB（日志记录） | lyg2246，RTX 5090 32 GB，Xeon Platinum 8380（`run_config.json`） |
| 物理仿真 | `mujoco_warp`，在 GPU 上 | MuJoCo，在 CPU 上多线程 |
| 训练耗时 | 15756 秒，约 4.4 小时（日志中按时间记录的最后一点） | 19175 秒，约 5.3 小时（`run_summary.json`） |
| 总环境步 | 3072 万 | 3072 万 |

## 术语

- **环境步**：策略做一次决策，仿真前进 0.1 秒。算吞吐和总步数时，256 台机器人各走一步算 256 个环境步。
- **迭代**：256 个环境一起走 24 步（2.4 秒仿真时间），收集 6144 条经验，再做一次 PPO 更新。
- **回合**：从重置开始，到成功、碰撞、摔倒或超时为止。两边的平均回合长度都在 39 到 41 步，约 4 秒。
- **动作标准差**：策略高斯分布的噪声大小，是一组可训练参数，对 3 个动作维度取平均。两边初始都是 1.0。
- **成功占比**：成功 /（成功 + 碰撞 + 摔倒 + 超时）。两边终止计数的原始量纲不同，所以只比较这个比例。

## 结果

下表取第 4990 次迭代附近的记录点。InstinctMJ 每 10 次迭代记一次日志，这是两边都有记录的最后一个对齐点。

| 指标 | InstinctMJ | Uni-Perceptive |
|---|---:|---:|
| 平均回报 | 17.10 | 16.42 |
| 全程平均回报 | 17.01 | 16.57 |
| 平均回合长度（环境步） | 38.5 | 40.0 |
| 第 4500 次迭代之后的成功占比 | 99.96% | 99.09% |
| 第 4500 次迭代之后的碰撞占比 | 0% | 0.91% |
| 动作标准差 | 1.42 | 4.57 |
| 环境步每秒 | 2428 | 1609 |
| 全程平均环境步每秒 | 1991 | 1613 |
| 每次迭代采集时间（秒，全程平均） | 2.96 | 3.61 |
| 每次迭代更新时间（秒，全程平均） | 0.19 | 0.19 |

各阶段的平均回报和成功占比：

| 迭代 | InstinctMJ 回报 | Uni-Perceptive 回报 | InstinctMJ 成功占比 | Uni-Perceptive 成功占比 |
|---:|---:|---:|---:|---:|
| 10 | 13.52 | 5.94 | 87.2% | 56.5% |
| 100 | 16.79 | 16.10 | 100% | 97.5% |
| 500 | 16.94 | 15.98 | 100% | 97.0% |
| 1000 | 17.12 | 16.79 | 100% | 100% |
| 2000 | 17.13 | 16.64 | 100% | 98.0% |
| 3000 | 16.95 | 16.18 | 100% | 99.0% |
| 4000 | 17.15 | 16.98 | 100% | 99.0% |
| 4500 | 17.13 | 16.32 | 100% | 98.1% |
| 4990 | 17.10 | 16.42 | 100% | 98.9% |

动作标准差的变化：

| 迭代 | 10 | 100 | 500 | 1000 | 2000 | 3000 | 4000 | 4500 | 4990 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| InstinctMJ | 0.98 | 0.82 | 0.83 | 0.92 | 1.10 | 1.22 | 1.31 | 1.35 | 1.42 |
| Uni-Perceptive | 1.07 | 1.16 | 1.53 | 1.90 | 2.63 | 3.26 | 3.90 | 4.23 | 4.57 |

环境步每秒的变化：

| 迭代 | 10 | 100 | 500 | 1000 | 2000 | 3000 | 4000 | 4500 | 4990 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| InstinctMJ | 1707 | 1804 | 1768 | 1746 | 1743 | 1850 | 2353 | 2318 | 2428 |
| Uni-Perceptive | 1604 | 1596 | 1601 | 1603 | 1610 | 1618 | 1610 | 1627 | 1609 |

## 结论

1. **任务表现接近。** 第 100 次迭代之后，两边的回报都在 16 到 17，回合约 4 秒，几乎每个回合都以到达目标结束。Uni-Perceptive 的回报低约 0.7，末段碰撞占比约 0.9%，InstinctMJ 为 0。不过 Uni-Perceptive 按全身算碰撞，口径更严，这个差距有一部分来自口径。
2. **Uni-Perceptive 的动作噪声一直在变宽。** 标准差从 1.07 涨到 4.57，InstinctMJ 停在 1.42。回报没有因此下降，说明均值动作仍然有效。回放取均值动作时影响不大，采样动作时步态会明显发飘。两边熵系数不同（0.008 对 0.01），可能是原因之一，这次没有做单独的消融实验。
3. **Uni-Perceptive 采集更慢。** 两边 PPO 更新时间都约 0.19 秒，差距全在采集：仿真、射线和 ONNX 低层策略跑 24 步，InstinctMJ 全程平均 2.96 秒，Uni-Perceptive 3.61 秒。服务器上两边都比本机慢很多，受机器负载影响大。本机复测时 InstinctMJ 1.27 秒，Uni-Perceptive 2.12 秒，后者慢约 1.7 倍，主要差在物理仿真、回合重置和观测计算。InstinctMJ 在第 3000 次迭代之后从约 1800 升到约 2400 步每秒，同期它记录的 GPU 剩余显存从约 20 GB 升到 30.4 GB，很可能是同一块卡上的其他任务退出了。

## 设置差异

| 项目 | InstinctMJ | Uni-Perceptive |
|---|---|---|
| 随机种子 | 42 | 1 |
| Critic 网络 | 256-128-128，观测归一化 | 512-256-128，观测不归一化 |
| 熵系数 | 0.008 | 0.01 |
| 优化器 | AdamW | `run_config.json` 没有写优化器类名 |
| 碰撞判定范围 | 躯干子树（躯干、头、手臂、手） | 全身：另加骨盆、腿和两脚最前端的鞋底胶囊 |

相同的设置：256 个环境，每次迭代 24 步，5000 次迭代；Actor 为 256-128-128、ELU、观测归一化；学习率 0.001，自适应 KL，desired KL 0.01；clip 0.2，5 个 epoch，4 个 minibatch，gamma 0.99，lambda 0.95，最大梯度范数 1.0。两边末段学习率都降到 1e-5。

## 日志口径差异

终止计数 `Episode_Termination/*` 两边记的窗口不同：

- **InstinctMJ**：mjlab 每个环境步记录本步终止的环境数，instinct_rl 每 10 次迭代写一次，写的是那次迭代 24 步的逐步平均。末段每步约 6.6 次成功，与 256 ÷ 38.5 ≈ 6.65 一致。
- **Uni-Perceptive**：这次训练开了延迟校验（`training.finite_validation_interval=32`），终止计数在 GPU 上累计，每 32 个环境步汇总一次，写的是 32 步的总数。末段约 185 到 210 次，与 256 × 32 ÷ 40 ≈ 205 一致。一次迭代只有 24 步，所以每 4 次迭代只有 3 次有终止记录，终止曲线共 3750 个点。

指标名也不完全相同：

| 含义 | InstinctMJ | Uni-Perceptive |
|---|---|---|
| 平均回报 | `Train/mean_reward_0` | `Train/mean_reward` |
| 动作标准差 | `Policy/mean_noise_std` | `Policy/mean_std` |
| 超时终止 | `Episode_Termination/timeout` | `Episode_Termination/time_out` |

## 本机吞吐复测

日期：2026-11-12。机器：RTX 4070 12 GB，16 线程 CPU。两边都用 256 个环境、Stage 1 任务，从零开始训练 10 次迭代。复测只看速度，不看训练结果。

| | InstinctMJ | Uni-Perceptive |
|---|---:|---:|
| 每次迭代采集时间 | 1.27 s | 2.12 s（第 2–10 次迭代的平均） |
| 每次迭代更新时间 | 0.10 s | 0.05 s |
| 环境步每秒 | 约 4500 | 约 2820 |

耗时分解另外跑了一遍：给关键函数包上计时器，每次调用前后都做 CUDA 同步，跑 8 到 10 次迭代。同步会打乱 GPU 的异步执行，所以合计比上表略长，只用来看各部分的占比。

| 部分（秒/迭代） | InstinctMJ | Uni-Perceptive | 说明 |
|---|---:|---:|---|
| 物理仿真 | 0.49 | 0.71 | InstinctMJ 在 GPU 上，每个子步调用一次，共 480 次；Uni-Perceptive 在 CPU 上，每 4 个子步调用一次，共 120 次 |
| 低层 ONNX 推理 | 0.39 | 0.46 | 两边都在 CPU 上逐行调用，每次低层更新调用 256 次 `session.run` |
| 低层观测拼装、写关节目标 | 0.10 | 0.08 | |
| 子步之间的状态读写和接触读取 | 0.37 | 约 0.37 | InstinctMJ 为 `write_data_to_sim` 0.23 加 `scene.update` 0.14；Uni-Perceptive 由总时间减去其他各项估算 |
| 回合重置 | 0.13 | 0.33 | |
| 观测计算（含射线） | 0.05 | 0.18 | InstinctMJ 的射线在一次 CUDA graph 里算完，只要 0.02；Uni-Perceptive 每步算 4 次扫描，共 0.12 |
| 奖励和终止 | 0.05 | 0.03 | Uni-Perceptive 只测了奖励 |
| 合计（带同步） | 1.58 | 2.19 | |

结论：

- 本机上两边差距约 0.85 秒/迭代，主要来自三处：CPU 物理比 GPU 物理多约 0.22 秒，回合重置多约 0.20 秒，观测计算多约 0.13 秒。
- 低层 ONNX 两边都约 0.4 秒，是两边共同的大头。改成批量推理后，单独测每次迭代约 0.10 秒，结果逐位一致。
- 服务器上的采集时间是本机的 2.3 倍（InstinctMJ）和 1.7 倍（Uni-Perceptive）。服务器是多人共用的 Xeon 8380，单核频率低，吞吐的绝对值受当时负载影响很大。比较两个框架时应以同机复测为准。

## 局限

- 两边都只有一次训练、一个随机种子，没有方差估计。
- 只用了训练日志，没有对 checkpoint 做统一的无头评测，所以没有独立的成功率。
- 两次训练在同一台服务器（lyg2246）上、相隔两周，当时的负载不同，服务器上的吞吐只能作为这两次训练的实测值。同机对比见本机复测。
- 碰撞判定范围不同：Uni-Perceptive 算全身碰撞，InstinctMJ 只算躯干子树。同样的行为，Uni-Perceptive 会多算腿和脚的碰撞，所以碰撞占比不能直接比。
- InstinctMJ 的训练耗时取自日志里按时间记录的最后一点，不是完整的墙钟时间。

## 复现读数

在 Uni-Perceptive 仓库根目录运行，需要能读到 InstinctMJ 的日志目录：

```bash
uv run python - <<'PY'
import glob, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

runs = {
    "InstinctMJ": "/home/zhong/InstinctMJ/logs/instinct_rl/g1_navigation_raycast_unitree/2026-10-23_04-12-37_UnitreeNavigationStage1",
    "Uni-Perceptive": "logs/rsl_rl_ppo/G1NavigationRayCastUnitree/2026-11-10_03-40-34_mujoco",
}
for name, run_dir in runs.items():
    path = glob.glob(os.path.join(run_dir, "events.out.tfevents.*"))[0]
    acc = EventAccumulator(path, size_guidance={"scalars": 0})
    acc.Reload()
    print(name)
    for tag in sorted(acc.Tags()["scalars"]):
        last = acc.Scalars(tag)[-1]
        print(f"  {tag}: step={last.step} value={last.value:.6g}")
PY
```
