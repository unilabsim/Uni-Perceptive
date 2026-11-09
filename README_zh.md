<h1 align="center">UniPerceptive</h1>

<h3 align="center">基于 UniLab 的 InstinctMJ 感知导航复现</h3>

<p align="center">语言：<a href="README.md">English</a> | 简体中文</p>

<p align="center">
  <a href="https://github.com/project-instinct/InstinctMJ"><img src="https://img.shields.io/badge/source-InstinctMJ-black" alt="InstinctMJ"></a>
  <a href="https://pypi.org/project/unilab/"><img src="https://img.shields.io/pypi/v/unilab" alt="UniLab PyPI"></a>
  <a href="#特性亮点"><img src="https://img.shields.io/badge/scan-16%C3%9732%20rays-blue" alt="16×32 射线"></a>
  <a href="#特性亮点"><img src="https://img.shields.io/badge/decision-0.1%20s-green" alt="0.1 秒决策"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 许可"></a>
</p>

UniPerceptive 是 InstinctMJ 任务 `Instinct-G1-RayCaster-Obstacle-Avoidance-Unitree-v0` 在 **UniLab** 上的独立下游复现，后端为 **MuJoCo**，机器人是 Unitree G1。PPO 策略根据躯干射线扫描输出三维底盘速度；冻结的官方 Unitree ONNX 运动策略以 50 Hz 把这个速度变成 29 个关节目标。

### 特性亮点

- **射线避障**：躯干 16×32 条射线，下俯 15°，最远 3 米。策略走向采样出的目标，并绕开挡住扫描的箱子。
- **与 InstinctMJ 相同的时间**：环境一步是 0.1 秒决策。这一步里面做五次 0.02 秒物理推进，每次都重新查询冻结的 ONNX 策略；整段窗口内的障碍物接触都会被记上。
- **同一场景两套权重**：可以回放本任务自己训出来的策略，也可以回放从 InstinctMJ 转换来的 checkpoint。底层 ONNX 和 G1 场景不变。

<p align="center">
  <a href="docs/assets/navigation_play.mp4"><img src="docs/assets/navigation_play.gif" alt="G1 在橙色障碍箱之间行走" width="95%"></a>
</p>

<p align="center"><em>第 4500 次迭代策略在 MuJoCo 上的回放。橙色方块是障碍物。点击图片查看 MP4。</em></p>

来源：[InstinctMJ](https://github.com/project-instinct/InstinctMJ)，任务 `Instinct-G1-RayCaster-Obstacle-Avoidance-Unitree-v0`。低层网络是官方 G1 速度 ONNX（`policy.onnx` 与 `deploy.yaml`），本仓库不训练它。上游依赖是 UniLab `main`（`advance_physics` 钩子，[PR #2592](https://github.com/Motphys/UniLab/pull/2592)）。

## 仓库结构

```text
uniperceptive/
├── src/uniperceptive/
│   ├── tasks/navigation/
│   │   ├── manager_terms.py        # 0.1 秒环境、ONNX 交错、目标和障碍摆放
│   │   ├── mdp.py                  # 观测、奖励、重置、接触锁存
│   │   ├── ray_observation.py      # 16×32 前向扫描
│   │   └── low_level.py            # 冻结的 Unitree ONNX，98 维观测
│   ├── conf/ppo/task/g1_navigation_raycast_unitree/
│   │   ├── base.yaml               # 场景、观测、奖励
│   │   └── mujoco.yaml             # MuJoCo owner
│   ├── assets/robots/g1/navigation_unitree/
│   │   ├── g1.xml 与场景片段       # 机器人、地面、三个障碍箱
│   │   └── policy/                 # policy.onnx、deploy.yaml
│   ├── scripts/
│   │   ├── convert_instinct_navigation_checkpoint.py
│   │   ├── migrate_core_run_config.py
│   │   └── play_ray_probe.py       # 回放时实时看 16×32 扫描
│   └── cli.py                      # uniperceptive train / eval
├── docs/assets/                    # 回放 MP4 和 GIF
├── tests/
├── pyproject.toml
├── LICENSE, NOTICE
└── README.md, README_zh.md
```

注册名是 `G1NavigationRayCastUnitree`。

## 数据流

```text
16×32 射线距离 + 目标 + 重力 + 角速度 + 上一动作
        │
        ▼
PPO actor  ──►  三维底盘速度          （每 0.1 秒一次）
        │
        ▼
Unitree ONNX  ──►  29 个关节目标      （每 0.02 秒一次，共五次）
        │
        ▼
MuJoCo 步进  ──►  新的躯干位姿  ──►  下一次射线扫描
```

奖励、回合长度和重置留在 0.1 秒边界上。五段里任意一段碰到箱子，都算进这一次决策。

## 安装

环境：Linux、Python 3.10–3.13、[uv](https://docs.astral.sh/uv/)。训练需要 CUDA GPU。命令都在仓库根目录执行。

```bash
git clone https://github.com/unilabsim/Uni-Perceptive.git
cd Uni-Perceptive
uv sync
uv run uniperceptive train --help
```

`uv sync` 会从 `Motphys/UniLab` 的 `main` 安装 `unilab[mujoco,ray]`。`main` 已包含 `advance_physics`（[#2592](https://github.com/Motphys/UniLab/pull/2592)）、训练收尾修复（[#2600](https://github.com/Motphys/UniLab/pull/2600)）和 `uni_ray` 别名（[#2601](https://github.com/Motphys/UniLab/pull/2601)）。机器人 XML、网格和 `policy.onnx` 已经在本仓库里，不用再下载资产。

## 训练

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive train \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.no_play=true
```

日志和 checkpoint 写到 `logs/rsl_rl_ppo/G1NavigationRayCastUnitree/<时间戳>_mujoco/`。一次 PPO 采样是 24 个 0.1 秒决策（2.4 秒）。缩短试跑可以改环境数和迭代数：

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive train \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.no_play=true algo.num_envs=64 algo.max_iterations=50
```

权重不进 git。本仓库公开之后，会像 [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic) 一样用 `/releases/download/checkpoints-v1/<file>.pt` 发 GitHub Release。

## 评估与回放

```bash
# 最新一次运行目录里的最新 checkpoint。
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  algo.load_run=-1 algo.checkpoint=-1

# 上面 GIF 用的第 4500 次迭代。
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.play_only=true training.play_steps=400 \
  algo.load_run=2026-11-04_04-08-58_mujoco algo.checkpoint=4500
```

`training.play_only=true` 会在 checkpoint 旁边写出 `play_video.mp4`，不打开窗口。

这个任务还住在 UniLab 里面时训练的 run，快照里的 import 路径是 `unilab.tasks.navigation`。回放前改写一次：

```bash
uv run python -m uniperceptive.scripts.migrate_core_run_config \
  logs/rsl_rl_ppo/G1NavigationRayCastUnitree/2026-11-04_04-08-58_mujoco
```

从 InstinctMJ 转换来的 checkpoint 只有权重，没有 `run_config.json`。把目录的绝对路径传给 `algo.load_run`，回放会跳过契约检查：

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.play_only=true training.play_steps=400 \
  algo.load_run=/绝对路径/instinct_converted algo.checkpoint=5000
```

交互窗口里想看策略实际读到的 16×32 距离图，用 `play_ray_probe.py`。关掉窗口即停止。

## 结果

回放是在包含 [#2592](https://github.com/Motphys/UniLab/pull/2592)、[#2600](https://github.com/Motphys/UniLab/pull/2600)、[#2601](https://github.com/Motphys/UniLab/pull/2601) 的 UniLab `main` 上检查的。这里还没有成功率表。

| checkpoint | 来源 | 已检查的内容 |
|---|---|---|
| `model_4500.pt` | 本任务，run `2026-11-04_04-08-58_mujoco`，第 4500 次迭代 | 能加载，走向目标，绕开箱子；见上方 GIF |
| `model_5000.pt` | 由 InstinctMJ checkpoint 转换 | 能在同一场景里加载并 rollout |
