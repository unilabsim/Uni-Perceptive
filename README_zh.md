<h1 align="center">UniPerceptive</h1>

<h3 align="center">UniLab 上的 Unitree G1 感知导航</h3>

<p align="center">语言：<a href="README.md">English</a> | 简体中文</p>

<p align="center">
  <a href="https://pypi.org/project/unilab/"><img src="https://img.shields.io/pypi/v/unilab" alt="UniLab PyPI"></a>
  <a href="#特性亮点"><img src="https://img.shields.io/badge/scan-16%C3%9732%20rays-blue" alt="16×32 射线"></a>
  <a href="#特性亮点"><img src="https://img.shields.io/badge/action-base%20velocity-green" alt="底盘速度"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 许可"></a>
</p>

UniPerceptive 是 **UniLab** 上的 Unitree G1 感知导航任务，仿真后端是 **MuJoCo**。PPO 策略读取躯干射线扫描，输出三维底盘速度。冻结的官方 Unitree ONNX 运动策略跟踪这个速度，给出 29 个关节目标。

### 特性亮点

- **导航层和步态分开**：学到的策略只决定往哪走。Actor 读入扫描、机体系目标、重力、角速度和上一条速度指令，输出三维底盘速度。关节目标来自官方 Unitree ONNX，本仓库不训练它。
- **扫描就是观测**：16×32 条射线挂在躯干上，跟随偏航，下俯 15°，最远 3 米，只打地面和障碍箱。距离归一化后进入 actor。回放画出的命中和目标点来自同一次扫描。
- **回合由 manager 项组成**：每次重置采样一个目标并摆放三个箱子。靠近、到达、碰撞、摔倒、时间和指令平滑是分开的奖励项。到达、碰撞和摔倒结束回合。`uniperceptive train` 和 `uniperceptive eval` 在 UniLab 上跑这个任务。

<p align="center">
  <img src="docs/assets/navigation_play.gif" alt="G1 在橙色障碍箱之间行走" width="95%">
</p>

<p align="center"><em>第 4500 次迭代策略在 MuJoCo 上的回放。橙色方块是障碍，红点是目标，绿线是躯干射线。</em></p>

低层网络是官方 G1 速度 ONNX（`policy.onnx` 与 `deploy.yaml`），本仓库不训练它。

## 仓库结构

```text
uniperceptive/
├── src/uniperceptive/
│   ├── tasks/navigation/
│   │   ├── manager_terms.py        # 速度指令、ONNX 步态、目标和障碍摆放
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
│   │   ├── convert_instinct_navigation_checkpoint.py  # 外部 checkpoint 转换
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

需要 Linux、Python 3.11–3.13 和 [uv](https://docs.astral.sh/uv/)。训练还需要 CUDA GPU。命令都在仓库根目录执行。

```bash
git clone https://github.com/unilabsim/Uni-Perceptive.git
cd Uni-Perceptive
uv sync --locked
uv run --locked uniperceptive train --help
```

`uv sync --locked` 按锁文件从 PyPI 安装 `unilab[mujoco,ray,unirl]==1.6.4` 和 `rsl-rl-lib==5.5.2`，其中 `unisim-core` 固定为 `2.9.0`。该 RSL-RL 版本支持 UniLab 1.6.4 使用的 `action_std` 日志参数。机器人 XML、网格和 `policy.onnx` 都已随本仓库提供。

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

默认的 `--sim mujoco` owner 跑 MuJoCo CPU 后端。要跑更快的 GPU 后端，用 `--sim mjwarp` 训练：`mjwarp.yaml` owner 把物理切到 mujoco-warp，低层控制器切到 GPU 原生的 Torch MLP（`unitree_torch`），默认 256 个并行环境。日志和 checkpoint 写到 `<时间戳>_mjwarp/`：

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive train \
  --algo ppo --task g1_navigation_raycast_unitree --sim mjwarp -- \
  training.no_play=true
```

权重不进 git，以 GitHub Release 资产的形式发布在 [`checkpoints-v1` release](https://github.com/unilabsim/Uni-Perceptive/releases/tag/checkpoints-v1) 上，与 [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic) 一致。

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

加上这两个参数，视频里会画出红色目标点和躯干射线的命中。只开 `show_rays`、不开 `log_goal` 时，射线不会画：

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.play_only=true training.play_steps=400 \
  algo.load_run=2026-11-04_04-08-58_mujoco algo.checkpoint=4500 \
  env.actions.navigation.log_goal=true \
  env.actions.navigation.show_rays=true
```

这个任务还住在 UniLab 里面时训练的 run，快照里的 import 路径是 `unilab.tasks.navigation`。回放前改写一次：

```bash
uv run python -m uniperceptive.scripts.migrate_core_run_config \
  logs/rsl_rl_ppo/G1NavigationRayCastUnitree/2026-11-04_04-08-58_mujoco
```

只有权重、没有 `run_config.json` 的 checkpoint，在 `algo.load_run` 为绝对路径时会跳过契约检查：

```bash
CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mujoco -- \
  training.play_only=true training.play_steps=400 \
  algo.load_run=/绝对路径/converted algo.checkpoint=5000
```

## 已发布的 checkpoint

`checkpoints-v1` release 还提供了更快的 MJWarp 策略（`g1_navigation_mjwarp_4999.tar.gz`，run `2026-11-19_06-49-09_mjwarp`，第 4999 次迭代）。下载校验后用 `--sim mjwarp` 评估：

```bash
uv run python -m uniperceptive.scripts.download_navigation_checkpoint

CUDA_VISIBLE_DEVICES=0 uv run uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mjwarp -- \
  training.play_only=true training.play_steps=400 \
  algo.load_run=checkpoints/g1_navigation_mjwarp algo.checkpoint=4999
```

交互窗口里想看策略实际读到的 16×32 距离图，用 `play_ray_probe.py`。关掉窗口即停止。

## 结果

三组服务器实验均训练 G1 射线避障任务 **5,000 轮 PPO**，使用 **256 个并行环境**，每轮采集 **24 步**，共 3,072 万环境步。Uni-Perceptive 的 MJWarp 版本全程平均达到 **3,975 环境步/秒**，每轮采集 **1.37 秒**，总训练耗时约 **2.2 小时**。InstinctMJ 对应为 **1,991 环境步/秒、2.96 秒、4.4 小时**，MuJoCo CPU 版本为 **1,613 环境步/秒、3.61 秒、5.3 小时**。

![InstinctMJ 与 Uni-Perceptive MuJoCo、MJWarp 的 G1 导航训练汇总](docs/assets/navigation_results.png)

按第 4,500 轮之后的终止计数计算，InstinctMJ、MuJoCo 和 MJWarp 的末段成功占比分别为 **99.96%、99.09% 和 98.38%**。下图展示三次训练的回报、动作标准差、吞吐和回合长度。

![三组 G1 导航训练的回报、动作标准差、吞吐和回合长度曲线](docs/assets/navigation_training_curves.png)

### 回放验证

| checkpoint | 来源 | 已检查的内容 |
|---|---|---|
| `model_4500.pt` | 本任务，run `2026-11-04_04-08-58_mujoco`，第 4500 次迭代 | 能加载，走向目标，绕开箱子；见上方 GIF |
| `model_5000.pt` | 外部转换的 checkpoint | 能在同一场景里加载并 rollout |
