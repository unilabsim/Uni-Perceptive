<h1 align="center">UniPerceptive</h1>

<h3 align="center">UniLab 上的 Unitree G1 感知导航</h3>

<p align="center">语言：<a href="README.md">English</a> | 简体中文</p>

<p align="center">
  <a href="https://pypi.org/project/unilab/"><img src="https://img.shields.io/pypi/v/unilab" alt="UniLab PyPI"></a>
  <a href="#特性亮点"><img src="https://img.shields.io/badge/scan-16%C3%9732%20rays-blue" alt="16×32 射线"></a>
  <a href="#特性亮点"><img src="https://img.shields.io/badge/action-base%20velocity-green" alt="底盘速度"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 许可"></a>
</p>

UniPerceptive 是 **UniLab** 上的 Unitree G1 感知导航任务，支持 **MuJoCo Warp（GPU）** 和 **MuJoCo（CPU）** 仿真。PPO 策略读取躯干射线扫描，输出三维底盘速度。冻结的官方 Unitree 运动策略输出 29 个关节目标，GPU 使用原生 Torch 实现，CPU 使用 ONNX Runtime。

### 特性亮点

- **导航层和步态分开**：学到的策略只决定往哪走。Actor 读入扫描、机体系目标、重力、角速度和上一条速度指令，输出三维底盘速度。关节目标来自官方 Unitree ONNX，本仓库不训练它。
- **扫描就是观测**：16×32 条射线挂在躯干上，跟随偏航，下俯 15°，最远 3 米，只打地面和障碍箱。距离归一化后进入 actor。回放画出的命中和目标点来自同一次扫描。
- **回合由 manager 项组成**：每次重置采样一个目标并摆放三个箱子。靠近、到达、碰撞、摔倒、时间和指令平滑是分开的奖励项。到达、碰撞和摔倒结束回合。`uniperceptive train` 和 `uniperceptive eval` 在 UniLab 上跑这个任务。

<p align="center">
  <a href="docs/assets/navigation_play.mp4"><img src="docs/assets/navigation_play.gif" alt="G1 在橙色障碍箱之间行走" width="95%"></a>
</p>

<p align="center"><em>第 4500 次迭代策略在 MuJoCo 上的回放。橙色方块是障碍，红点是目标，绿线是躯干射线。点击图片查看 MP4。</em></p>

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
│   │   ├── mjwarp.yaml             # GPU 仿真 + Torch 低层策略
│   │   └── mujoco.yaml             # CPU 仿真 + ONNX 低层策略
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
Unitree 步态  ──►  29 个关节目标      （每 0.02 秒一次，共五次）
        │
        ▼
物理仿真步进 ──►  新的躯干位姿  ──►  下一次射线扫描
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

`uv sync --locked` 按锁文件从 PyPI 安装 `unilab[mujoco,mjwarp,ray,unirl]==1.6.4` 和 `rsl-rl-lib==5.5.2`，其中 `unisim-core` 固定为 `2.9.0`。该 RSL-RL 版本支持 UniLab 1.6.4 使用的 `action_std` 日志参数。机器人 XML、网格和 `policy.onnx` 都已随本仓库提供。

## 训练

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked uniperceptive train \
  --algo ppo --task g1_navigation_raycast_unitree --sim mjwarp -- \
  training.no_play=true algo.num_envs=256 algo.max_iterations=5000
```

MJWarp 在 GPU 上运行物理仿真和冻结的 Torch 低层策略。日志和 checkpoint 写到 `logs/rsl_rl_ppo/G1NavigationRayCastUnitree/<时间戳>_mjwarp/`。一次 PPO 采样是 24 个 0.1 秒决策（2.4 秒）。首次安装后可以先短跑检查：

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked uniperceptive train \
  --algo ppo --task g1_navigation_raycast_unitree --sim mjwarp -- \
  training.no_play=true algo.num_envs=64 algo.max_iterations=10
```

使用 `--sim mujoco` 可以切换到 CPU 物理仿真和 ONNX 低层策略。续训时添加 `algo.load_run=<运行目录> algo.checkpoint=<迭代编号>`。

训练好的 [MJWarp checkpoint](https://github.com/unilabsim/Uni-Perceptive/releases/download/checkpoints-v1/g1_navigation_mjwarp_4999.tar.gz) 已发布到 GitHub Release，包含运行配置和完整性校验信息。

## 评估与回放

先将发布的策略下载到 `checkpoints/g1_navigation_mjwarp/`。下载器会校验 SHA256，并复用已有且校验通过的文件。

```bash
uv run --locked python -m uniperceptive.scripts.download_navigation_checkpoint

CUDA_VISIBLE_DEVICES=0 uv run --locked uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mjwarp -- \
  algo.load_run="$PWD/checkpoints/g1_navigation_mjwarp" algo.checkpoint=4999 \
  training.play_render_mode=record training.play_steps=400 \
  env.actions.navigation.log_goal=true \
  env.actions.navigation.show_rays=true
```

视频写入 `checkpoints/g1_navigation_mjwarp/play_video.mp4`，包含策略回放、红色目标点和绿色射线命中。评估默认显示一个环境，显示间距为 12 米。如需九宫格，添加 `training.play_env_num=9 training.render_spacing=12`。`ray_show` 也可作为 `show_rays` 的别名。

需要交互窗口时，将 `training.play_render_mode=record` 改成 `training.play_render_mode=interactive`。浏览器回放使用 `training.play_render_mode=viser`。

评估自己最新一次训练得到的 checkpoint：

```bash
CUDA_VISIBLE_DEVICES=0 uv run --locked uniperceptive eval \
  --algo ppo --task g1_navigation_raycast_unitree --sim mjwarp -- \
  algo.load_run=-1 algo.checkpoint=-1 training.play_render_mode=record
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

交互窗口里想看策略实际读到的 16×32 距离图，用 `play_ray_probe.py`。关掉窗口即停止。

## 结果

三组服务器实验均训练 G1 射线避障任务 **5,000 轮 PPO**，使用 **256 个并行环境**，每轮采集 **24 步**，共 3,072 万环境步。Uni-Perceptive 的 MJWarp 版本全程平均达到 **3,975 环境步/秒**，每轮采集 **1.37 秒**，总训练耗时约 **2.2 小时**。InstinctMJ 对应为 **1,991 环境步/秒、2.96 秒、4.4 小时**，MuJoCo CPU 版本为 **1,613 环境步/秒、3.61 秒、5.3 小时**。

![InstinctMJ 与 Uni-Perceptive MuJoCo、MJWarp 的 G1 导航训练汇总](docs/assets/navigation_results.png)

按第 4,500 轮之后的终止计数计算，InstinctMJ、MuJoCo 和 MJWarp 的末段成功占比分别为 **99.96%、99.09% 和 98.38%**。下图展示三次训练的回报、动作标准差、吞吐和回合长度。

![三组 G1 导航训练的回报、动作标准差、吞吐和回合长度曲线](docs/assets/navigation_training_curves.png)

### 回放验证

| checkpoint | 来源 | 已检查的内容 |
|---|---|---|
| `model_4999.pt` | 已发布的 MJWarp 策略，第 4999 次迭代 | 下载后可按上面的命令直接评估 |
| `model_4500.pt` | 本任务，run `2026-11-04_04-08-58_mujoco`，第 4500 次迭代 | 能加载，走向目标，绕开箱子；见上方 GIF |
| `model_5000.pt` | 外部转换的 checkpoint | 能在同一场景里加载并 rollout |
