# G1 Perceptive Shadowing 迁移记录（InstinctMJ supermimic → Uni-Perceptive）

时间范围：2026.11.20 – 2026.11.27
源任务：InstinctMJ `supermimic` 分支的 `Instinct-Perceptive-Shadowing-G1-v0`（SuperMimic 世界模型训练的感知影子跟随任务）
目标：将任务定义（场景 / reference / mdp terms）迁移到 Uni-Perceptive，**不迁移** SuperMimic 训练器

## 1. 迁移范围与原则

- **迁**：任务定义 = env cfg（manager 字典）+ mdp terms + terrain 管线 + 资产/数据 + play 语义
- **不迁**：`rl/supermimic/`（世界模型训练器、BPTT runner）、`scripts/supermimic/`、`tests/supermimic/`
- 原则：算法逻辑逐行可比（除 import 与框架 API 适配），数值可对照抽查

## 2. 阶段成果

### 2.1 资产与数据（阶段 1）

- 数据集 `20251116_50cm_kneeClimbStep1`（5.4M，6 地形 STL + 10 条 retargeted 动作 + metadata）落位 `src/uniperceptive/assets/motions/`
- G1 popsicle 模型（`g1_29dof_torsobase_popsicle.xml` + 84 STL）落位 `assets/robots/g1/shadowing_popsicle/`
- **关节序确认**：npz 动作序（`left_hip_pitch...`）≠ popsicle XML 序（`waist_pitch...`），重排逻辑依赖 `sim_joint_names`，与 InstinctMJ **逐位一致**（checksum 11299.1201171875）
- 实体 XML `g1.xml` 由 **MjSpec 生成**（与 mjlab 同机制）：29 个 `<position>` 执行器（beyondmimic 增益）、按电机组 armature、碰撞 geom 命名 `*_collision{k}`、视觉 `*_visual{k}`

### 2.2 motion_reference 模块（阶段 2）

- 5099 行模块整体移植，mjlab 框架类型以 `_stubs.py` 占位，math/string 工具从 mjlab `lab_api` AST 逐字抽取（`math_compat.py` 19+3 函数、`string_compat.py`），NOTICE 登记 BSD-3
- 验证：数据集加载与 InstinctMJ **输出逐行一致**（文件列表/terrain_ids/权重）

### 2.3 感知观测（阶段 3）

- 深度相机 = 27×48 针孔射线网格（非渲染）；`InstinctPinholePatternCfg` 逐形状克隆 InstinctMJ 的内参生成（fx=25.29/fy=24.35 非等方、像素中心 +0.5、轴重映射），48° 俯仰 mount 四元数按"躯干局部系右乘"语义折叠
- `DepthImage`：image-plane 投影 → 归一化(0-2m) → 裁边 2px → 双线性 18×32
- `HeightScan`：17×11 网格，`frame_z - hit_z` 语义，miss→5m
- **逐位验证**：射线方向 checksum `-78.243936684`、深度管线 checksum `1432.635921817273` 两侧相同

### 2.4 mdp terms（3a）

- 6350 行移植：terminations/observations/events/rewards/commands（2275 行压轴）/curriculums
- 适配层 `entity_api.py`：mjlab 风格 `asset.data.*` 读建立在 unilab read-plan 视图上；写入（root/joint/mocap）映射到 unilab 原生 API
- 关键映射：`dr.geom_friction/pd_gains/pseudo_inertia` → unilab pinned 事件类；`randomize_default_joint_pos` → encoder-bias 通道；相机安装误差 → per-env mount offsets（`CAMERA_MOUNT_OFFSETS_ATTR` 契约）
- warp kernel 的 CPU 等价实现（采样二分、失败计数 scatter_add、平滑卷积）——CPU 后端必需

### 2.5 terrain/CoACD（3b）

- **关键发现**：unisim 地形生成器是纯高度场输出，无法承载 mesh geom——motion-matched 管线（STL → CoACD 凸分解 → MuJoCo geom）必须任务自持
- `entity_builder.py`：生成独立地形实体 MJCF + 逐格 origins 元数据
- **缓存内容寻址重定位**：InstinctMJ 的 CoACD 缓存按路径+mtime 键控，拷贝后失配；按 `size+SHA256(头尾1MiB)` 指纹重定位——**凸包直接复用原版缓存**（CoACD 分解非确定：同 STL 三次运行 145/146/148 包）
- geom 契约对齐 InstinctMJ：视觉网格 group 2 无碰撞、CoACD 凸包 group 2 碰撞

### 2.6 env 组装（3c）

- `perceptive_env_cfg.py`（1000 行）manager 字典移植：观测 policy 10 项/critic 11 项、奖励 10、事件 9、终止 7、课程 1、命令 5、动作 1——与源逐项对应
- `env.py`：`build_shadowing_env_cfg` + `make_perceptive_shadowing_env` 工厂 + `ShadowingManagerBasedEnv`（场景映射 serve motion_reference）；`G1PerceptiveShadowing` 注册（mujoco/mjwarp）
- 时间基准：sim_dt=0.005、ctrl_dt=0.02（50Hz 策略 / 200Hz 物理）、episode 10s，与 InstinctMJ `decimation=4` 一致

## 3. 关键语义差异与修法（unilab vs mjlab）

| 差异 | 修法 |
|:---|:---|
| unilab 无 Sensor 体系 | 任务自持模块 + manager terms（`ray_observation.py` 先例） |
| 观测组必须拼接一维 | 命令项/ link 项展平包装（`(N, frames*dim)`，与 SuperMimic obs_format 一致）；depth 展平 576 |
| read-plan 按声明收集 | root 系观测包装为 ManagerTermBase 类 + `tensor_body_names` 声明 + 冷探测；joint term 用原生（unilab 按函数身份特判） |
| reset 事务双通道 | `begin(ids)`（host patch）与 `begin_tensor(mask)`（device-resident）互斥；runtime 走张量通道 → **fused ResetOwner**（`reset_owner.py`）接管 shadowing 的 reset |
| mujoco 3.11 mesh 编译 | 跨 mesh 顶点焊接 + `mesh_pos/mesh_quat` 刚体变换，faces 索引空间与段边界错位且随声明序变化（双 mesh 最小复现）→ `mujoco_mesh_patch.py`：代理 + ICP 恢复变换 + **STL 源直读**（待提 unisim PR） |
| warp kernel CPU 不可 launch | 4 处 launch 的 CPU torch 等价分支 |

## 4. 当前状态

- ✅ `env 构建成功`（3s，缓存命中）+ `reset 成功`——场景、reference（10 条动作）、命令/事件/curriculum/观测全链打通
- ✅ 场景布局修正：mjlab curriculum 语义（1 列 × 3 行、难度沿行、**网格居中于原点**），terrain = 0/3/5；`match_scene` 对齐链接通（terrain shim + per-buffer origins）
- ✅ 动作数据与 InstinctMJ **逐位一致**（用户观察到的"动作奇怪"定位为布局错位所致，已修）
- ⏳ step 收尾：接触读取切换到 fragment 声明式通道（46,056 传感器已量化可行：编译 101.7s 一次性、运行时 0.01s/10 帧、`mj_ray` 不受影响）
- ⏳ `robot_reference` 可视化实体（InstinctMJ play 的对照显示）与 play 复刻（左右键切换参考动作、逐地形 play 行、相机跟躯干）
- ⏳ SuperMimic 训练器在 unilab 侧的复刻（单独立项）
- ⏳ upstream 反馈：unisim ray_scene 的 mujoco 3.11 mesh 布局适配（含双 mesh 最小复现）

## 5. 依赖增量

`coacd==1.0.7`、`trimesh>=4.11,<5`、`shapely>=2.0`、`joblib>=1.5`、`pytorch-kinematics>=0.7.6`、`prettytable>=3.0.0`

## 6. 已知偏差（训练统计核对时检查）

1. `geom_friction/pd_gains/mass` 等 startup DR 改为 reset 模式（unilab pinned 事件仅支持 reset）
2. `recompute_inertia=False`（unilab reset payload 无惯量重算契约）
3. `randomize_default_joint_pos` 走 encoder-bias 通道（mjlab 是改 default 表）
4. warp RNG vs torch RNG 的随机流差异（CPU 采样分支）
5. 观测拼接顺序 = InstinctMJ obs_format 顺序，分量边界由训练器侧切片还原
