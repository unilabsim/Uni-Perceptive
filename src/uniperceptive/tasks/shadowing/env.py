"""Uni-Perceptive G1 perceptive-shadowing env factory.

Assembles a UniLab ``ManagerBasedRlEnvCfg`` from the ported InstinctMJ
perceptive cfg tree (``perceptive_env_cfg.make_*`` manager dicts) plus a
programmatic scene declaration: the popsicle G1 entity (``g1.xml``, 29
beyondmimic position actuators) and the motion-matched terrain entity built by
``terrains.entity_builder``. The MotionReferenceManager is served through the
task env subclass's scene mapping (``scene_get`` contract).
"""

from __future__ import annotations

import os
from dataclasses import replace as _dc_replace

import mujoco
import numpy as np
import torch
from unilab.base.scene import SceneCfg

from .mujoco_mesh_patch import apply_patch as _apply_mesh_patch
from .mujoco_mesh_patch import register_mesh_sources_from_xml as _register_mesh_sources

_apply_mesh_patch()
from unilab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from unisim.entities import EntityInitialState, SceneEntitySpec

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../"))
_ASSETS = os.path.join(_REPO_ROOT, "src/uniperceptive/assets")
ROBOT_XML = os.path.join(_ASSETS, "robots/g1/shadowing_popsicle/g1.xml")
TERRAIN_DIR = os.path.join(_ASSETS, "terrains/motion_matched_kneeClimbStep1")
TERRAIN_XML = os.path.join(TERRAIN_DIR, "motion_matched_terrain.xml")


def _robot_topology() -> tuple[list[str], list[str]]:
    model = mujoco.MjModel.from_xml_path(ROBOT_XML)
    joint_names = [
        f"robot/{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)}"
        for j in range(model.njnt)
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    ]
    body_names = [
        f"robot/{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)}" for b in range(1, model.nbody)
    ]
    return joint_names, body_names


def _scene_cfg() -> SceneCfg:
    joint_names, body_names = _robot_topology()
    model = mujoco.MjModel.from_xml_path(ROBOT_XML)
    # 仅声明碰撞 geom：unilab 后端剥离纯视觉 geom（视觉走 visual_model_file），
    # 命名规范对齐 navigation 场景的 *_collision 后缀。
    actuator_names = [
        f"robot/{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)}" for a in range(model.nu)
    ]
    geom_names = [
        f"robot/{mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)}" for g in range(model.ngeom)
        if "collision" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
    ]
    if not os.path.exists(TERRAIN_XML):
        from .terrains.entity_builder import build_terrain_entity
        from .terrains.trimesh import mesh_terrains_cfg as mtc

        root = os.path.join(_ASSETS, "motions/20251116_50cm_kneeClimbStep1")
        cfg = mtc.MotionMatchedTerrainCfg(
            proportion=1.0,
            path=root,
            metadata_yaml=os.path.join(root, "metadata.yaml"),
            use_input_origin_frame=True,
            collision_coacd=True,
            collision_coacd_visualize_collision_hulls=True,
            collision_coacd_threshold=0.04,
            collision_coacd_decimate=False,
            collision_coacd_max_ch_vertex=256,
            collision_coacd_resolution=3000,
            collision_coacd_log_level="off",
            collision_coacd_use_disk_cache=True,
            collision_coacd_prewarm_all=False,
            collision_coacd_geom_margin=0.0,
            collision_coacd_z_offset=0.0,
            collision_coacd_auto_align_top_surface=True,
        )
        # 训练网格: 3 行课程难度 × 3 列; 行→terrain 映射按 InstinctMJ generator
        # 的 difficulty 布局在运行时对齐(match_motion_ref_with_scene)。
        build_terrain_entity(
            cfg,
            # mjlab curriculum 布局：每 terrain 类型一列（单 sub_terrain → 1 列），
            # 难度沿行：row/2 → terrain_idx = clip(difficulty*6) = 0/3/5。
            cell_terrain_indices=[[0], [3], [5]],
            out_dir=TERRAIN_DIR,
            subterrain_size=(30.0, 16.0),
        )
    _register_mesh_sources(TERRAIN_XML, entity_prefix='motion_matched_terrain/')
    _register_mesh_sources(ROBOT_XML, entity_prefix='robot/')
    terrain_model = mujoco.MjModel.from_xml_path(TERRAIN_XML)
    terrain_body_names = [
        f"motion_matched_terrain/{mujoco.mj_id2name(terrain_model, mujoco.mjtObj.mjOBJ_BODY, b)}"
        for b in range(1, terrain_model.nbody)
    ]
    terrain_geom_names = [
        f"motion_matched_terrain/{mujoco.mj_id2name(terrain_model, mujoco.mjtObj.mjOBJ_GEOM, g)}"
        for g in range(terrain_model.ngeom)
        if "_visual" not in (mujoco.mj_id2name(terrain_model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
    ]
    return SceneCfg(
        primary_entity="robot",
        entity_assets=(
            SceneEntitySpec(
                name="robot",
                source=_source(ROBOT_XML),
                kind="articulation",
                root_mode="floating",
                initial_state=EntityInitialState(position=(0.0, 0.0, 0.82)),
            ),
            SceneEntitySpec(
                name="motion_matched_terrain",
                source=_source(TERRAIN_XML),
                kind="rigid",
                root_mode="fixed",
            ),
        ),
        entities={
            "robot": {
                "physical_entity": "robot",
                "root_body_name": "robot/torso_link",
                "joint_names": joint_names,
                "body_names": body_names,
                "geom_names": geom_names,
                "actuator_names": actuator_names,
            },
            "motion_matched_terrain": {
                "physical_entity": "motion_matched_terrain",
                "root_body_name": "motion_matched_terrain/motion_matched_terrain_root",
                "body_names": terrain_body_names,
                "geom_names": terrain_geom_names,
            },
        },
    )


def _source(model_file: str):
    from unisim.dr.types import ModelSourceDescriptor

    return ModelSourceDescriptor(model_file=os.path.relpath(model_file, _REPO_ROOT))


def build_shadowing_env_cfg() -> ManagerBasedRlEnvCfg:
    """Assemble the UniLab env cfg from the ported InstinctMJ manager dicts."""
    from .perceptive_env_cfg import (
        make_actions,
        make_curriculum,
        make_events,
        make_observations,
        make_perceptive_commands,
        make_rewards,
        make_terminations,
    )

    scene = _scene_cfg()
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        sim_dt=1.0 / 50.0 / 4,  # InstinctMJ: timestep = 1/50/decimation(4)
        ctrl_dt=1.0 / 50.0,  # env step = 0.02 s (50 Hz policy, 200 Hz physics)
    )
    cfg.max_episode_seconds = 10.0
    cfg.observations = make_observations()
    cfg.rewards = make_rewards()
    cfg.actions = make_actions()
    cfg.events = make_events()
    cfg.curriculum = make_curriculum()
    cfg.terminations = make_terminations()
    cfg.commands = make_perceptive_commands()
    # fused reset owner：接管 shadowing 的 reset（参考状态重置 + motion
    # reference 生命周期）；reset_robot 事件随之移除（写入通道不同）。
    from .reset_owner import ShadowingResetOwnerCfg

    cfg.reset_owners = {"shadowing": ShadowingResetOwnerCfg()}
    cfg.events.pop("reset_robot", None)
    # 射线观测的 allowed_geom_names 用编译模型的实际 geom 名（terrain 的
    # hull 数随数据集变化，cfg 里的占位 range(160) 有超量名会被拒绝）。
    terrain_model_local = mujoco.MjModel.from_xml_path(TERRAIN_XML)
    terrain_geom_names = tuple(
        f"motion_matched_terrain/{mujoco.mj_id2name(terrain_model_local, mujoco.mjtObj.mjOBJ_GEOM, g)}"
        for g in range(terrain_model_local.ngeom)
        # 后端剥离纯视觉 geom（contype=0）——与实体声明同一过滤
        if "_visual" not in (mujoco.mj_id2name(terrain_model_local, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
    )
    from dataclasses import replace as _dc_replace

    for group in cfg.observations.values():
        for term in group.terms.values():
            ray_pattern = getattr(term, "params", {}).get("ray_pattern")
            if ray_pattern is not None:
                term.params["ray_pattern"] = _dc_replace(
                    ray_pattern, allowed_geom_names=terrain_geom_names
                )
    # critic 的 link_pos/link_rot body_names 在源任务由 perceptive_shadowing_cfg
    # 的 __post_init__ 填 link_of_interests；这里做等价填充（短名 → .* 正则）。
    from .configs.g1 import perceptive_shadowing_cfg as _ps_cfg

    links = [" .*" + name for name in (_ps_cfg.motion_reference_cfg.link_of_interests or [])]
    for term_name in ("link_pos", "link_rot"):
        term = cfg.observations["critic"].terms.get(term_name)
        if term is not None:
            term.params["asset_cfg"].body_names = [n.strip() for n in links]
    _normalize_body_selectors(cfg)
    return cfg


def make_perceptive_shadowing_env(
    cfg: ManagerBasedRlEnvCfg,
    num_envs: int = 1,
    backend_type: str = "mujoco",
) -> "ShadowingManagerBasedEnv":
    from unilab.base.backend_factory import create_backend, env_backend_kwargs
    from unilab.envs.manager_based_rl_env import _resolve_backend_entity_contract

    if not isinstance(cfg, ManagerBasedRlEnvCfg):
        raise TypeError(f"expected ManagerBasedRlEnvCfg, got {type(cfg).__name__}")
    if not isinstance(num_envs, bool) and (not isinstance(num_envs, int) or num_envs <= 0):
        raise ValueError(f"num_envs must be a positive int, got {num_envs!r}")
    base_name, body_state_requested, tracked_body_names = _resolve_backend_entity_contract(cfg)
    backend_kwargs = env_backend_kwargs(cfg)
    backend_kwargs["base_name"] = base_name
    if backend_type in {"mujoco", "mjwarp"} and tracked_body_names is not None:
        backend_kwargs["tracked_body_names"] = tracked_body_names
        if backend_type == "mjwarp":
            backend_kwargs["add_body_sensors"] = True
    backend = create_backend(
        backend_type,
        cfg.scene,
        num_envs,
        cfg.sim_dt,
        body_state_required=body_state_requested,
        **backend_kwargs,
    )
    manager = _construct_motion_reference(num_envs, cfg.device if hasattr(cfg, "device") else "cpu")
    # terrain shim：match_scene 需要的 terrain_origins/难度布局（mjlab importer
    # 的等价物；origins 来自 builder 的 meta，含网格居中偏移）。
    import yaml as _yaml
    from types import SimpleNamespace as _NS

    meta = _yaml.safe_load(open(os.path.join(TERRAIN_DIR, "motion_matched_terrain_meta.yaml")))
    cells = meta["cells"]
    n_rows = max(c["row"] for c in cells) + 1
    n_cols = max(c["col"] for c in cells) + 1
    terrain_origins = np.zeros((n_rows, n_cols, 3))
    subterrain_cfgs = []
    for c in cells:
        terrain_origins[c["row"], c["col"]] = c["origin"]
        subterrain_cfgs.append(_NS(difficulty=c["difficulty"]))

    class _TerrainShim:
        pass

    terrain_shim = _TerrainShim()
    import torch as _torch

    terrain_shim.terrain_origins = _torch.as_tensor(terrain_origins, dtype=_torch.float32)
    terrain_shim.subterrain_specific_cfgs = subterrain_cfgs
    _TERRAIN_SHIM_SINGLETON.append(terrain_shim)
    try:
        env = ShadowingManagerBasedEnv(cfg, backend, num_envs)
    except Exception:
        backend.cleanup_scene_assets()
        raise
    env = ShadowingManagerBasedEnv(cfg, backend, num_envs)
    # manager 的 env_origins：unilab 是方法，InstinctMJ 是张量属性
    manager._env_origins = env.scene.env_origins(env.device)

    class _SceneShim:
        terrain = terrain_shim

    for buffer in manager.motion_buffers.values():
        buffer.match_scene(_SceneShim())
    print("[shadowing] motion-reference origins aligned with scene terrain")
    # 两段式初始化第二段延后：read_plan 在 env 初始化晚期才编译，
    # 首次 reset/step 前由 _bind_motion_reference 完成真实体绑定。
    env.register_motion_reference(manager)
    return env


def _construct_motion_reference(num_envs: int, device: str):
    """两段式初始化第一段：数据集加载与 motion buffer 就绪。

    实体先挂轻量存根（num_envs 对齐的 default_root_state + 关节限位），
    env 构建完成后由工厂重绑真实 EntityAdapter。
    """
    import copy as _copy

    import torch

    from .configs.g1 import perceptive_shadowing_cfg as _ps_cfg
    from .motion_reference import MotionReferenceManager, MotionReferenceManagerCfg

    dataset_root = os.path.join(_ASSETS, "motions/20251116_50cm_kneeClimbStep1")
    mr_cfg: MotionReferenceManagerCfg = _copy.deepcopy(_ps_cfg.motion_reference_cfg)
    for buffer in mr_cfg.motion_buffers.values():
        buffer.path = dataset_root
        buffer.metadata_yaml = os.path.join(dataset_root, "metadata.yaml")

    model = mujoco.MjModel.from_xml_path(ROBOT_XML)
    joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(model.njnt)
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    ]
    limits = model.jnt_range[1:].astype("float32")
    _joint_names = list(joint_names)
    _joint_pos_limits = torch.from_numpy(
        np.stack([-limits, limits], axis=-1).reshape(1, -1, 2)
    )
    _num_envs = int(num_envs)

    class _StubData:
        joint_pos_limits = _joint_pos_limits

    class _StubView:
        data = _StubData()
        joint_names = _joint_names

    class _StubEntityData:
        default_root_state = torch.zeros(_num_envs, 13)
        # manager 把实体本身当 articulation_view 传给 MotionBuffer
        joint_pos_limits = _joint_pos_limits

    class _StubEntity:
        name = "robot"
        data = _StubEntityData()
        joint_names = _joint_names
        num_joints = len(_joint_names)
        body_names = [f"robot/{n}" for n in (
            "torso_link", "pelvis", "left_hip_pitch_link", "left_hip_roll_link", "left_hip_yaw_link",
            "left_knee_link", "left_ankle_pitch_link", "left_ankle_roll_link",
            "right_hip_pitch_link", "right_hip_roll_link", "right_hip_yaw_link",
            "right_knee_link", "right_ankle_pitch_link", "right_ankle_roll_link",
            "waist_yaw_link", "waist_roll_link", "waist_pitch_link",
            "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
            "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
            "right_shoulder_pitch_link", "right_shoulder_roll_link", "right_shoulder_yaw_link",
            "right_elbow_link", "right_wrist_roll_link", "right_wrist_pitch_link", "right_wrist_yaw_link",
        )]
        num_bodies = len(body_names)
        articulation_view = _StubView()

    manager = MotionReferenceManager(mr_cfg)
    manager.edit_spec(None, {"robot": _StubEntity()})
    manager.initialize(None, None, None, device)
    manager._is_entity_bound = False
    _MOTION_REFERENCE_SINGLETON.append(manager)
    return manager


class ShadowingManagerBasedEnv(ManagerBasedRlEnv):
    """Serves the ported MotionReferenceManager through the scene mapping.

    ``scene_get(mdp, env, "motion_reference")`` resolves here; the manager is
    constructed by the env factory wiring and bound to the read plan.
    """

    def __init__(self, cfg, backend, num_envs: int) -> None:
        self._shadowing_motion_reference = None
        super().__init__(cfg, backend, num_envs)

    def register_motion_reference(self, manager) -> None:
        self._shadowing_motion_reference = manager

    def _bind_motion_reference(self) -> None:
        if self._shadowing_motion_reference is None or self._shadowing_motion_reference._is_entity_bound:
            return
        from .mdp.entity_api import EntityDataAdapter

        adapter = EntityDataAdapter(self, self.scene["robot"], "motion_reference")
        self._shadowing_motion_reference.edit_spec(None, {"robot": adapter})
        self._shadowing_motion_reference._initialize_data()
        self._shadowing_motion_reference._is_entity_bound = True

    def advance_physics(self, ctrl):
        self._bind_motion_reference()
        if self._shadowing_motion_reference is not None:
            self._shadowing_motion_reference.update(self.cfg.ctrl_dt)
        return super().advance_physics(ctrl)

    def reset(self, *args, **kwargs):
        self._bind_motion_reference()
        return super().reset(*args, **kwargs)

    def __getitem__(self, name: str):
        if name == "motion_reference" and self._shadowing_motion_reference is not None:
            return self._shadowing_motion_reference
        return super().__getitem__(name)

    def __contains__(self, name: object) -> bool:
        if name == "motion_reference" and self._shadowing_motion_reference is not None:
            return True
        return super().__contains__(name)


def register() -> None:
    from unilab.base import registry

    registry.register_env_config("G1PerceptiveShadowing", build_shadowing_env_cfg)
    for backend in ("mujoco", "mjwarp"):
        registry.register_env(
            "G1PerceptiveShadowing", make_perceptive_shadowing_env, sim_backend=backend
        )


__all__ = [
    "ShadowingManagerBasedEnv",
    "build_shadowing_env_cfg",
    "make_perceptive_shadowing_env",
    "register",
]


def _normalize_body_selectors(cfg: ManagerBasedRlEnvCfg) -> None:
    """Rewrite mjlab-style short body names to full-regex selectors.

    InstinctMJ's ``SceneEntityCfg(body_names="torso_link")`` relies on mjlab's
    suffix matching; unilab's pinned matcher is full-regex ``re.match`` over
    the scene-qualified names (``robot/torso_link``), so short names gain a
    ``.*`` prefix. Joint selectors in the ported cfg already start with ``.*``.
    """
    def fix_value(value):
        if isinstance(value, str) and value and not value.startswith((".", "^")) and "/" not in value:
            return ".*" + value
        if isinstance(value, (list, tuple)):
            return type(value)(fix_value(v) for v in value)
        return value

    def fix_params(params):
        if not isinstance(params, dict):
            return
        for value in params.values():
            if hasattr(value, "body_names") and getattr(value, "name", None):
                bn = value.body_names
                if isinstance(bn, str):
                    value.body_names = fix_value(bn)
                elif isinstance(bn, (list, tuple)):
                    value.body_names = type(bn)(fix_value(v) for v in bn)
            elif isinstance(value, dict):
                fix_params(value)

    for manager in (cfg.observations, cfg.rewards, cfg.events, cfg.terminations, cfg.curriculum, cfg.commands):
        if not isinstance(manager, dict):
            continue
        for term_cfg in manager.values():
            params = getattr(term_cfg, "params", None)
            if params:
                fix_params(params)


_MOTION_REFERENCE_SINGLETON = []
_TERRAIN_SHIM_SINGLETON = []
"""MotionReferenceManager 任务级单例（EntityScene 补丁的回退源）。

单任务假设：perceptive shadowing 场景在同一进程内只有一个 motion_reference
住户；多任务共存时改为按 env 注册。
"""


def _patch_motion_reference_scene_access() -> None:
    """让 motion_reference 作为任务自有住户对 unilab 场景解析可见。

    1) ``SceneEntityCfg.resolve`` 对 motion_reference 短路——manager 自持
       joint/link 索引（mjlab SceneEntity 兼容接口），无需实体解析。
    2) ``EntityScene.__getitem__`` 回退到任务注册的 manager 实例（按 scene
       id；单任务假设，见 _MOTION_REFERENCE_BY_SCENE）。
    """
    from unilab.base.entity import EntityScene
    from unilab.managers.scene_entity_config import SceneEntityCfg

    if getattr(SceneEntityCfg.resolve, "_shadowing_patched", False):
        return
    orig_resolve = SceneEntityCfg.resolve

    def resolve(self, scene):
        if self.name == "motion_reference":
            return None
        return orig_resolve(self, scene)

    resolve._shadowing_patched = True
    SceneEntityCfg.resolve = resolve

    orig_getitem = EntityScene.__getitem__

    def getitem(self, name):
        try:
            return orig_getitem(self, name)
        except KeyError:
            if name == "motion_reference" and _MOTION_REFERENCE_SINGLETON:
                return _MOTION_REFERENCE_SINGLETON[-1]
            raise

    EntityScene.__getitem__ = getitem


_patch_motion_reference_scene_access()


def _patch_command_term_device() -> None:
    """unilab term 基类暴露 ``_device``/``_env``；移植代码用 mjlab 风格 ``.device``。"""
    from unilab.managers.command_manager import CommandTerm
    from unilab.managers.manager_base import ManagerTermBase

    if not hasattr(CommandTerm, "device"):
        CommandTerm.device = property(lambda self: getattr(self, "_device", None) or self._env.device)
    if not hasattr(ManagerTermBase, "device"):
        ManagerTermBase.device = property(lambda self: self._env.device)


_patch_command_term_device()


def _patch_debug_reset_transaction() -> None:
    """一次性诊断：打印事务 begin_ids 与写入 ids（SHADOWING_DEBUG 时）。"""
    import os as _os

    if not _os.environ.get("SHADOWING_DEBUG"):
        return
    from unilab.base import reset_state as _rs

    orig = _rs.ResetStateTransaction.write_entity_state

    def patched(self, *args, **kwargs):
        env_ids = args[1] if len(args) > 1 else kwargs.get("env_ids")
        print("[dbg-tx] write_entity_state ids:", env_ids,
              "| begin_ids:", None if self._begin_ids is None else self._begin_ids.tolist())
        return orig(self, *args, **kwargs)

    _rs.ResetStateTransaction.write_entity_state = patched


_patch_debug_reset_transaction()
