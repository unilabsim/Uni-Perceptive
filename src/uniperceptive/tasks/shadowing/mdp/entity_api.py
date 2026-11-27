"""mjlab-style entity/data access adapters over UniLab reads.

The ported InstinctMJ mdp terms speak mjlab's ``asset.data.<field>`` dialect
(``root_link_pos_w``, ``body_link_pos_w[ids]``, ``joint_vel``, ...). UniLab
exposes the same physics through the read-plan tensor views
(``env.scene.read_plan.body_tensor_view`` / ``joint_tensor_view``) and method-
style cold tables (``entity.data.default_joint_pos(device)``). This module
wraps those reads into the mjlab-shaped surface so the ported term bodies stay
line-comparable with InstinctMJ; the wrapper computes from the same UniLab
views the built-in terms use, so numbers follow UniLab's canonical read path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

import torch

if TYPE_CHECKING:
    from unilab.envs import ManagerBasedRlEnv

_ROOT_BODY_FALLBACK = "pelvis"


def _root_body_name(entity: Any) -> str:
    """Full-scene name of the entity's root body (``robot/torso_link`` style)."""
    for name in entity.body_names:
        base = name.split("/", 1)[-1]
        if base in ("torso_link", "pelvis", _ROOT_BODY_FALLBACK) or base.endswith("_link") and base.startswith("torso"):
            return name
    return f"{entity.body_names[0]}" if entity.body_names else _ROOT_BODY_FALLBACK


def require_read_plan(env: "ManagerBasedRlEnv", term_name: str) -> Any:
    read_plan = getattr(env.scene, "read_plan", None)
    if read_plan is None:
        raise RuntimeError(
            f"[{term_name}] env.scene.read_plan is not available yet; "
            "mjlab-style entity adapters require a bound read plan."
        )
    return read_plan


class EntityDataAdapter:
    """mjlab-shaped read view over one UniLab entity.

    Construct per term call (cheap: one body view + one joint view); the
    underlying views hit UniLab's packed read path shared with the built-ins.
    """

    def __init__(self, env: "ManagerBasedRlEnv", entity: Any, term_name: str = "entity_adapter") -> None:
        self._env = env
        self._entity = entity
        self._term_name = term_name
        self._device = torch.device(env.device)
        self._body_names = tuple(entity.body_names)
        self._root_index = (
            self._body_names.index(_root_body_name(entity)) if _root_body_name(entity) in self._body_names else 0
        )
        # 懒视图：read_plan 在 env 初始化晚期才编译；冷表属性（default_root_state 等）
        # 不依赖视图，manager 重绑只用到它们。
        self._view = None
        self._joint_view = None
        self._views_degraded = False

    def _ensure_views(self) -> None:
        if self._view is not None or self._views_degraded:
            return
        read_plan = getattr(self._env.scene, "read_plan", None)
        if read_plan is None:
            # 管理器构造期的预填充读（命令 _update_command 等）：read_plan 在
            # 全部 manager 准备完成后才编译。降级为全零读，首个绑定后的
            # reset/step 起返回真实值；一次性告警避免静默。
            if not getattr(self._env, "_shadowing_degraded_read_warned", False):
                self._env._shadowing_degraded_read_warned = True
                print(f"[entity_adapter:{self._term_name}] read_plan 未绑定，降级为零读（构造期预填充）")
            self._views_degraded = True
            return
        self._view = read_plan.body_tensor_view(self._entity, self._body_names)
        self._joint_view = read_plan.joint_tensor_view(self._entity)

    # -- names ------------------------------------------------------------

    @property
    def body_names(self) -> tuple[str, ...]:
        return self._body_names

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(self._entity.joint_names)

    @property
    def num_bodies(self) -> int:
        return len(self._body_names)

    @property
    def num_joints(self) -> int:
        return len(self._entity.joint_names)

    # -- root link state (mjlab: asset.data.root_link_*) -------------------

    def _view_or_zeros(self, field: str, width: int) -> torch.Tensor:
        self._ensure_views()
        if self._views_degraded:
            return torch.zeros(self._env.num_envs, width, device=self._device)
        return getattr(self._view, field)

    @property
    def root_link_pos_w(self) -> torch.Tensor:
        self._ensure_views()
        if self._views_degraded:
            return torch.zeros(self._env.num_envs, 3, device=self._device)
        return self._view.pos_w[:, self._root_index, :]

    @property
    def root_link_quat_w(self) -> torch.Tensor:
        self._ensure_views()
        if self._views_degraded:
            return torch.zeros(self._env.num_envs, 4, device=self._device)
        return self._view.quat_w[:, self._root_index, :]

    @property
    def root_link_lin_vel_w(self) -> torch.Tensor:
        self._ensure_views()
        if self._views_degraded:
            return torch.zeros(self._env.num_envs, 3, device=self._device)
        return self._view.lin_vel_w[:, self._root_index, :]

    @property
    def root_link_ang_vel_w(self) -> torch.Tensor:
        self._ensure_views()
        if self._views_degraded:
            return torch.zeros(self._env.num_envs, 3, device=self._device)
        return self._view.ang_vel_w[:, self._root_index, :]

    @property
    def root_link_lin_vel_b(self) -> torch.Tensor:
        from unilab.utils.math import quat_apply_inverse

        return quat_apply_inverse(self.root_link_quat_w, self.root_link_lin_vel_w)

    @property
    def root_link_ang_vel_b(self) -> torch.Tensor:
        from unilab.utils.math import quat_apply_inverse

        return quat_apply_inverse(self.root_link_quat_w, self.root_link_ang_vel_w)

    # -- body link state (mjlab: asset.data.body_link_* full tensors) -------

    @property
    def body_link_pos_w(self) -> torch.Tensor:
        self._ensure_views()
        if self._views_degraded:
            return torch.zeros(self._env.num_envs, len(self._body_names), 3, device=self._device)
        return self._view.pos_w

    @property
    def body_link_quat_w(self) -> torch.Tensor:
        self._ensure_views()
        if self._views_degraded:
            return torch.zeros(self._env.num_envs, len(self._body_names), 4, device=self._device)
        return self._view.quat_w

    @property
    def body_link_lin_vel_w(self) -> torch.Tensor:
        self._ensure_views()
        if self._views_degraded:
            return torch.zeros(self._env.num_envs, len(self._body_names), 3, device=self._device)
        return self._view.lin_vel_w

    @property
    def body_link_ang_vel_w(self) -> torch.Tensor:
        self._ensure_views()
        if self._views_degraded:
            return torch.zeros(self._env.num_envs, len(self._body_names), 3, device=self._device)
        return self._view.ang_vel_w

    # -- joints -------------------------------------------------------------

    @property
    def joint_pos(self) -> torch.Tensor:
        self._ensure_views()
        if self._views_degraded:
            return torch.zeros(self._env.num_envs, len(self._entity.joint_names), device=self._device)
        return self._joint_view.joint_pos

    @property
    def joint_vel(self) -> torch.Tensor:
        self._ensure_views()
        if self._views_degraded:
            return torch.zeros(self._env.num_envs, len(self._entity.joint_names), device=self._device)
        return self._joint_view.joint_vel

    @property
    def joint_acc(self) -> torch.Tensor:
        acc = getattr(self._joint_view, "joint_acc", None)
        if acc is None:
            raise NotImplementedError("joint_acc read is not available on this backend view yet.")
        return acc

    # -- cold tables (mjlab attribute style, unilab method style) -----------

    def _cold(self, name: str) -> torch.Tensor:
        return getattr(self._entity.data, name)(self._device)

    @property
    def default_joint_pos(self) -> torch.Tensor:
        return self._cold("default_joint_pos")

    @property
    def default_joint_vel(self) -> torch.Tensor:
        return self._cold("default_joint_vel")

    @property
    def default_joint_pos_nominal(self) -> torch.Tensor:
        table = getattr(self._entity.data, "default_joint_pos_nominal", None)
        if table is None:
            return self._cold("default_joint_pos")
        return table(self._device) if callable(table) else table

    @property
    def soft_joint_pos_limits(self) -> torch.Tensor:
        return self._cold("soft_joint_pos_limits")

    @property
    def default_root_state(self) -> torch.Tensor:
        """mjlab 形状 (num_envs, 13)：unilab 冷表是 (1, 13)，按 env 广播。"""
        table = self._entity.data.default_root_state(self._device)
        if table.shape[0] == 1 and self._env.num_envs > 1:
            table = table.expand(self._env.num_envs, -1)
        return table.contiguous() if hasattr(table, "contiguous") else table

    @property
    def default_root_state(self) -> torch.Tensor:
        """mjlab 形状 (num_envs, 13)：unilab 冷表是 (1, 13)，按 env 广播。"""
        table = self._entity.data.default_root_state(self._device)
        if table.shape[0] == 1 and self._env.num_envs > 1:
            table = table.expand(self._env.num_envs, -1)
        return table.contiguous() if hasattr(table, "contiguous") else table

    @property
    def gravity_vec_w(self) -> torch.Tensor:
        table = self._entity.data.gravity_vec_w(self._device)
        if table.ndim == 2 and table.shape[0] == 1:
            return table[0]
        return table

    @property
    def qfrc_actuator(self) -> torch.Tensor:
        # NOTE(wiring): applied joint effort read. For the JointPositionAction
        # path the wiring layer publishes the applied torque through the action
        # term; until then this raises so the term cannot silently read zeros.
        raise NotImplementedError("qfrc_actuator adapter pending (action-term wiring, step 3c).")

    @property
    def actuators(self) -> Any:
        return getattr(self._entity, "actuators", ())

    @property
    def indexing(self) -> Any:
        idx = getattr(self._entity, "indexing", None)
        if idx is None:
            raise NotImplementedError("entity.indexing adapter pending (action-term wiring, step 3c).")
        return idx

    @property
    def ctrl(self) -> torch.Tensor:
        buf = getattr(self._entity.data, "control_buffer", None)
        if buf is None:
            raise NotImplementedError("raw ctrl read pending (action-term wiring, step 3c).")
        return buf if torch.is_tensor(buf) else torch.as_tensor(buf)

    # -- identity + matching (mjlab Entity surface) --------------------------

    @property
    def name(self) -> str:
        return self._entity.name

    def find_bodies(self, *args: Any, **kwargs: Any):
        return self._entity.find_bodies(*args, **kwargs)

    def find_joints(self, *args: Any, **kwargs: Any):
        return self._entity.find_joints(*args, **kwargs)

    # -- reset/transaction writes (mjlab write_* surface) --------------------

    def write_root_link_pose_to_sim(self, pose: torch.Tensor, env_ids=None) -> None:
        """mjlab 分离写；unilab 张量 reset 事务要求全宽 mask 写入——先缓存，
        velocity 写入到达时合并成 13-D root_state 走
        ``write_root_state_tensor_to_sim``（device-resident 通道）。"""
        self._pending_root_pose = (pose, env_ids)

    def write_root_link_velocity_to_sim(self, velocity: torch.Tensor, env_ids=None) -> None:
        pose, _pose_env_ids = getattr(self, "_pending_root_pose", (None, None))
        if pose is None:
            raise RuntimeError("write_root_link_velocity_to_sim requires a preceding pose write (mjlab pairing).")
        self._pending_root_pose = None
        root_state = torch.cat([pose, velocity], dim=-1)
        ids = torch.as_tensor(env_ids, device=self._device, dtype=torch.long) if env_ids is not None else None
        if ids is None:
            mask = torch.ones(self._env.num_envs, dtype=torch.bool, device=self._device)
        else:
            mask = torch.zeros(self._env.num_envs, dtype=torch.bool, device=self._device)
            mask[ids] = True
        self._entity.write_root_state_tensor_to_sim(root_state, mask)

    def write_joint_state_to_sim(self, joint_pos: torch.Tensor, joint_vel: torch.Tensor, env_ids=None) -> None:
        ids = torch.as_tensor(env_ids, device=self._device, dtype=torch.long) if env_ids is not None else None
        if ids is None:
            mask = torch.ones(self._env.num_envs, dtype=torch.bool, device=self._device)
        else:
            mask = torch.zeros(self._env.num_envs, dtype=torch.bool, device=self._device)
            mask[ids] = True
        writer = getattr(self._entity, "write_joint_state_to_sim_mask", None)
        if writer is not None:
            try:
                writer(joint_pos, joint_vel, mask)
                return
            except NotImplementedError:
                # physical entity 的封装拒绝 mapped joint mask 写——降级到
                # reset_state 层直写（该层支持 mask + 显式 qpos/qvel 列）。
                pass
        entity = self._entity
        rs = entity._reset_state
        entity._materialize_reset_joint_indices()
        all_ids = np.arange(len(entity.joint_names), dtype=np.int64)
        rs.write_joint_state_mask(
            mask,
            entity._reset_joint_qpos_ids[all_ids],
            entity._reset_joint_qvel_ids[all_ids],
            joint_pos,
            joint_vel,
            term_name="shadowing_adapter_joint_write",
        )


    def write_mocap_pose_to_sim(self, poses: torch.Tensor, env_ids=None, **kwargs: Any) -> None:
        self._entity.write_mocap_pose_to_sim(poses, env_ids=env_ids, **kwargs)

    @property
    def data(self) -> "EntityDataAdapter":
        """mjlab spells reads ``asset.data.<field>``; the adapter is its own data."""
        return self


def _as_index_list(ids: Any) -> list[int]:
    if isinstance(ids, slice):
        return list(range(ids.stop if ids.stop is not None else 10**9))[ids]
    if torch.is_tensor(ids):
        return [int(v) for v in ids.tolist()]
    return [int(v) for v in ids]


def entity_view(env: "ManagerBasedRlEnv", name: str, term_name: str = "entity_adapter") -> EntityDataAdapter:
    """``env.scene[name]`` equivalent returning the mjlab-shaped adapter."""
    entity = env.scene[name]
    if isinstance(entity, EntityDataAdapter):
        return entity
    return EntityDataAdapter(env, entity, term_name)


def scene_get(env: "ManagerBasedRlEnv", name: str, term_name: str = "entity_adapter") -> Any:
    """Scene access that transparently adapts entities but passes through
    non-entity residents (the motion-reference manager, sensors, ...)."""
    resident = env.scene[name]
    from unilab.base.entity import Entity

    if not isinstance(resident, Entity):
        return resident
    return EntityDataAdapter(env, resident, term_name)


__all__ = ["EntityDataAdapter", "entity_view", "scene_get", "require_read_plan"]
