"""Root 系观测的任务包装（navigation 先例模式）。

unilab 的 read-plan 编译按 term 声明的 ``tensor_body_names`` 收集字段；原生
root 系 term（projected_gravity/base_ang_vel/base_lin_vel）没有冷探测路径，
且管理器准备期的形状探测发生在 read plan 编译之前——照 navigation 的
``projected_gravity_body`` 模式包装：类声明 + 冷探测零返回。

joint 系（joint_pos_rel/joint_vel_rel）不包装：unilab 的 read-spec 收集按
函数身份特判原生函数，且它们自带冷探测。
"""

from __future__ import annotations

from typing import Any

import torch

from unilab.envs import ManagerBasedRlEnv
from unilab.managers import ManagerTermBase, ManagerTermBaseCfg
from unilab.utils.math import quat_apply_inverse

_TORSO = "robot/torso_link"


def _cold_probe(env: ManagerBasedRlEnv, width: int) -> torch.Tensor | None:
    read_plan = getattr(env.scene, "read_plan", None)
    if read_plan is None:
        return torch.zeros(env.num_envs, width, device=torch.device(env.device))
    return None


def _torso_view(env: ManagerBasedRlEnv, term_name: str):
    from unilab.envs.mdp.observations import require_read_plan

    asset = env.scene["robot"]
    read_plan = require_read_plan(env, term_name)
    return asset, read_plan.body_tensor_view(asset, (_TORSO,))


class _RootBodyTerm(ManagerTermBase):
    entity_name = "robot"

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        super().__init__(env)

    @property
    def tensor_body_names(self) -> tuple[str, ...]:
        return (_TORSO,)


class projected_gravity_body(_RootBodyTerm):
    """躯干系投影重力（R^T ĝ），mjlab/InstinctMJ 约定：直立 → (0,0,-1)。"""

    def __call__(self, env: ManagerBasedRlEnv, **params: Any) -> torch.Tensor:
        del params
        probe = _cold_probe(env, 3)
        if probe is not None:
            return probe
        asset, view = _torso_view(env, "projected_gravity_body")
        gravity = asset.data.gravity_vec_w(env.device)
        if gravity.ndim == 1:
            gravity = gravity[None, :]
        return quat_apply_inverse(view.quat_w[:, 0, :], gravity.expand(view.quat_w.shape[0], 3))


class base_ang_vel_body(_RootBodyTerm):
    def __call__(self, env: ManagerBasedRlEnv, **params: Any) -> torch.Tensor:
        del params
        probe = _cold_probe(env, 3)
        if probe is not None:
            return probe
        _, view = _torso_view(env, "base_ang_vel_body")
        return quat_apply_inverse(view.quat_w[:, 0, :], view.ang_vel_w[:, 0, :])


class base_lin_vel_body(_RootBodyTerm):
    def __call__(self, env: ManagerBasedRlEnv, **params: Any) -> torch.Tensor:
        del params
        probe = _cold_probe(env, 3)
        if probe is not None:
            return probe
        _, view = _torso_view(env, "base_lin_vel_body")
        return quat_apply_inverse(view.quat_w[:, 0, :], view.lin_vel_w[:, 0, :])


__all__ = ["projected_gravity_body", "base_ang_vel_body", "base_lin_vel_body"]