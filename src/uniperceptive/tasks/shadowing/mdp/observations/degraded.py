"""观测准备期的冷探测包装。

unilab 观测 manager 在 ``_prepare_terms`` 阶段会对每个 term 做一次形状探测，
此时 packed read plan 尚未编译——原生 term（projected_gravity 等）直接要求
read plan。包装器在 read plan 缺失时返回全零探测（形状一致），绑定后透传
真实 term。
"""

from __future__ import annotations

from typing import Callable

import torch


def degraded(term: Callable, width: int) -> Callable:
    import functools

    @functools.wraps(term)
    def wrapper(env, **params):
        read_plan = getattr(env.scene, "read_plan", None)
        if read_plan is None:
            return torch.zeros(env.num_envs, width, device=torch.device(env.device))
        return term(env, **params)

    # 关键：把原生 term 的张量读声明元数据（body 字段/名字声明）复制到包装上，
    # 否则 read-plan 编译时收集不到该 term 需要的字段（ang_vel 等为 None）。
    wrapper.__dict__.update(getattr(term, "__dict__", {}))
    wrapper._shadowing_degraded = True
    return wrapper


def flattened(term: Callable) -> Callable:
    """把 (N, frames, dim) 类 term 展平为 (N, frames*dim)。

    unilab 拼接的 rank 约定按"去掉 num_envs 维后的形状"一致；命令类参考
    （10 帧 × 维）需展平成 (N, frames*dim)，与 InstinctMJ obs_format 的
    拼接语义一致（SuperMimic 网络输入本来就是全展平拼接）。
    """

    def wrapper(env, **params):
        obs = term(env, **params)
        return obs.reshape(obs.shape[0], -1)

    wrapper._shadowing_flattened = True
    return wrapper
