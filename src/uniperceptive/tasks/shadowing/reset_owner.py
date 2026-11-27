"""Shadowing 任务的 fused reset owner。

unilab 的 reset 事务是 device-resident 张量通道（`begin_tensor(mask)`），
physical entity 的 joint patch 写在该通道下不可用；任务自定义的"按参考状态
重置"走官方的 **ResetOwner** 扩展点：`reset_transaction(env_ids)` 在事务
commit 前执行（root/joint 写入在此完成），`reset_committed(env_ids)` 在
commit 后执行（motion_reference 的 buffer 重分配/时钟重置，对应 InstinctMJ
里 sensor 的 reset 生命周期）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from unilab.envs import ManagerBasedRlEnv
from unilab.managers.reset_owner import ResetOwner, ResetOwnerCfg


class ShadowingResetOwner(ResetOwner):
    """接管 shadowing 任务的 reset：参考状态重置 + motion_reference 生命周期。"""

    def reset_transaction(self, env_ids: torch.Tensor) -> dict[str, float]:
        from .mdp.events.motion_reference import reset_robot_state_by_reference

        reset_robot_state_by_reference(self._env, env_ids)
        return {}

    def reset_committed(self, env_ids: torch.Tensor) -> dict[str, float]:
        from .env import _MOTION_REFERENCE_SINGLETON

        if _MOTION_REFERENCE_SINGLETON:
            manager = _MOTION_REFERENCE_SINGLETON[-1]
            reset = getattr(manager, "reset", None)
            if callable(reset):
                ids: Sequence[int] | torch.Tensor = env_ids
                reset(env_ids=ids)
        return {}


@dataclass(kw_only=True)
class ShadowingResetOwnerCfg(ResetOwnerCfg):
    func: type = ShadowingResetOwner


__all__ = ["ShadowingResetOwner", "ShadowingResetOwnerCfg"]