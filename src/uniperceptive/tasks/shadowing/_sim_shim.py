"""mjlab ``sim`` cfg shim (the runtime sim settings live in the conf YAML)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(kw_only=True)
class MujocoCfg:
    timestep: float = 0.005
    iterations: int = 10
    ls_iterations: int = 20
    ccd_iterations: int = 128


@dataclass(kw_only=True)
class SimCfg:
    mujoco: MujocoCfg = field(default_factory=MujocoCfg)
    nconmax: int = 128
    njmax: int = 512
    contact_sensor_maxmatch: int = 128


@dataclass(kw_only=True)
class _SimUtils:
    def __getattr__(self, name: str):
        raise NotImplementedError(f"sim_utils.{name} moves to the conf YAML in the UniLab runtime.")


sim_utils = _SimUtils()

__all__ = ["SimCfg", "MujocoCfg", "sim_utils"]
