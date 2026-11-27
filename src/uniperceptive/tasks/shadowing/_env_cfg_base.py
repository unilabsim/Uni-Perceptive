"""Minimal base for the ported perceptive env cfg (mjlab InstinctRlEnvCfg).

The UniLab runtime assembles managers through ManagerBasedRlEnvCfg; this base
keeps the ported cfg dataclass tree importable while the env factory (env.py)
translates it. Fields mirror InstinctMJ's manager dict layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(kw_only=True)
class EnvCfgBase:
    decimation: int = 4
    episode_length_s: float = 10.0
    sim_dt: float = 0.005
    commands: dict = field(default_factory=dict)
    actions: dict = field(default_factory=dict)
    observations: dict = field(default_factory=dict)
    rewards: dict = field(default_factory=dict)
    events: dict = field(default_factory=dict)
    curriculum: dict = field(default_factory=dict)
    terminations: dict = field(default_factory=dict)
    monitors: dict = field(default_factory=dict)

    def validate(self) -> None:
        return None
