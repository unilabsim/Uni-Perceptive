"""Ported InstinctMJ monitors (shim: classes wired in the env factory step)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(kw_only=True)
class MonitorTermCfg:
    func: object = None
    params: dict = field(default_factory=dict)


class _MonitorStub:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Monitor terms land with the env factory wiring (step 3c); the "
            "perceptive training metrics do not affect policy inputs."
        )


MotionReferenceMonitorTerm = _MonitorStub
ShadowingPositionMonitorTerm = _MonitorStub
ShadowingRotationMonitorTerm = _MonitorStub
ShadowingJointPosMonitorTerm = _MonitorStub
ShadowingJointVelMonitorTerm = _MonitorStub
ShadowingLinkPosMonitorTerm = _MonitorStub
ActuatorMonitorTerm = _MonitorStub
ShadowingBasePosMonitorTerm = _MonitorStub

__all__ = [name for name in globals() if not name.startswith("_")]
