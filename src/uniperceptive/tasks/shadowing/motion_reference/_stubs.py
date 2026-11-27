"""Placeholder stand-ins for the mjlab framework types the motion-reference
port was built against.

UniLab has no ``Sensor``/``Scene`` registry; the wiring layer (task-owned env
factory, added in a later migration step) drives the manager's lifecycle
methods (``edit_spec`` / ``initialize`` / ``update``) explicitly. These stubs
only exist so the ported module imports and its logic stays line-comparable
with InstinctMJ until the wiring replaces them with real UniLab contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class Sensor:
    """No-op base for the ported ``MotionReferenceManager``.

    The manager overrides every lifecycle method itself and calls
    ``super().__init__()`` with no arguments.
    """

    def __init__(self) -> None:
        pass

    def reset(self, env_ids=None) -> None:
        """mjlab Sensor.reset 的空实现（manager 的 reset 会 super 调用它）。"""
        return None

    def update(self, dt) -> None:
        """mjlab Sensor.update 的空实现（manager 的 update 会 super 调用它）。"""
        return None


@dataclass
class SensorCfg:
    """No-op base for ``MotionReferenceManagerCfg`` (mjlab ``SensorCfg``)."""

    name: str = ""
    debug_vis: bool = False

    def build(self) -> Any:
        raise NotImplementedError("SensorCfg stub has no build(); use the task wiring layer.")


class Scene:
    """Type-checking placeholder for ``mjlab.scene.Scene``."""

    def __getitem__(self, name: str) -> Any:  # pragma: no cover - placeholder
        raise NotImplementedError("Scene stub is not runtime-wired yet.")


class Entity:  # pragma: no cover - placeholder, used under TYPE_CHECKING only
    """Type-checking placeholder for ``mjlab.entity.Entity``."""


class DebugVisualizer:  # pragma: no cover - placeholder, used under TYPE_CHECKING only
    """Type-checking placeholder for ``mjlab.viewer.debug_visualizer.DebugVisualizer``."""


__all__ = ["Sensor", "SensorCfg", "Scene", "Entity", "DebugVisualizer"]
