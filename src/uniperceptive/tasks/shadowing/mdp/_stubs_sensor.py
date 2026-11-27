"""Placeholders for mjlab sensor types referenced by the ported mdp terms.

``ContactSensor`` reads move onto UniLab's site-sensor / body-pair contact
views at wiring time; ``RayCaster`` (height-scanner randomization) moves onto
the task-owned ``perception`` patterns. ``Builtin*Actuator`` checks map onto
UniLab's actuator model during the action wiring.
"""

from __future__ import annotations

from typing import Any


class ContactSensor:  # pragma: no cover - wiring replaces reads
    """Type-checking placeholder for ``mjlab.sensor.ContactSensor``."""


class RayCaster:  # pragma: no cover - wiring replaces reads
    """Type-checking placeholder for ``mjlab.sensor.RayCastSensor``."""


BuiltinPdActuator = Any
BuiltinPositionActuator = Any
BuiltinVelocityActuator = Any

__all__ = ["ContactSensor", "RayCaster", "BuiltinPdActuator", "BuiltinPositionActuator", "BuiltinVelocityActuator"]


class Entity:  # pragma: no cover - placeholder, used under TYPE_CHECKING only
    """Type-checking placeholder for ``mjlab.entity.Entity``."""
