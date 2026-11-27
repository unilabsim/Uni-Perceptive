"""Placeholders for mjlab event-manager helpers pending UniLab wiring.

``RecomputeLevel`` / ``requires_model_fields`` gate model-field recompute
scheduling in mjlab's event manager; UniLab's pinned model-field event terms
recompute through their own reset-payload contract. Until the events are
adapted (next migration step) these are inert markers.
"""

from __future__ import annotations

from enum import IntEnum


class RecomputeLevel(IntEnum):
    NEVER = 0
    ON_RESET = 1
    EVERY_STEP = 2
    set_const_fixed = 3  # mjlab: fix a model field as constant after first resolution


def requires_model_fields(*args, **kwargs):
    """No-op marker; real scheduling is decided by the UniLab event wiring."""

    def decorator(func):
        return func

    return decorator


__all__ = ["RecomputeLevel", "requires_model_fields"]
