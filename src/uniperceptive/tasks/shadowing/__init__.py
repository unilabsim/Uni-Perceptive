"""G1 perceptive shadowing task (InstinctMJ supermimic branch port)."""

from __future__ import annotations

from . import env as _env  # noqa: F401
from . import motion_reference as _motion_reference  # noqa: F401
from .env import register as register_task  # noqa: F401

__all__ = ["motion_reference", "register_task"]
