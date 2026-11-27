"""Lazy placeholder for the not-yet-ported height-field terrain configs.

Only referenced as an optional field annotation in the ported trimesh cfgs
(``perlin_cfg: PerlinPlaneTerrainCfg | None``); the shadowing task leaves it
None. Importing the symbol here is a no-op placeholder.
"""

from __future__ import annotations

from typing import Any

PerlinPlaneTerrainCfg = Any

__all__ = ["PerlinPlaneTerrainCfg"]
