"""Local stand-ins for the mjlab terrain-framework types.

The motion-matched terrain path needs ``SubTerrainCfg`` (config base),
``TerrainGeometry`` / ``TerrainOutput`` (generator outputs that carry MuJoCo
geoms) and ``make_plane``. UniLab's ``unisim.terrain.generator`` is
heightfield-only (``TerrainOutput`` = heights + origin, exported as one PNG
hfield asset) and cannot carry mesh geoms, so the shadowing port keeps the
mjlab-shaped contracts here. The wiring layer (step 3c) turns the generated
geometry into a standalone terrain-entity MJCF that UniLab composes into the
scene.

``PerlinPlaneTerrainCfg`` and the other Perlin configs are referenced by the
parkour-only builders kept in ``mesh_terrains.py`` for source parity; they are
not ported and raise on use.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import trimesh


@dataclass(kw_only=True)
class SubTerrainCfg:
    """mjlab-shaped sub-terrain config base (``proportion``/``size``)."""

    proportion: float = 1.0
    size: tuple[float, float] = (10.0, 10.0)
    flat_patch_sampling: dict[str, Any] | None = None


@dataclass
class TerrainGeometry:
    """One terrain geom entry (mjlab keeps the built MjGeom handle)."""

    geom: Any = None
    name: str | None = None


@dataclass
class TerrainOutput:
    """mjlab-shaped generator output: origin + geom list (+ optional mesh)."""

    origin: np.ndarray
    geometries: list[TerrainGeometry] = field(default_factory=list)
    meshes: list[trimesh.Trimesh] = field(default_factory=list)
    flat_patches: dict[str, np.ndarray] | None = None


def make_plane(
    size: tuple[float, float],
    height: float,
    **kwargs: Any,
) -> trimesh.Trimesh:
    """Flat ground patch as a trimesh box (mjlab ``make_plane`` equivalent)."""
    plane = trimesh.creation.box(
        extents=[size[0], size[1], abs(height) if height else 0.1]
    )
    plane.apply_translation([0.0, 0.0, -(abs(height) if height else 0.1) / 2.0])
    return plane


class _NotPorted:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("Perlin terrain configs are parkour-only and not ported.")


PerlinPlaneTerrainCfg = _NotPorted
PerlinDiscreteObstaclesTerrainCfg = _NotPorted
PerlinInvertedPyramidSlopedTerrainCfg = _NotPorted
PerlinInvertedPyramidStairsTerrainCfg = _NotPorted
PerlinPyramidStairsTerrainCfg = _NotPorted
PerlinSquareGapTerrainCfg = _NotPorted

__all__ = [
    "SubTerrainCfg",
    "TerrainGeometry",
    "TerrainOutput",
    "make_plane",
    "PerlinPlaneTerrainCfg",
]
