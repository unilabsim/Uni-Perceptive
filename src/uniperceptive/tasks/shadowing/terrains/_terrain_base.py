"""mjlab terrain base pieces, verbatim where small (BSD-3-Clause).

Source: mjlab ``terrains`` (https://github.com/mjlab/mjlab); see NOTICE.
``SubTerrainCfg`` / ``FlatPatchSamplingCfg`` / ``TerrainGeometry`` /
``TerrainOutput`` / ``make_plane`` are copied verbatim (2-space indent
normalized). The framework classes (``TerrainEntity`` / ``TerrainGenerator`` /
their cfgs) are wiring-level and raise until the UniLab scene assembly lands.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class FlatPatchSamplingCfg:
    """Configuration for sampling flat patches on a heightfield surface."""

    num_patches: int = 10
    """Number of flat patches to sample per sub-terrain."""
    patch_radius: float = 0.5
    """Radius of the circular footprint used to test flatness, in meters."""
    max_height_diff: float = 0.05
    """Maximum allowed height variation within the patch footprint, in meters."""
    x_range: tuple[float, float] = (-1e6, 1e6)
    """Allowed range of x coordinates for sampled patches, in meters."""
    y_range: tuple[float, float] = (-1e6, 1e6)
    """Allowed range of y coordinates for sampled patches, in meters."""
    z_range: tuple[float, float] = (-1e6, 1e6)
    """Allowed range of z coordinates (world height) for sampled patches, in meters."""
    grid_resolution: float | None = None
    """Resolution of the grid used for flat-patch detection, in meters."""


@dataclass
class TerrainGeometry:
    geom: mujoco.MjsGeom | None = None
    """MuJoCo geometry spec element, or None."""
    hfield: mujoco.MjsHField | None = None
    """MuJoCo heightfield spec element, or None."""
    color: tuple[float, float, float, float] | None = None
    """RGBA color override for this geometry, or None to use default."""


@dataclass
class TerrainOutput:
    origin: np.ndarray
    """Spawn origin position (x, y, z) in the sub-terrain's local frame."""
    geometries: list[TerrainGeometry]
    """List of geometry elements comprising this terrain."""
    flat_patches: dict[str, np.ndarray] | None = None
    """Named sets of flat patch positions, each an (N, 3) array. None if not configured."""


class SubTerrainCfg(abc.ABC):
    proportion: float = 1.0
    """Robot spawning weight for this terrain type."""
    size: tuple[float, float] = (10.0, 10.0)
    """Width and length of the terrain patch, in meters."""
    flat_patch_sampling: dict[str, FlatPatchSamplingCfg] | None = None
    """Named flat-patch sampling configurations, or None to disable."""

    @abc.abstractmethod
    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        """Generate terrain geometry."""
        raise NotImplementedError


def make_plane(
    body: mujoco.MjsBody,
    size: tuple[float, float],
    height: float,
    center_zero: bool = True,
    plane_thickness: float = 1.0,
):
    """Create finite plane using box geometry (mjlab terrains.utils, verbatim)."""
    if center_zero:
        pos = (0, 0, height - plane_thickness / 2.0)
    else:
        pos = (size[0] / 2.0, size[1] / 2.0, height - plane_thickness / 2.0)

    box = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(size[0] / 2.0, size[1] / 2.0, plane_thickness / 2.0),
        pos=pos,
    )
    return [box]


class TerrainEntity:  # pragma: no cover - wiring replaces with the UniLab scene assembly
    """Placeholder for ``mjlab.terrains.TerrainEntity`` (wiring-level)."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "TerrainEntity is wiring-level; the UniLab scene assembly (step 3c) "
            "consumes the ported terrain generator outputs directly."
        )


@dataclass
class TerrainGeneratorCfg:  # pragma: no cover - placeholder
    seed: int | None = None


@dataclass
class TerrainEntityCfg:  # pragma: no cover - placeholder
    pass


class TerrainGenerator:  # pragma: no cover - wiring-level port pending
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("FiledTerrainGenerator port (step 3b continuation) pending.")


__all__ = [
    "FlatPatchSamplingCfg",
    "SubTerrainCfg",
    "TerrainEntity",
    "TerrainEntityCfg",
    "TerrainGenerator",
    "TerrainGeneratorCfg",
    "TerrainGeometry",
    "TerrainOutput",
    "make_plane",
]
