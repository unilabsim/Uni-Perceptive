"""Shims for InstinctMJ terrain importer/generator cfg names."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(kw_only=True)
class FiledTerrainGeneratorCfg:
    seed: int = 0
    size: tuple[float, float] = (10.0, 10.0)
    border_width: float = 0.0
    num_rows: int = 1
    num_cols: int = 1
    sub_terrains: dict = field(default_factory=dict)
    curriculum: bool = False
    add_lights: bool = False


@dataclass(kw_only=True)
class TerrainImporterCfg:
    terrain_type: str = "hacked_generator"
    terrain_generator: object = None


__all__ = ["FiledTerrainGeneratorCfg", "TerrainImporterCfg"]
