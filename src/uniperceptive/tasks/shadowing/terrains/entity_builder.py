"""Build a standalone motion-matched terrain entity MJCF for UniLab scenes.

mjlab's terrain importer writes terrain geoms directly into the environment's
``MjSpec``; UniLab composes scenes from entity XML files. This builder runs
the ported motion-matched pipeline (crop → CoACD with disk cache → hulls) per
dataset terrain and emits:

- ``<out_dir>/terrain_<name>/visual_<i>.stl`` — cropped source mesh (render /
  depth rays, no collision),
- ``<out_dir>/terrain_<name>/hulls_<i>_<j>.stl`` — CoACD convex hulls
  (collision, group 2, matching InstinctMJ's
  ``collision_coacd_visualize_collision_hulls`` layout),
- ``<out_dir>/motion_matched_terrain.xml`` — the entity MJCF with one body per
  grid cell,
- ``<out_dir>/motion_matched_terrain_meta.yaml`` — per-cell ``(row, col,
  terrain_id, origin)`` records for the motion-reference alignment event.

CoACD decomposition is deterministic **per cache**: the builder resolves the
hulls through ``relocatable_cache`` (InstinctMJ cache relocated by content
hash) before ever decomposing, so a copied dataset reuses the original hulls.
The emitted MJCF is written once and reused verbatim afterwards.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import trimesh
import yaml

from .coacd_cache_relocation import relocatable_cache, relocate_coacd_cache
from .trimesh import mesh_terrains as mt
from .trimesh import mesh_terrains_cfg as mtc

TERRAIN_XML_NAME = "motion_matched_terrain.xml"
TERRAIN_META_NAME = "motion_matched_terrain_meta.yaml"

# InstinctMJ perceptive cfg geom contract: source mesh group 2 no-collision;
# CoACD hulls group 2 with collision (visualize_collision_hulls=True).
_VISUAL_GEOM_GROUP = 2
_COLLISION_GEOM_GROUP = 2


@dataclass
class TerrainBuildResult:
    xml_path: str
    meta_path: str
    cells: list[dict]  # row, col, terrain_id, origin(x, y, z)


def _resolve_hulls(
    cfg: mtc.MotionMatchedTerrainCfg,
    terrain_idx: int,
    terrain_abspath: str,
    cropped_mesh: trimesh.Trimesh,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """CoACD hulls for one terrain, cache-first (relocated → native → decompose)."""
    cache_dir = os.path.join(os.path.dirname(terrain_abspath), str(cfg.collision_coacd_cache_dirname))
    if cfg.collision_coacd_use_disk_cache:
        relocate_coacd_cache(terrain_abspath, str(cfg.collision_coacd_cache_dirname))
        hit = relocatable_cache(terrain_abspath, None, str(cfg.collision_coacd_cache_dirname))
        if hit:
            return mt._load_coacd_parts_from_disk(hit)
    parts = mt._run_coacd_decomposition(
        cropped_mesh, mt._coacd_run_kwargs(cfg), f"terrain{terrain_idx}", cfg.collision_coacd_log_level
    )
    if cfg.collision_coacd_use_disk_cache:
        os.makedirs(cache_dir, exist_ok=True)
        # Cache under a content-stable name; the relocation module resolves it
        # on every later run regardless of path/mtime.
        out = os.path.join(cache_dir, f"{os.path.splitext(os.path.basename(terrain_abspath))[0]}.builder.npz")
        mt._save_coacd_parts_to_disk(out, parts)
    return parts


def build_terrain_entity(
    cfg: mtc.MotionMatchedTerrainCfg,
    *,
    cell_terrain_indices: list[list[int]],
    out_dir: str,
    entity_name: str = "motion_matched_terrain",
    subterrain_size: tuple[float, float] | None = None,
) -> TerrainBuildResult:
    """Emit the terrain entity MJCF + metadata for one grid of cells.

    ``cell_terrain_indices[row][col]`` maps each grid cell to a dataset
    terrain index (order = ``metadata.yaml`` ``terrains`` order). The wiring
    layer derives it from the generator's difficulty layout; play builds one
    row per dataset terrain (matching the InstinctMJ play patch).
    """
    os.makedirs(out_dir, exist_ok=True)
    size = tuple(float(v) for v in (subterrain_size or cfg.size))
    with open(cfg.metadata_yaml) as f:
        metadata = yaml.safe_load(f)
    terrains = metadata["terrains"]

    asset_lines: list[str] = []
    emitted_meshes: set[str] = set()
    body_lines: list[str] = []
    cell_records: list[dict] = []
    hull_dir = os.path.join(out_dir, "hulls")
    os.makedirs(hull_dir, exist_ok=True)

    num_rows = len(cell_terrain_indices)
    num_cols = len(cell_terrain_indices[0]) if num_rows else 0
    # mjlab 网格居中公式：格子角 = -num*size/2 + index*size
    grid_offset_x = -num_rows * size[0] * 0.5
    grid_offset_y = -num_cols * size[1] * 0.5
    for row, row_indices in enumerate(cell_terrain_indices):
        for col, terrain_idx in enumerate(row_indices):
            entry = terrains[terrain_idx]
            terrain_rel = entry["terrain_file"]
            terrain_abspath = os.path.join(cfg.path, terrain_rel)
            mesh, border_height = mt._load_motion_matched_terrain_mesh(
                terrain_abspath=terrain_abspath,
                terrain_file=terrain_rel,
                size=size,
                crop_to_size=bool(cfg.crop_to_size),
                use_input_origin_frame=bool(cfg.use_input_origin_frame),
            )
            origin = [size[0] / 2.0, size[1] / 2.0, float(-border_height)]

            visual_stem = f"visual_{terrain_idx}"
            visual_path = os.path.join(out_dir, f"{visual_stem}.stl")
            if not os.path.exists(visual_path):
                export_mesh = mesh.copy()
                # MuJoCo 3.11 编译时焊接顶点但 faces 仍引用原始索引；unisim
                # ray_scene 按旧布局（faces<vertnum）读取会越界。导出前预焊
                # 接，使 STL 层面索引自洽。
                export_mesh.merge_vertices(digits_vertex=4)
                export_mesh.export(visual_path)

            visual_stem_full = f"{entity_name}_v{terrain_idx}"
            if visual_stem_full not in emitted_meshes:
                emitted_meshes.add(visual_stem_full)
                asset_lines.append(
                    f'  <mesh name="{visual_stem_full}" file="{visual_stem}.stl"/>'
                )
            body_name = f"{entity_name}_r{row}_c{col}"
            cell_x = grid_offset_x + row * size[0]
            cell_y = grid_offset_y + col * size[1]
            body_lines.append(f'    <body name="{body_name}" pos="{cell_x:.6f} {cell_y:.6f} 0">')
            body_lines.append(
                f'      <geom name="{body_name}_visual" type="mesh" mesh="{entity_name}_v{terrain_idx}" '
                f'group="{_VISUAL_GEOM_GROUP}" contype="0" conaffinity="0"/>'
            )
            if cfg.collision_coacd:
                parts = _resolve_hulls(cfg, terrain_idx, terrain_abspath, mesh)
                for part_idx, (verts, faces) in enumerate(parts):
                    hull_stem = f"hulls_{terrain_idx}_{part_idx}"
                    hull_path = os.path.join(hull_dir, f"{hull_stem}.stl")
                    if not os.path.exists(hull_path):
                        hull = trimesh.Trimesh(verts, faces)
                        hull.merge_vertices(digits_vertex=4)
                        hull.export(hull_path)
                    hull_name = f"{entity_name}_h{terrain_idx}_{part_idx}"
                    if hull_name not in emitted_meshes:
                        emitted_meshes.add(hull_name)
                        asset_lines.append(
                            f'  <mesh name="{hull_name}" file="hulls/{hull_stem}.stl"/>'
                        )
                    body_lines.append(
                        f'      <geom name="{body_name}_h{part_idx}" type="mesh" '
                        f'mesh="{entity_name}_h{terrain_idx}_{part_idx}" group="{_COLLISION_GEOM_GROUP}"/>'
                    )
            body_lines.append("    </body>")
            cell_records.append(
                {"row": row, "col": col, "terrain_id": int(entry["terrain_id"]),
                 "origin": [origin[0] + cell_x, origin[1] + cell_y, origin[2]],
                 "difficulty": row / max(num_rows - 1, 1)}
            )

    xml = "\n".join(
        [
            '<mujoco model="motion_matched_terrain">',
            "  <asset>",
            *asset_lines,
            "  </asset>",
            "  <worldbody>",
            f'    <body name="{entity_name}_root">',
            *body_lines,
            "    </body>",
            "  </worldbody>",
            "</mujoco>",
            "",
        ]
    )
    xml_path = os.path.join(out_dir, TERRAIN_XML_NAME)
    with open(xml_path, "w") as f:
        f.write(xml)
    meta_path = os.path.join(out_dir, TERRAIN_META_NAME)
    with open(meta_path, "w") as f:
        yaml.safe_dump({"entity_name": entity_name, "size": list(size), "cells": cell_records}, f, sort_keys=False)
    return TerrainBuildResult(xml_path=xml_path, meta_path=meta_path, cells=cell_records)


__all__ = ["TerrainBuildResult", "build_terrain_entity", "TERRAIN_XML_NAME", "TERRAIN_META_NAME"]
