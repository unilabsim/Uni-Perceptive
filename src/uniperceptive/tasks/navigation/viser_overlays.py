"""Lay out navigation scenes and draw debug overlays in UniLab's Viser playback."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Lock

import mujoco
import numpy as np
from unilab.visualization import viser_playback
from unisim.visualization.render_many import get_grid_offsets
from viser.transforms import SO3


class _NavigationOverlay:
    def __init__(self, scene, runtime_index: int, offset: np.ndarray):
        self.runtime_index = runtime_index
        prefix = f"/navigation_debug/env_{runtime_index}"
        self.goal = scene.add_icosphere(
            f"{prefix}/goal",
            radius=0.08,
            color=(255, 38, 26),
            position=offset,
            visible=False,
        )
        self.rays = scene.add_line_segments(
            f"{prefix}/rays",
            np.empty((0, 2, 3), dtype=np.float32),
            (0, 255, 0),
            thickness=0.01,
            position=offset,
            visible=False,
        )
        self.hits = scene.add_point_cloud(
            f"{prefix}/hits",
            np.empty((0, 3), dtype=np.float32),
            (0, 230, 255),
            point_size=0.06,
            point_shape="circle",
            precision="float32",
            position=offset,
            visible=False,
        )
        self.offset = offset

    def update(self, primitives):
        # Navigation emits the goal sphere first, then ray-hit spheres and
        # thin boxes whose local +Z axes describe the ray segments.
        if not primitives:
            self.goal.visible = self.rays.visible = self.hits.visible = False
            return
        goal, *ray_primitives = primitives
        self.goal.position = np.asarray(goal.pos) + self.offset
        self.goal.visible = True
        hits = [p.pos for p in ray_primitives if p.kind == "sphere"]
        segments = [p for p in ray_primitives if p.kind == "box"]
        if hits:
            self.hits.points = np.asarray(hits, dtype=np.float32)
        if segments:
            centers = np.asarray([p.pos for p in segments], dtype=np.float32)
            rotations = SO3(wxyz=np.asarray([p.quat for p in segments], dtype=np.float32))
            half_axes = np.zeros_like(centers)
            half_axes[:, 2] = [p.size[2] for p in segments]
            half_axes = rotations.apply(half_axes)
            self.rays.points = np.stack((centers - half_axes, centers + half_axes), axis=1)
        self.hits.visible = bool(hits)
        self.rays.visible = bool(segments)

    def close(self):
        for handle in (self.goal, self.rays, self.hits):
            handle.remove()


class _NavigationScene:
    def __init__(self, entry, offsets, ground=None, overlays=(), getter=None):
        scene = entry["scene"]
        model = entry["model"]
        self._scene = scene
        self._batch = entry.get("batch", False)
        self._ground = ground
        self._overlays = overlays
        self._getter = getter
        self._lock = Lock()
        self._closed = False

        # Replace UniLab's per-scene floor with a grid shared by the viewport.
        if self._batch:
            scene._position_offsets[:] = offsets
            for grid in scene._grid_handles:
                grid.remove()
            scene._grid_handles.clear()
        else:
            scene._position_offset[:] = offsets[0]
            for index in tuple(scene._handles):
                if model.geom_type[index] == mujoco.mjtGeom.mjGEOM_PLANE:
                    scene._handles.pop(index).remove()

        self._obstacles = {
            index: handle
            for index, handle in scene._handles.items()
            if model.body_mocapid[model.geom_bodyid[index]] >= 0
        }

    def update(self, data):
        with self._lock:
            if self._closed:
                return
            self._scene.update(data)
            # Inactive mocap boxes are parked below ground by the task.
            for index, handle in self._obstacles.items():
                if self._batch:
                    handle.batched_scales = np.array(
                        [row.geom_xpos[index, 2] >= 0.0 for row in data], dtype=np.float32
                    )
                else:
                    handle.visible = bool(data.geom_xpos[index, 2] >= 0.0)
            if self._getter is not None:
                frame = self._getter()
                for overlay in self._overlays:
                    overlay.update(frame[overlay.runtime_index] if frame is not None else None)

    def close(self):
        with self._lock:
            self._closed = True
            for overlay in self._overlays:
                overlay.close()
            if self._ground is not None:
                self._ground.remove()
            self._scene.close()


@contextmanager
def navigation_viser_overlays():
    """Reuse UniLab's playback loop with the navigation layout and overlays."""
    # Wrap UniLab 1.6.4's scene factory so display-mode changes also rebuild
    # the ground and overlays. The same offsets place geometry and overlays.
    original = viser_playback._build_scene_entries

    def build(server, env, *, mode, selected_visible_idx, visible_env_indices, spacing):
        entries = original(
            server,
            env,
            mode=mode,
            selected_visible_idx=selected_visible_idx,
            visible_env_indices=visible_env_indices,
            spacing=spacing,
        )
        if mode == "single":
            indices = visible_env_indices[selected_visible_idx : selected_visible_idx + 1]
        else:
            indices = visible_env_indices
        grid_xy = get_grid_offsets(len(indices), spacing)
        span = np.ptp(grid_xy, axis=0)
        grid_xy -= grid_xy.min(axis=0) + span / 2
        offsets = np.column_stack((grid_xy, np.zeros(len(indices))))
        # Keep at least 6 m beyond the outer spawn points for goals and motion.
        extent = max(24.0, float(span.max()) + 12.0)
        ground = server.scene.add_grid(
            "/navigation/ground",
            width=extent,
            height=extent,
            plane_opacity=1.0,
            fade_strength=0.0,
            shadow_opacity=0.0,
        )
        get_overlays = getattr(env, "get_playback_debug_overlays", None)
        getter = get_overlays() if get_overlays is not None else None
        overlays = [
            _NavigationOverlay(server.scene, int(index), offset)
            for index, offset in zip(indices, offsets, strict=True)
            if getter is not None
        ]
        for slot, entry in enumerate(entries):
            # The final scene owns the shared ground and updates all overlays once.
            is_last = slot == len(entries) - 1
            entry["scene"] = _NavigationScene(
                entry,
                offsets if entry.get("batch", False) else offsets[slot : slot + 1],
                ground=ground if is_last else None,
                overlays=overlays if is_last else (),
                getter=getter if is_last else None,
            )
        return entries

    viser_playback._build_scene_entries = build
    try:
        yield
    finally:
        viser_playback._build_scene_entries = original
