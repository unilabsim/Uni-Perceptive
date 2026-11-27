"""Perceptive-shadowing raycast observations on UniLab (InstinctMJ port).

Ports the two raycast sensors of InstinctMJ's perceptive shadowing scene to
UniLab's tensor raycaster:

- **DepthImage** — InstinctMJ's ``NoisyGroupedRayCasterCamera`` with a 27x48
  pinhole ray grid on the torso head mount. The original generates rays from
  the intrinsic matrix (``focal_length=1.0``, aperture-defined fovx 87deg /
  fovy 58deg) rather than mjlab's plain ``PinholeCameraPatternCfg``, so
  ``InstinctPinholePatternCfg`` reproduces that generation exactly
  (``_compute_pinhole_rays_from_intrinsics``). ``distance_to_image_plane`` is
  the camera-forward component of each hit vector; misses clip to
  ``max_distance``. The active noise pipeline is only ``depth_normalization``
  (0-2 m -> 0-1) and ``crop_and_resize`` (2 px border crop, bilinear resize to
  18x32, ``align_corners=False``); the seven fancy noise models are disabled
  in the source config (all commented out).

- **HeightScan** — the 17x11 (1.6 x 1.0 m, 0.1 m resolution) downward grid.
  ``height_scan`` semantics: sensor-frame height above each hit point
  (``frame_z - hit_z``), misses map to ``max_distance``; the obs term clips
  to ``[-20, 20]``.

Both terms share one caster pass per env step and pattern, mirroring
``tasks/navigation/ray_observation.py``.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import torch
from unilab.envs.mdp.ray_observation import (
    RayCameraPatternCfg,
    RayGridPatternCfg,
    RayPatternCfg,
    RayScan,
)
from unilab.utils.math import quat_apply

if TYPE_CHECKING:
    from unilab.managers.types import ManagerBasedRlEnv

# ---------------------------------------------------------------------------
# Geometry constants (InstinctMJ perceptive_env_cfg.py)
# ---------------------------------------------------------------------------

DEPTH_IMAGE_WIDTH = 48  # int(480 / 10)
DEPTH_IMAGE_HEIGHT = 27  # int(270 / 10)
CAMERA_FOVY_DEG = 58.0
CAMERA_FOCAL_LENGTH = 1.0
# Aperture-defined fovx = 87 deg (horizontal_aperture = 2 * tan(87/2)).
CAMERA_HORIZONTAL_APERTURE = 2.0 * math.tan(math.radians(87) / 2)
# vertical_aperture = 2 * tan(58/2); both apertures in cm-equivalent units
# where focal_length = 1.0.
CAMERA_VERTICAL_APERTURE = 2.0 * math.tan(math.radians(58) / 2)

CAMERA_MOUNT_OFFSET_POS = (
    # InstinctMJ OffsetCfg pos: head-mount lever arm minus the 48 deg pitch
    # projection correction.
    0.04764571478 + 0.0039635 - 0.0042 * math.cos(math.radians(48)),
    0.015,
    0.46268178553 - 0.044 + 0.0042 * math.sin(math.radians(48)) + 0.016,
)
# InstinctMJ OffsetCfg rot (wxyz), convention "world": the offset quaternion is
# right-multiplied onto the attachment body quaternion (i.e. expressed in the
# body-local frame). It composes a 48 deg pitch about +Y with a 0.5 deg
# rotation about +X; both factors are reproduced verbatim from the config
# expression so the folded geometry stays bit-comparable.
CAMERA_MOUNT_QUAT_WXYZ = (
    math.cos(math.radians(0.5) / 2) * math.cos(math.radians(48) / 2),
    math.sin(math.radians(0.5) / 2),
    math.sin(math.radians(48) / 2),
    0.0,
)

DEPTH_RANGE = (0.0, 2.0)  # depth_normalization depth_range, normalize=True
CROP_REGION = (2, 2, 2, 2)  # top, bottom, left, right
RESIZE_SHAPE = (18, 32)  # final depth_image (H, W)

CAMERA_MIN_DISTANCE = 0.05
CAMERA_MAX_DISTANCE = 1e6  # depth_clipping_behavior="max" with max 1e6

HEIGHT_SCAN_SIZE = (1.6, 1.0)
HEIGHT_SCAN_RESOLUTION = 0.1  # -> 17 x 11 = 187 rays
HEIGHT_SCAN_MAX_DISTANCE = 5.0

_SHARED_TRACES: weakref.WeakKeyDictionary[Any, dict[str, tuple[int, torch.Tensor]]] = (
    weakref.WeakKeyDictionary()
)

# ---------------------------------------------------------------------------
# Pinhole ray generation from the intrinsic matrix (InstinctMJ parity)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InstinctPinholePatternCfg(RayCameraPatternCfg):
    """Pinhole rays generated from the aperture-based intrinsic matrix.

    UniLab's ``RayCameraPatternCfg.directions`` uses one square-pixel focal
    length derived from ``fovy``; InstinctMJ's camera uses distinct
    ``f_x = width * focal_length / horizontal_aperture`` and
    ``f_y = height * focal_length / vertical_aperture``, pixel centers at
    ``+0.5``, and the (x-right, y-down, z-forward) -> (x-forward, y-left,
    z-up) axis remap. Subclassing keeps ``RayPatternCfg``'s isinstance check
    happy while overriding the geometry.
    """

    focal_length: float = CAMERA_FOCAL_LENGTH
    horizontal_aperture: float = CAMERA_HORIZONTAL_APERTURE
    vertical_aperture: float = CAMERA_VERTICAL_APERTURE
    horizontal_aperture_offset: float = 0.0
    vertical_aperture_offset: float = 0.0
    mount_quat_wxyz: tuple[float, float, float, float] = CAMERA_MOUNT_QUAT_WXYZ
    """Body-local mount rotation (wxyz) left-multiplied onto camera rays.

    InstinctMJ composes the camera world orientation as ``body_quat * q_offset``
    (the offset is expressed in the attachment body's frame), so the same
    quaternion is applied here on top of the intrinsic-frame ray directions.
    """

    @property
    def intrinsic_matrix(self) -> torch.Tensor:
        """3x3 intrinsics [f_x, 0, c_x; 0, f_y, c_y; 0, 0, 1] (torch, CPU)."""
        f_x = self.width * self.focal_length / self.horizontal_aperture
        f_y = self.height * self.focal_length / self.vertical_aperture
        c_x = self.horizontal_aperture_offset * f_x + self.width / 2
        c_y = self.vertical_aperture_offset * f_y + self.height / 2
        return torch.tensor(
            [[f_x, 0.0, c_x], [0.0, f_y, c_y], [0.0, 0.0, 1.0]], dtype=torch.float32
        )

    def origins(self, device: torch.device) -> torch.Tensor:
        return torch.zeros((self.ray_count, 3), dtype=torch.float32, device=device)

    def directions(self, device: torch.device) -> torch.Tensor:
        """Rays in the sensor local frame (x forward, y left, z up).

        Row-major ``(height, width)`` flatten: row 0 is the top image row
        (highest ray), column 0 the leftmost — matching UniLab's
        ``RayScan`` image reshape and InstinctMJ's pixel enumeration.
        Shape-level clone of ``_compute_pinhole_rays_from_intrinsics`` with
        the env batch replaced by a singleton.
        """
        intrinsic = self.intrinsic_matrix.to(device).unsqueeze(0)  # (1, 3, 3)
        grid_x, grid_y = torch.meshgrid(
            torch.arange(self.width, device=device, dtype=torch.int32),
            torch.arange(self.height, device=device, dtype=torch.int32),
            indexing="xy",
        )
        pixels = torch.vstack(list(map(torch.ravel, (grid_x, grid_y)))).T  # (N, 2)
        pixels = torch.hstack([pixels, torch.ones((len(pixels), 1), device=device)])
        # move each pixel coordinate to the center of the pixel
        pixels += torch.tensor([[0.5, 0.5, 0]], device=device)
        pixels = pixels.to(dtype=intrinsic.dtype)
        # get pixel coordinates in camera frame
        pix_in_cam_frame = torch.matmul(torch.inverse(intrinsic), pixels.T)  # (1, 3, N)
        # Convert from image camera frame (x-right, y-down, z-forward) to
        # world camera frame (x-forward, y-left, z-up).
        transform_vec = (
            torch.tensor([1, -1, -1], device=device, dtype=intrinsic.dtype).unsqueeze(0).unsqueeze(2)
        )  # (1, 3, 1)
        pix_in_cam_frame = pix_in_cam_frame[:, [2, 0, 1], :] * transform_vec
        # normalize ray directions
        directions = (pix_in_cam_frame / torch.norm(pix_in_cam_frame, dim=1, keepdim=True)).permute(
            0, 2, 1
        )  # (1, N, 3)
        directions = directions[0]
        # Apply the body-local mount quaternion (right-multiplied offset in
        # InstinctMJ == left-multiplication of the local ray directions).
        w, x, y, z = self.mount_quat_wxyz
        qw = torch.tensor([w, x, y, z], dtype=torch.float32, device=device)
        qw = qw / torch.linalg.vector_norm(qw)
        directions = quat_apply(qw.expand(directions.shape[0], 4).contiguous(), directions)
        return directions.reshape(-1, 3).contiguous()


# ---------------------------------------------------------------------------
# Pattern builders
# ---------------------------------------------------------------------------


def make_depth_camera_pattern(
    *,
    terrain_geom_names: Sequence[str],
    entity_name: str = "robot",
    attachment_body_name: str = "robot/torso_link",
) -> RayPatternCfg:
    """27x48 pinhole depth pattern (torso head mount, InstinctMJ parity).

    ``terrain_geom_names`` carries the scene's raycast-visible geoms (the
    InstinctMJ ``include_geom_groups=(0, 2)`` set: terrain/obstacle geoms,
    never the robot itself); the task wiring fills it from the scene config.
    The 48 deg mount pitch (plus the 0.5 deg residual) lives in
    ``InstinctPinholePatternCfg.mount_quat_wxyz``; ``forward``/``up`` below
    only satisfy the pattern's orthogonal-basis validation.
    """
    pattern = InstinctPinholePatternCfg(
        width=DEPTH_IMAGE_WIDTH,
        height=DEPTH_IMAGE_HEIGHT,
        fovy=CAMERA_FOVY_DEG,
        forward=(1.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0),
    )
    return RayPatternCfg(
        entity_name=entity_name,
        pattern=pattern,
        max_distance=CAMERA_MAX_DISTANCE,
        attachment_body_name=attachment_body_name,
        alignment="body",
        sensor_offset=CAMERA_MOUNT_OFFSET_POS,
        min_distance=CAMERA_MIN_DISTANCE,
        allowed_geom_names=tuple(terrain_geom_names),
    )


def make_height_scanner_pattern(
    *,
    terrain_geom_names: Sequence[str],
    entity_name: str = "robot",
    attachment_body_name: str = "robot/torso_link",
) -> RayPatternCfg:
    """17x11 downward height-scan grid (yaw-aligned, InstinctMJ parity)."""
    pattern = RayGridPatternCfg(
        size=HEIGHT_SCAN_SIZE,
        resolution=HEIGHT_SCAN_RESOLUTION,
        direction=(0.0, 0.0, -1.0),
    )
    return RayPatternCfg(
        entity_name=entity_name,
        pattern=pattern,
        max_distance=HEIGHT_SCAN_MAX_DISTANCE,
        attachment_body_name=attachment_body_name,
        alignment="yaw",
        allowed_geom_names=tuple(terrain_geom_names),
    )


# ---------------------------------------------------------------------------
# Observation terms
# ---------------------------------------------------------------------------


def depth_postprocess(
    distances: torch.Tensor,
    forward_component: torch.Tensor,
    *,
    depth_range: tuple[float, float] = DEPTH_RANGE,
    crop_region: tuple[int, int, int, int] = CROP_REGION,
    resize_shape: tuple[int, int] = RESIZE_SHAPE,
    image_height: int = DEPTH_IMAGE_HEIGHT,
    image_width: int = DEPTH_IMAGE_WIDTH,
) -> torch.Tensor:
    """Raw ray distances -> InstinctMJ depth-image postprocess, ``(N, 1, H, W)``.

    ``distance_to_image_plane`` (hit vector projected on the camera-forward
    axis, misses -> ``max_distance``) followed by the active noise pipeline:
    ``depth_normalization`` (clip to depth_range, map to [0, 1]) and
    ``crop_and_resize`` (border crop, bilinear resize, align_corners=False).
    """
    # distance_to_image_plane: hit vector projected on the camera-forward
    # axis (InstinctMJ transforms d * dir_w into the camera frame and takes
    # the +X component).
    plane = distances * forward_component
    # InstinctMJ: negative/NaN ray depth -> NaN -> clip("max") -> max.
    valid = torch.isfinite(distances) & (distances > 0.0)
    plane = torch.where(valid, plane, torch.full_like(plane, CAMERA_MAX_DISTANCE))
    # depth_normalization: clip to depth_range, map to [0, 1].
    low, high = depth_range
    plane = plane.clip(low, high)
    plane = (plane - low) / (high - low)
    # crop_and_resize: bilinear (align_corners=False) to (H, W).
    image = plane.reshape(distances.shape[0], image_height, image_width)
    top, bottom, left, right = crop_region
    cropped = image[:, top : image_height - bottom, left : image_width - right]
    resized = torch.nn.functional.interpolate(
        cropped.unsqueeze(1),
        size=resize_shape,
        mode="bilinear",
        align_corners=False,
    )
    # unilab 观测组要求拼接一维：展平 (N, 576)；训练器侧按 obs_format 切片
    return resized.reshape(resized.shape[0], -1)


class DepthImage(RayScan):
    """``distance_to_image_plane`` -> normalize -> crop/resize, as (N, 1, 18, 32).

    Params: ``ray_pattern`` (from :func:`make_depth_camera_pattern`),
    optional ``depth_range`` / ``crop_region`` / ``resize_shape`` to override
    the InstinctMJ defaults.
    """

    def __init__(self, cfg: Any, env: Any):
        super().__init__(cfg, env)
        params = getattr(cfg, "params", {}) or {}
        self.depth_range = tuple(params.get("depth_range", DEPTH_RANGE))
        self.crop_region = tuple(params.get("crop_region", CROP_REGION))
        self.resize_shape = tuple(params.get("resize_shape", RESIZE_SHAPE))
        self._forward_component: torch.Tensor | None = None
        # 观测宽度 = 后处理后的 18x32（基类默认是原始 ray_count 1296，会让
        # 管理器拼接时把深度图按原始射线数展开）。
        self.observation_width = RESIZE_SHAPE[0] * RESIZE_SHAPE[1]

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        ray_pattern: RayPatternCfg | None = None,
    ) -> torch.Tensor:
        # 管理器准备期的形状探测：caster 未绑定，返回 (N, 576) 零探测
        # （探测期 env.num_envs 可能是声明值而非运行值——形状正确即可）。
        if not getattr(self, "_bound", False):
            n = getattr(env, "num_envs", 1) or 1
            return torch.zeros(n, RESIZE_SHAPE[0] * RESIZE_SHAPE[1], device=torch.device(env.device))
        distances = self._trace_once(env, ray_pattern)
        if self._forward_component is None or self._forward_component.device != distances.device:
            local_dirs = self._local_directions
            self._forward_component = local_dirs[:, 0].detach().clone()
        return depth_postprocess(
            distances,
            self._forward_component,
            depth_range=self.depth_range,
            crop_region=self.crop_region,
            resize_shape=self.resize_shape,
        )

    def _trace_once(
        self,
        env: ManagerBasedRlEnv,
        ray_pattern: RayPatternCfg | None = None,
    ) -> torch.Tensor:
        """Trace at most once per env step and pattern; share the raw result."""
        counter = getattr(env, "common_step_counter", None)
        shared = _SHARED_TRACES.setdefault(env, {})
        key = repr(self.ray_pattern)
        cached = shared.get(key)
        if isinstance(counter, int) and cached is not None and cached[0] == counter:
            return cached[1]
        raw = super().__call__(env, ray_pattern)
        distances = raw[..., 0] if raw.ndim == 3 else raw
        if isinstance(counter, int):
            shared[key] = (counter, distances)
        return distances

    def raw_plane_depths(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        """Un-normalized image-plane depths in meters, shape ``(N, rays)``."""
        distances = self._trace_once(env)
        local_dirs = self._local_directions
        plane = distances * local_dirs[:, 0]
        valid = torch.isfinite(distances) & (distances > 0.0)
        return torch.where(valid, plane, torch.full_like(plane, self.ray_pattern.max_distance))

    def ensure_bound(self, env: ManagerBasedRlEnv) -> None:
        if not self._bound and not self._closed:
            self.bind_read_phase()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        _SHARED_TRACES.pop(self._env, None)
        super().reset(env_ids)


class HeightScan(RayScan):
    """Sensor-frame height above each hit point, flattened to ``(N, 187)``.

    mjlab ``height_scan`` semantics: ``frame_z - hit_z`` per ray, misses map
    to ``max_distance`` (5 m). The ``[-20, 20]`` clip stays on the conf side.
    """

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        ray_pattern: RayPatternCfg | None = None,
    ) -> torch.Tensor:
        distances = self._trace_once(env, ray_pattern)
        origins = self._ray_origins  # (N, rays, 3), world frame
        directions = self._ray_directions
        hit_z = origins[..., 2] + directions[..., 2] * distances
        heights = origins[..., 2] - hit_z
        valid = torch.isfinite(distances) & (distances > 0.0)
        heights = torch.where(valid, heights, torch.full_like(heights, self.ray_pattern.max_distance))
        return heights.reshape(env.num_envs, -1)

    def _trace_once(
        self,
        env: ManagerBasedRlEnv,
        ray_pattern: RayPatternCfg | None = None,
    ) -> torch.Tensor:
        counter = getattr(env, "common_step_counter", None)
        shared = _SHARED_TRACES.setdefault(env, {})
        key = repr(self.ray_pattern)
        cached = shared.get(key)
        if isinstance(counter, int) and cached is not None and cached[0] == counter:
            return cached[1]
        raw = super().__call__(env, ray_pattern)
        distances = raw[..., 0] if raw.ndim == 3 else raw
        if isinstance(counter, int):
            shared[key] = (counter, distances)
        return distances

    def ensure_bound(self, env: ManagerBasedRlEnv) -> None:
        if not self._bound and not self._closed:
            self.bind_read_phase()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        _SHARED_TRACES.pop(self._env, None)
        super().reset(env_ids)


__all__ = [
    "CAMERA_FOVY_DEG",
    "DEPTH_IMAGE_HEIGHT",
    "DEPTH_IMAGE_WIDTH",
    "HEIGHT_SCAN_SIZE",
    "RESIZE_SHAPE",
    "DepthImage",
    "HeightScan",
    "InstinctPinholePatternCfg",
    "depth_postprocess",
    "make_depth_camera_pattern",
    "make_height_scanner_pattern",
]
