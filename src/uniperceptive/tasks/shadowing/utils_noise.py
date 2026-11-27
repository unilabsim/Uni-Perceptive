"""Noise-cfg names referenced by the ported perceptive cfg files.

Only two pipeline steps are active in the source config (depth normalization
and crop/resize); both are implemented inside ``perception.DepthImage``. The
disabled noise models (all commented out in the source cfg) keep importable
config shims here.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(kw_only=True)
class _NoiseCfg:
    func: object = None


@dataclass(kw_only=True)
class DepthNormalizationCfg(_NoiseCfg):
    depth_range: tuple[float, float] = (0.0, 2.0)
    normalize: bool = True
    output_range: tuple[float, float] = (0.0, 1.0)


@dataclass(kw_only=True)
class CropAndResizeCfg(_NoiseCfg):
    crop_region: tuple[int, int, int, int] = (0, 0, 0, 0)
    resize_shape: tuple[int, int] | None = None


@dataclass(kw_only=True)
class _UnusedCfg(_NoiseCfg):
    noise_value: float = 30.0
    max_value: float = 1.2
    min_value: float = 0.12
    noise_std: float = 0.02
    kernel_size: int = 3
    sigma: float = 0.5
    contour_threshold: float = 1.8
    maxpool_kernel_size: int = 1


DepthArtifactNoiseCfg = _UnusedCfg
DepthContourNoiseCfg = _UnusedCfg
DepthSkyArtifactNoiseCfg = _UnusedCfg
GaussianBlurNoiseCfg = _UnusedCfg
RangeBasedGaussianNoiseCfg = _UnusedCfg
StereoTooCloseNoiseCfg = _UnusedCfg

__all__ = [name for name in globals() if not name.startswith("_")]
