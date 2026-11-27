"""Shims for the mjlab sensor/scene types still referenced by the ported
perceptive cfg files. The scene declaration itself moves to the unilab conf
YAML (robot entity + terrain entity + contact fragment); these shims keep the
manager-dict assembly importable until the env factory translates it.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(kw_only=True)
class ObjRef:
    type: str = "body"
    name: str = ""
    entity: str = "robot"


@dataclass(kw_only=True)
class ContactMatch:
    mode: str = "body"
    pattern: str = ".*"
    entity: str = "robot"


@dataclass(kw_only=True)
class SensorCfg:
    name: str = ""
    debug_vis: bool = False


@dataclass(kw_only=True)
class ContactSensorCfg(SensorCfg):
    primary: ContactMatch = field(default_factory=ContactMatch)
    secondary: object = None
    fields: tuple = ("found", "force")
    reduce: str = "netforce"
    history_length: int = 3
    track_air_time: bool = True


@dataclass(kw_only=True)
class GridPatternCfg:
    resolution: float = 0.1
    size: tuple[float, float] = (1.0, 1.0)


@dataclass(kw_only=True)
class PinholeCameraPatternCfg:
    height: int = 12
    width: int = 16
    fovy: float = 45.0


@dataclass(kw_only=True)
class RayCastSensorCfg(SensorCfg):
    frame: ObjRef = field(default_factory=ObjRef)
    pattern: GridPatternCfg = field(default_factory=GridPatternCfg)
    ray_alignment: str = "yaw"
    max_distance: float = 5.0
    exclude_parent_body: bool = True
    include_geom_groups: tuple = ()


@dataclass(kw_only=True)
class NoisyGroupedRayCasterCameraCfg(SensorCfg):
    class OffsetCfg:
        pos: tuple = ()
        rot: tuple = ()
        convention: str = "world"

    frame: ObjRef = field(default_factory=ObjRef)
    pattern: PinholeCameraPatternCfg = field(default_factory=PinholeCameraPatternCfg)
    focal_length: float = 1.0
    horizontal_aperture: float = 1.0
    vertical_aperture: float = 1.0
    ray_alignment: str = "base"
    include_geom_groups: tuple = ()
    exclude_parent_body: bool = False
    offset: dict = field(default_factory=dict)
    data_types: tuple = ("distance_to_image_plane",)
    mesh_filter_max_hops: int = 24
    noise_pipeline: dict = field(default_factory=dict)
    update_period: float = 0.0
    depth_clipping_behavior: str = "max"
    min_distance: float = 0.05
    max_distance: float = 1e6


@dataclass(kw_only=True)
class GroupedRayCasterCameraCfg(NoisyGroupedRayCasterCameraCfg):
    pass


@dataclass(kw_only=True)
class SceneCfg:
    env_spacing: float = 4.0


@dataclass(kw_only=True)
class FlatPatchSamplingCfg:
    num_patches: int = 20
    patch_radius: float = 0.2
    max_height_diff: float = 0.05


@dataclass(kw_only=True)
class UniformNoiseCfg:
    n_min: float = 0.0
    n_max: float = 0.0


@dataclass(kw_only=True)
class MaterialCfg:
    name: str = ""
    rgba: tuple = (0.7, 0.7, 0.7, 1.0)


@dataclass(kw_only=True)
class TextureCfg:
    name: str = ""
    type: str = "2d"


@dataclass(kw_only=True)
class MultiRewardCfg:
    def __init__(self, rewards: dict | None = None, **kwargs):
        self.rewards = rewards or {}


__all__ = [name for name in globals() if not name.startswith("_")]
