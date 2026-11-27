import math
from dataclasses import MISSING, dataclass, field

import mujoco
import unilab.envs.mdp as mdp
from unilab.managers import CurriculumTermCfg, EventTermCfg, SceneEntityCfg
from unilab.managers import ObservationGroupCfg as ObsGroupCfg
from unilab.managers import ObservationTermCfg as ObsTermCfg
from unilab.managers import RewardTermCfg as RewTermCfg
from unilab.managers import TerminationTermCfg as DoneTermCfg

from . import mdp as shadowing_mdp
from ._env_cfg_base import EnvCfgBase as InstinctRlEnvCfg
from ._mj_stubs import (
    ContactMatch,
    ContactSensorCfg,
    FlatPatchSamplingCfg,
    GridPatternCfg,
    GroupedRayCasterCameraCfg,
    MaterialCfg,
    MultiRewardCfg,
    NoisyGroupedRayCasterCameraCfg,
    ObjRef,
    PinholeCameraPatternCfg,
    RayCastSensorCfg,
    SceneCfg,
    SensorCfg,
    TextureCfg,
    UniformNoiseCfg,
)
from ._sim_shim import sim_utils
from .mdp import terms as instinct_mdp
from .monitors import (
    MonitorTermCfg,
    MotionReferenceMonitorTerm,
    ShadowingJointPosMonitorTerm,
    ShadowingJointVelMonitorTerm,
    ShadowingLinkPosMonitorTerm,
    ShadowingPositionMonitorTerm,
    ShadowingRotationMonitorTerm,
)
from .motion_reference.motion_reference_cfg import MotionReferenceManagerCfg
from unilab.envs.mdp import base_ang_vel as _mjp_base_ang_vel
from unilab.envs.mdp import joint_pos_rel as _mjp_joint_pos_rel
from unilab.envs.mdp import joint_vel_rel as _mjp_joint_vel_rel
from unilab.envs.mdp import base_lin_vel as _mjp_base_lin_vel
from unilab.envs.mdp import last_action as _mjp_last_action
from unilab.envs.mdp import projected_gravity as _mjp_projected_gravity

from .mdp.observations import body_terms as obs_body
from .mdp.observations.degraded import flattened as _flattened_obs
from .perception import DepthImage as _depth_image_term
from .perception import make_depth_camera_pattern as _make_depth_camera_pattern
from .perception import make_depth_camera_pattern as _make_depth_camera_pattern
from .perception import HeightScan as HeightScanTerm
from .perception import make_height_scanner_pattern as _make_height_scanner_pattern
from .terrains.terrain_cfg import FiledTerrainGeneratorCfg, TerrainImporterCfg
from .terrains.trimesh import MotionMatchedTerrainCfg

_depth_camera_pattern = _make_depth_camera_pattern(
    entity_name="robot",
    attachment_body_name="robot/torso_link",
    terrain_geom_names=tuple(
        f"motion_matched_terrain/motion_matched_terrain_r{r}_c{c}_h{i}"
        for r in range(3)
        for c in range(3)
        for i in range(160)
    ),
)

_height_scanner_pattern = _make_height_scanner_pattern(
    entity_name="robot",
    attachment_body_name="robot/torso_link",
    terrain_geom_names=tuple(
        f"motion_matched_terrain_r{r}_c{c}_h{i}"
        for r in range(3)
        for c in range(3)
        for i in range(160)
    ),
)
from .utils_noise import (
    CropAndResizeCfg,
    DepthArtifactNoiseCfg,
    DepthContourNoiseCfg,
    DepthNormalizationCfg,
    DepthSkyArtifactNoiseCfg,
    GaussianBlurNoiseCfg,
    RangeBasedGaussianNoiseCfg,
    StereoTooCloseNoiseCfg,
)

# PROPRIO_HISTORY_LENGTH = 0
PROPRIO_HISTORY_LENGTH = 8


def _edit_perceptive_scene_spec(spec: mujoco.MjSpec) -> None:
    """Apply skybox and terrain material to the scene spec."""
    ground_texture_name = "perceptive_groundplane"
    ground_material_name = "perceptive_groundplane"

    # Bright sky theme so native viewer doesn't look like a black void.
    sky_rgb_top = (0.98, 0.99, 1.0)
    sky_rgb_horizon = (0.78, 0.86, 0.95)
    # Gray-white striped checker style (matte and slightly dimmer for terrain).
    ground_rgb1 = (0.74, 0.76, 0.78)
    ground_rgb2 = (0.64, 0.66, 0.68)
    ground_mark_rgb = (0.60, 0.62, 0.64)

    # If a skybox already exists in the attached specs, patch it directly.
    # Otherwise, create one.
    existing_skybox = None
    for tex in spec.textures:
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            existing_skybox = tex
            break

    if existing_skybox is not None:
        existing_skybox.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
        existing_skybox.rgb1[:] = sky_rgb_top
        existing_skybox.rgb2[:] = sky_rgb_horizon
        existing_skybox.width = 512
        existing_skybox.height = 3072
    else:
        TextureCfg(
            name="perceptive_skybox",
            type="skybox",
            builtin="gradient",
            rgb1=sky_rgb_top,
            rgb2=sky_rgb_horizon,
            width=512,
            height=3072,
        ).edit_spec(spec)

    TextureCfg(
        name=ground_texture_name,
        type="2d",
        builtin="checker",
        mark="edge",
        rgb1=ground_rgb1,
        rgb2=ground_rgb2,
        markrgb=ground_mark_rgb,
        width=300,
        height=300,
    ).edit_spec(spec)
    MaterialCfg(
        name=ground_material_name,
        texuniform=True,
        texrepeat=(5, 5),
        reflectance=0.0,
        texture=ground_texture_name,
    ).edit_spec(spec)

    spec.visual.rgba.haze[:] = (0.90, 0.94, 0.98, 1.0)
    spec.visual.headlight.ambient[:] = (0.28, 0.28, 0.28)
    spec.visual.headlight.diffuse[:] = (0.36, 0.36, 0.36)
    spec.visual.headlight.specular[:] = (0.0, 0.0, 0.0)
    # Increase shadow map resolution to eliminate jagged shadow edges (default is 4096).
    spec.visual.quality.shadowsize = 8192

    terrain_body = spec.body("terrain")
    for light in terrain_body.lights:
        # Soft terrain fill light: brighter than pure headlight mode while
        # avoiding hard specular highlights.
        light.castshadow = False
        light.ambient[:] = (0.12, 0.12, 0.12)
        light.diffuse[:] = (0.24, 0.24, 0.24)
        light.specular[:] = (0.0, 0.0, 0.0)
    for geom in terrain_body.geoms:
        geom.material = ground_material_name
        geom.rgba[:] = (ground_rgb1[0], ground_rgb1[1], ground_rgb1[2], 1.0)

    # Ensure reference robot never participates in contacts.
    # Some G1 XML geoms are unnamed, so name-pattern CollisionCfg cannot reliably
    # disable all reference collisions in this task.
    for geom in spec.geoms:
        parent = geom.parent
        body_name = parent.name or ""
        # Handle both direct entity names ("robot_reference/...") and nested
        # names that include additional namespace prefixes (".../robot_reference/...").
        is_reference_body = (
            body_name == "robot_reference"
            or body_name.startswith("robot_reference/")
            or "/robot_reference/" in body_name
        )
        if is_reference_body:
            original_contype = int(geom.contype)
            original_conaffinity = int(geom.conaffinity)
            collision_enabled = (original_contype != 0) or (original_conaffinity != 0)
            geom_name = (geom.name or "").lower()
            collision_name_hint = ("collision" in geom_name) or ("_col" in geom_name)
            hide_collision_geom = collision_enabled and (geom.type != mujoco.mjtGeom.mjGEOM_MESH or collision_name_hint)
            geom.contype = 0
            geom.conaffinity = 0
            if hide_collision_geom:
                # Hide collision bodies in motion-reference visualization.
                geom.group = 4
                geom.rgba[:] = (0.0, 0.0, 0.0, 0.0)
            else:
                # Keep reference visual geoms visible while excluding them from
                # depth camera rays (camera include groups are 0 and 2).
                geom.group = 1


@dataclass(kw_only=True)
class PerceptiveShadowingSceneCfg(SceneCfg):
    """Configuration for the BeyondMimic scene with necessary scene entities as motion reference."""

    env_spacing: float = 4.0

    # terrain
    terrain: object = field(
        default_factory=lambda: TerrainImporterCfg(
            terrain_type="hacked_generator",
            terrain_generator=FiledTerrainGeneratorCfg(
                size=(30, 16),
                border_width=0.0,
                border_height=0.0,
                num_rows=3,
                num_cols=3,
                add_lights=True,
                sub_terrains={
                    # MotionMatchedTerrainCfg keeps motion-terrain pairing from metadata.yaml.
                    # Use CoACD collision to avoid MuJoCo mesh convex-hull filling issues.
                    "motion_matched": MotionMatchedTerrainCfg(
                        proportion=1.0,
                        path="PLACEHOLDER",  # Will be overridden in concrete env cfg __post_init__
                        metadata_yaml="PLACEHOLDER",  # Will be overridden in concrete env cfg __post_init__
                        use_input_origin_frame=True,
                        collision_coacd=True,
                        # Use CoACD hulls directly as rendered terrain mesh (instead of source STL mesh).
                        collision_coacd_visualize_collision_hulls=True,
                        collision_coacd_threshold=0.04,
                        # Keep hull geometry detailed to avoid blocky/disconnected visual artifacts.
                        collision_coacd_decimate=False,
                        collision_coacd_max_ch_vertex=256,
                        collision_coacd_resolution=3000,
                        # Keep stable runtime/caching behavior.
                        collision_coacd_log_level="off",
                        collision_coacd_use_disk_cache=True,
                        collision_coacd_prewarm_all=True,
                        collision_coacd_prewarm_workers=0,
                        collision_coacd_geom_margin=0.0,
                        collision_coacd_z_offset=0.0,
                        collision_coacd_auto_align_top_surface=True,
                    ),
                },
            ),
        )
    )

    # sensors
    sensors: tuple[SensorCfg, ...] = field(
        default_factory=lambda: (
            ContactSensorCfg(
                name="contact_forces",
                primary=ContactMatch(mode="body", pattern=".*", entity="robot"),
                secondary=None,
                fields=("found", "force"),
                reduce="netforce",
                history_length=3,
                track_air_time=True,
            ),
            RayCastSensorCfg(
                name="height_scanner",
                frame=ObjRef(type="body", name="torso_link", entity="robot"),
                pattern=GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
                ray_alignment="yaw",
                max_distance=5.0,
                exclude_parent_body=True,
                include_geom_groups=(0,),
                debug_vis=False,
            ),
            NoisyGroupedRayCasterCameraCfg(
                name="camera",
                frame=ObjRef(type="body", name="torso_link", entity="robot"),
                pattern=PinholeCameraPatternCfg(
                    height=int(270 / 10),
                    width=int(480 / 10),
                    fovy=58.0,
                ),
                focal_length=1.0,
                horizontal_aperture=2 * math.tan(math.radians(87) / 2),
                vertical_aperture=2 * math.tan(math.radians(58) / 2),
                ray_alignment="base",
                include_geom_groups=(0, 2),
                exclude_parent_body=False,
                offset=NoisyGroupedRayCasterCameraCfg.OffsetCfg(
                    pos=(
                        0.04764571478 + 0.0039635 - 0.0042 * math.cos(math.radians(48)),
                        0.015,
                        0.46268178553 - 0.044 + 0.0042 * math.sin(math.radians(48)) + 0.016,
                    ),
                    rot=(
                        math.cos(math.radians(0.5) / 2) * math.cos(math.radians(48) / 2),
                        math.sin(math.radians(0.5) / 2),
                        math.sin(math.radians(48) / 2),
                        0.0,
                    ),
                    convention="world",
                ),
                data_types=["distance_to_image_plane"],
                mesh_filter_max_hops=24,
                noise_pipeline={
                    "normalize": DepthNormalizationCfg(
                        depth_range=(0.0, 2.0),
                        normalize=True,
                    ),
                    "crop_and_resize": CropAndResizeCfg(
                        crop_region=(2, 2, 2, 2),
                        resize_shape=(18, 32),
                    ),
                },
                update_period=1 / 60,
                debug_vis=False,
                depth_clipping_behavior="max",
                min_distance=0.05,
                max_distance=1e6,
            ),
        )
    )

    def __post_init__(self):
        self.spec_fn = _edit_perceptive_scene_spec
        if "robot" not in self.entities:
            raise ValueError("PerceptiveShadowingSceneCfg requires entity 'robot'.")
        if not any(sensor_cfg.name == "motion_reference" for sensor_cfg in self.sensors):
            raise ValueError("PerceptiveShadowingSceneCfg requires sensor 'motion_reference'.")
        motion_reference_cfg = next(sensor_cfg for sensor_cfg in self.sensors if sensor_cfg.name == "motion_reference")
        if (not motion_reference_cfg.debug_vis) and ("robot_reference" in self.entities):
            del self.entities["robot_reference"]


def make_perceptive_scene_sensors(
    *,
    motion_reference: MotionReferenceManagerCfg,
    include_height_scanner: bool = True,
) -> tuple[SensorCfg, ...]:
    """Build perceptive scene sensors without bridge fields."""
    # lights are applied in _edit_perceptive_scene_spec.
    sensor_list: list[SensorCfg] = [
        ContactSensorCfg(
            name="contact_forces",
            primary=ContactMatch(mode="body", pattern=".*", entity="robot"),
            secondary=None,
            fields=("found", "force"),
            reduce="netforce",
            history_length=3,
            track_air_time=True,
        )
    ]
    if include_height_scanner:
        sensor_list.append(
            RayCastSensorCfg(
                name="height_scanner",
                frame=ObjRef(type="body", name="torso_link", entity="robot"),
                pattern=GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
                ray_alignment="yaw",
                max_distance=5.0,
                exclude_parent_body=True,
                include_geom_groups=(0,),
                debug_vis=False,
            )
        )
    sensor_list.append(
        NoisyGroupedRayCasterCameraCfg(
            name="camera",
            frame=ObjRef(type="body", name="torso_link", entity="robot"),
            pattern=PinholeCameraPatternCfg(
                height=int(270 / 10),
                width=int(480 / 10),
                fovy=58.0,
            ),
            focal_length=1.0,
            horizontal_aperture=2 * math.tan(math.radians(87) / 2),  # fovx
            vertical_aperture=2 * math.tan(math.radians(58) / 2),  # fovy
            ray_alignment="base",
            include_geom_groups=(0, 2),
            exclude_parent_body=False,
            offset=NoisyGroupedRayCasterCameraCfg.OffsetCfg(
                pos=(
                    0.04764571478 + 0.0039635 - 0.0042 * math.cos(math.radians(48)),
                    0.015,
                    0.46268178553 - 0.044 + 0.0042 * math.sin(math.radians(48)) + 0.016,
                ),
                rot=(
                    math.cos(math.radians(0.5) / 2) * math.cos(math.radians(48) / 2),
                    math.sin(math.radians(0.5) / 2),
                    math.sin(math.radians(48) / 2),
                    0.0,
                ),
                convention="world",
            ),
            data_types=["distance_to_image_plane"],
            mesh_filter_max_hops=24,
            noise_pipeline={
                # "depth_contour_noise": DepthContourNoiseCfg(
                #     contour_threshold=1.8,  # in [m]
                #     maxpool_kernel_size=1,
                # ),
                # "depth_artifact_noise": DepthArtifactNoiseCfg(),
                # "reflection_artifact_noise": DepthArtifactNoiseCfg(noise_value=30.0),
                # "stereo_noise": RangeBasedGaussianNoiseCfg(
                #     max_value=1.2,
                #     min_value=0.12,
                #     noise_std=0.02,
                # ),
                # "sky_artifact_noise": DepthSkyArtifactNoiseCfg(),
                # "gaussian_blur_noise": GaussianBlurNoiseCfg(
                #     kernel_size=3,
                #     sigma=0.5,
                # ),
                # "stereo_too_close_noise": StereoTooCloseNoiseCfg(),
                # These last two noise model will affect the processing on the onboard device.
                "normalize": DepthNormalizationCfg(
                    depth_range=(0.0, 2.0),
                    normalize=True,
                ),
                "crop_and_resize": CropAndResizeCfg(
                    crop_region=(2, 2, 2, 2),
                    resize_shape=(18, 32),
                ),
            },
            # data_histories={"distance_to_image_plane": 5},
            update_period=1 / 60,
            debug_vis=False,
            depth_clipping_behavior="max",  # clip to the maximum value
            min_distance=0.05,
            max_distance=1e6,
        )
    )
    sensor_list.append(motion_reference)
    return tuple(sensor_list)


def make_perceptive_commands() -> dict[str, instinct_mdp.ShadowingCommandBaseCfg]:
    """Perceptive shadowing command configuration."""
    return {
        "position_ref_command": instinct_mdp.PositionRefCommandCfg(
            realtime_mode=True,
            current_state_command=False,
            anchor_frame="robot",
        ),
        "position_b_ref_command": instinct_mdp.PositionRefCommandCfg(
            realtime_mode=True,
            current_state_command=False,
            anchor_frame="reference",
        ),
        "rotation_ref_command": instinct_mdp.RotationRefCommandCfg(
            realtime_mode=True,
            current_state_command=False,
            in_base_frame=True,
            rotation_mode="tannorm",
        ),
        "joint_pos_ref_command": instinct_mdp.JointPosRefCommandCfg(
            current_state_command=False,
            asset_cfg=SceneEntityCfg(
                "robot",
            ),
        ),
        "joint_vel_ref_command": instinct_mdp.JointVelRefCommandCfg(
            current_state_command=False,
            asset_cfg=SceneEntityCfg(
                "robot",
            ),
        ),
    }


def make_actions() -> dict[str, mdp.JointPositionActionCfg]:
    """Action specifications for the MDP."""
    return {
        "joint_pos": mdp.JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(".*",),
            scale=0.5,
        ),
    }


def make_observations() -> dict[str, ObsGroupCfg]:
    """Observation specifications for the perceptive shadowing MDP."""

    # Policy observations
    policy_terms = {
        # Currently, just a dummy observation
        "joint_pos_ref": ObsTermCfg(func=_flattened_obs(mdp.generated_commands), params={"command_name": "joint_pos_ref_command"}),
        "joint_vel_ref": ObsTermCfg(func=_flattened_obs(mdp.generated_commands), params={"command_name": "joint_vel_ref_command"}),
        "position_ref": ObsTermCfg(
            func=_flattened_obs(mdp.generated_commands),
            params={"command_name": "position_b_ref_command"},
            noise=UniformNoiseCfg(n_min=-0.25, n_max=0.25),
        ),
        "rotation_ref": ObsTermCfg(
            func=_flattened_obs(mdp.generated_commands),
            params={"command_name": "rotation_ref_command"},
            noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
        ),
        # height_scan = ObsTermCfg(
        #     func=mdp.height_scan,
        #     params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        #     clip=[-20.0, 20.0],
        # )
        "depth_image": ObsTermCfg(
            # UniLab port: 深度相机是任务自持射线模式（perception.DepthImage），
            # 管线（image-plane 投影 + 归一化 + 裁边缩放）已逐位验证；无场景相机。
            func=_depth_image_term,
            params={"ray_pattern": _depth_camera_pattern},
        ),
        # proprioception
        "projected_gravity": ObsTermCfg(
            func=obs_body.projected_gravity_body,
            noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
            history_length=PROPRIO_HISTORY_LENGTH,
        ),
        # base_lin_vel = ObsTermCfg(func=mdp.base_lin_vel)
        "base_ang_vel": ObsTermCfg(
            func=obs_body.base_ang_vel_body,
            noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2),
            history_length=PROPRIO_HISTORY_LENGTH,
        ),
        "joint_pos": ObsTermCfg(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
            },
            noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
            history_length=PROPRIO_HISTORY_LENGTH,
        ),
        "joint_vel": ObsTermCfg(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
            },
            noise=UniformNoiseCfg(n_min=-0.5, n_max=0.5),
            history_length=PROPRIO_HISTORY_LENGTH,
        ),
        "last_action": ObsTermCfg(
            func=mdp.last_action,
            history_length=PROPRIO_HISTORY_LENGTH,
        ),
    }

    # Critic observations for BeyondMimic.
    critic_terms = {
        # BeyondMimic specific reference observations
        "joint_pos_ref": ObsTermCfg(func=_flattened_obs(mdp.generated_commands), params={"command_name": "joint_pos_ref_command"}),
        "joint_vel_ref": ObsTermCfg(func=_flattened_obs(mdp.generated_commands), params={"command_name": "joint_vel_ref_command"}),
        "position_ref": ObsTermCfg(func=_flattened_obs(mdp.generated_commands), params={"command_name": "position_ref_command"}),
        # proprioception
        "link_pos": ObsTermCfg(
            func=_flattened_obs(instinct_mdp.link_pos_b),
            params={"asset_cfg": SceneEntityCfg(name="robot", body_names=MISSING, preserve_order=True)},
        ),
        "link_rot": ObsTermCfg(
            func=_flattened_obs(instinct_mdp.link_tannorm_b),
            params={"asset_cfg": SceneEntityCfg(name="robot", body_names=MISSING, preserve_order=True)},
        ),
        "height_scan": ObsTermCfg(
            # UniLab port: the height scanner is the task-owned ray pattern
            # (perception.HeightScan); mjlab's sensor-name lookup has no
            # UniLab counterpart.
            func=HeightScanTerm,
            params={
                "ray_pattern": _height_scanner_pattern,
            },
            clip=[-20.0, 20.0],
        ),
        "base_lin_vel": ObsTermCfg(
            func=obs_body.base_lin_vel_body,
            history_length=PROPRIO_HISTORY_LENGTH,
        ),
        "base_ang_vel": ObsTermCfg(
            func=obs_body.base_ang_vel_body,
            history_length=PROPRIO_HISTORY_LENGTH,
        ),
        "joint_pos": ObsTermCfg(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
            },
            history_length=PROPRIO_HISTORY_LENGTH,
        ),
        "joint_vel": ObsTermCfg(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
            },
            history_length=PROPRIO_HISTORY_LENGTH,
        ),
        "last_action": ObsTermCfg(
            func=mdp.last_action,
            history_length=PROPRIO_HISTORY_LENGTH,
        ),
    }

    # UniLab 的 TorchEnvState 观测输出要求拼接一维。分量顺序按 InstinctMJ
    # SuperMimic 的 obs_format 排列（joint_pos_ref, joint_vel_ref, position_ref,
    # rotation_ref, depth_image, 本体感受历史）；分量边界由训练器侧按尺寸切片
    # （depth_image=1x18x32=576 等），网络编码器输入据此还原。
    policy_terms = {name: policy_terms[name] for name in (
        "joint_pos_ref", "joint_vel_ref", "position_ref", "rotation_ref",
        "depth_image", "projected_gravity", "base_ang_vel", "joint_pos", "joint_vel", "last_action",
    )}
    critic_terms = {name: critic_terms[name] for name in (
        "joint_pos_ref", "joint_vel_ref", "position_ref", "link_pos", "link_rot",
        "height_scan", "base_lin_vel", "base_ang_vel", "joint_pos", "joint_vel", "last_action",
    )}
    return {
        "policy": ObsGroupCfg(
            terms=policy_terms,
            enable_corruption=True,
            concatenate_terms=True,
        ),
        "critic": ObsGroupCfg(
            terms=critic_terms,
            enable_corruption=False,
            concatenate_terms=True,
        ),
    }


def make_rewards() -> dict[str, RewTermCfg]:
    """Reward specifications for the perceptive shadowing MDP."""
    return {
        "base_position_imitation_gauss": RewTermCfg(
            func=instinct_mdp.base_position_imitation_gauss,
            weight=0.5,
            params={
                "std": 0.3,
            },
        ),
        "base_rot_imitation_gauss": RewTermCfg(
            func=instinct_mdp.base_rot_imitation_gauss,
            weight=0.5,
            params={
                "std": 0.4,
                "difference_type": "axis_angle",
            },
        ),
        "link_pos_imitation_gauss": RewTermCfg(
            func=instinct_mdp.link_pos_imitation_gauss,
            weight=1.0,
            params={
                "combine_method": "mean_prod",
                "in_base_frame": False,
                "in_relative_world_frame": True,
                "std": 0.3,
            },
        ),
        "link_rot_imitation_gauss": RewTermCfg(
            func=instinct_mdp.link_rot_imitation_gauss,
            weight=1.0,
            params={
                "combine_method": "mean_prod",
                "in_base_frame": False,
                "in_relative_world_frame": True,
                "std": 0.4,
            },
        ),
        "link_lin_vel_imitation_gauss": RewTermCfg(
            func=instinct_mdp.link_lin_vel_imitation_gauss,
            weight=1.0,
            params={
                "combine_method": "mean_prod",
                "std": 1.0,
            },
        ),
        "link_ang_vel_imitation_gauss": RewTermCfg(
            func=instinct_mdp.link_ang_vel_imitation_gauss,
            weight=1.0,
            params={
                "combine_method": "mean_prod",
                "std": 3.14,
            },
        ),
        "action_rate_l2": RewTermCfg(func=mdp.action_rate_l2, weight=-0.1),
        "joint_limit": RewTermCfg(
            func=mdp.joint_pos_limits,
            weight=-10.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
        ),
        "undesired_contacts": RewTermCfg(
            func=instinct_mdp.undesired_contacts,
            weight=-0.1,
            params={
                "sensor_name": "contact_forces",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=[
                        r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                    ],
                ),
                "threshold": 1.0,
            },
        ),
        "applied_torque_limits_by_ratio": RewTermCfg(
            func=instinct_mdp.applied_torque_limits_by_ratio,
            weight=-0.05,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=[
                        ".*ankle.*",
                        ".*wrist.*",
                    ],
                )
            },
        ),
    }


def make_events() -> dict[str, EventTermCfg]:
    """Event specifications for the perceptive shadowing MDP."""
    return {
        # domain rand
        "physics_material": EventTermCfg(
            func=mdp.geom_friction,
            mode="reset",  # NOTE: unilab pinned 事件仅支持 reset；原版 startup 的 per-env 常数语义偏差待核对
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=".*"),
                "ranges": {
                    0: (1.25, 2.0),
                    1: (1.2, 1.8),
                    2: (0.0, 0.5),
                },
                "operation": "abs",
                "distribution": "uniform",
            },
        ),
        "add_joint_default_pos": EventTermCfg(
            func=instinct_mdp.randomize_default_joint_pos,
            mode="reset",  # NOTE: unilab pinned 事件仅支持 reset；原版 startup 的 per-env 常数语义偏差待核对
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                "offset_distribution_params": (-0.01, 0.01),
                "operation": "add",
                "distribution": "uniform",
            },
        ),
        "base_com": EventTermCfg(
            func=mdp.randomize_rigid_body_com,
            mode="reset",  # NOTE: unilab pinned 事件仅支持 reset；原版 startup 的 per-env 常数语义偏差待核对
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
                "com_range": {
                    "x": (-0.025, 0.025),
                    "y": (-0.05, 0.05),
                    "z": (-0.05, 0.05),
                },
            },
        ),
        "randomize_ray_offsets": EventTermCfg(
            func=instinct_mdp.randomize_camera_mount_offsets,
            mode="reset",  # NOTE: unilab pinned 事件仅支持 reset；原版 startup 的 per-env 常数语义偏差待核对
            params={
                "offset_pose_ranges": {
                    "x": (-0.01, 0.01),
                    "y": (-0.01, 0.01),
                    "z": (-0.01, 0.01),
                    "roll": (-math.radians(2), math.radians(2)),
                    "pitch": (-math.radians(10), math.radians(10)),
                    "yaw": (-math.radians(2), math.radians(2)),
                },
                "distribution": "uniform",
            },
        ),
        "randomize_actuator_gains": EventTermCfg(
            func=mdp.pd_gains,
            mode="reset",  # NOTE: unilab pinned 事件仅支持 reset；原版 startup 的 per-env 常数语义偏差待核对
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "kp_range": (0.8, 1.2),
                "kd_range": (0.9, 1.1),
                "operation": "scale",
                "distribution": "uniform",
            },
        ),
        "randomize_rigid_body_mass": EventTermCfg(
            func=mdp.randomize_rigid_body_mass,
            mode="reset",  # NOTE: unilab pinned 事件仅支持 reset；原版 startup 的 per-env 常数语义偏差待核对
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=[
                        "torso_link",
                        "left_ankle.*",
                        "right_ankle.*",
                        "left_wrist.*",
                        "right_wrist.*",
                    ],
                ),
                # mjlab dr.pseudo_inertia 的 alpha = 0.5*log(mass_scale)；
                # unilab 直接采样质量倍率: exp(2*alpha) ∈ (0.8, 1.2)。
                "mass_distribution_params": (0.8, 1.2),
                "operation": "scale",
                "distribution": "uniform",
                # mjlab dr.pseudo_inertia 默认重算惯量；unilab reset-payload
                # 通道无重算契约——显式关闭（偏差记录：质量变化时惯量保持
                # 原值，几何量级 0.8–1.2×，对 shadowing 任务影响待训练统计核对）。
                "recompute_inertia": False,
            },
        ),
        # NOTE: match_motion_ref_with_scene 的启动对齐由 env 工厂构造后显式
        # 执行（unilab 场景住户契约外的任务自有步骤），不作为 manager 事件。
        "reset_robot": EventTermCfg(
            func=instinct_mdp.reset_robot_state_by_reference,
            mode="reset",
            params={
                "motion_ref_cfg": SceneEntityCfg("motion_reference"),
                "asset_cfg": SceneEntityCfg("robot"),
                # reset with position offset to put the robot_reference in scene.
                "position_offset": [0.0, 0.0, 0.0],
                "dof_vel_ratio": 1.0,
                "base_lin_vel_ratio": 1.0,
                "base_ang_vel_ratio": 1.0,
                # Pose randomization (+-5cm position, +-6degrees rotation)
                "randomize_pose_range": {
                    "x": (-0.15, 0.15),
                    "y": (-0.15, 0.15),
                    "z": (0.0, 0.0),
                },
                # Velocity randomization (+-0.1 m/s linear, +-0.1 rad/s angular)
                "randomize_velocity_range": {},
                # Joint position randomization (+-0.1 rad)
                "randomize_joint_pos_range": (-0.1, 0.1),
            },
        ),
        "bin_fail_counter_smoothing": EventTermCfg(
            func=instinct_mdp.beyondmimic_bin_fail_counter_smoothing,
            mode="interval",
            interval_range_s=(0.02, 0.02),  # every environment step
            params={
                "curriculum_name": "beyond_adaptive_sampling",
            },
        ),
        # "push_robot": EventTermCfg(
        #     func=mdp.push_by_setting_velocity,
        #     mode="interval",
        #     interval_range_s=(0.5, 2.0),
        #     params={
        #         "asset_cfg": SceneEntityCfg("robot"),
        #         "velocity_range": {
        #             "x": (-0.5, 0.5),
        #             "y": (-0.5, 0.5),
        #             "z": (-0.2, 0.2),
        #             "roll": (-0.52, 0.52),
        #             "pitch": (-0.52, 0.52),
        #             "yaw": (-0.78, 0.78),
        #         },
        #     },
        # ),
    }


def make_curriculum() -> dict[str, CurriculumTermCfg]:
    """Curriculum specifications for the perceptive shadowing MDP."""
    return {
        "beyond_adaptive_sampling": CurriculumTermCfg(  # type: ignore
            func=instinct_mdp.BeyondConcatMotionAdaptiveWeighting,
        ),
    }


def make_terminations() -> dict[str, DoneTermCfg]:
    """Termination specifications for the perceptive shadowing MDP."""
    return {
        "time_out": DoneTermCfg(func=mdp.time_out, time_out=True),
        "illegal_reset_contact": DoneTermCfg(
            func=instinct_mdp.illegal_reset_contact,
            time_out=True,
            params={
                "sensor_name": "contact_forces",
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=[
                        r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                    ],
                ),
                "threshold": 500,
                "episode_length_threshold": 2,
            },
        ),
        "base_pos_too_far": DoneTermCfg(
            func=instinct_mdp.pos_far_from_ref,
            time_out=False,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "reference_cfg": SceneEntityCfg("motion_reference"),
                "distance_threshold": 0.25,
                "check_at_keyframe_threshold": -1,
                "print_reason": False,
                "height_only": True,
            },
        ),
        "base_pg_too_far": DoneTermCfg(
            func=instinct_mdp.projected_gravity_far_from_ref,
            time_out=False,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "reference_cfg": SceneEntityCfg("motion_reference"),
                "projected_gravity_threshold": 0.8,
                "check_at_keyframe_threshold": -1,
                "z_only": False,
                "print_reason": False,
            },
        ),
        "link_pos_too_far": DoneTermCfg(
            func=instinct_mdp.link_pos_far_from_ref,
            time_out=False,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "reference_cfg": SceneEntityCfg(
                    "motion_reference",
                    body_names=[
                        "left_ankle_roll_link",
                        "right_ankle_roll_link",
                        "left_wrist_yaw_link",
                        "right_wrist_yaw_link",
                    ],
                    preserve_order=True,
                ),
                "distance_threshold": 0.25,
                "in_base_frame": False,
                "check_at_keyframe_threshold": -1,
                "height_only": True,
                "print_reason": False,
            },
        ),
        "dataset_exhausted": DoneTermCfg(
            func=instinct_mdp.dataset_exhausted,
            time_out=True,
            params={
                "reference_cfg": SceneEntityCfg("motion_reference"),
                "print_reason": False,
            },
        ),
        "out_of_border": DoneTermCfg(
            func=instinct_mdp.terrain_out_of_bounds,
            time_out=True,
            params={"asset_cfg": SceneEntityCfg("robot"), "print_reason": False, "distance_buffer": 0.1},
        ),
    }


def make_monitors() -> dict[str, MonitorTermCfg]:
    """Monitor specifications for the perceptive shadowing MDP."""
    return {
        "dataset": MonitorTermCfg(
            func=MotionReferenceMonitorTerm,
            params=dict(
                asset_cfg=SceneEntityCfg("motion_reference"),
                sample_stat_interval=500,
                top_n_samples=5,
            ),
        ),
        "shadowing_position": MonitorTermCfg(
            func=ShadowingPositionMonitorTerm,
            params=dict(
                robot_cfg=SceneEntityCfg("robot"),
                motion_reference_cfg=SceneEntityCfg("motion_reference"),
                in_base_frame=True,
                check_at_keyframe_threshold=0.03,
            ),
        ),
        "shadowing_rotation": MonitorTermCfg(
            func=ShadowingRotationMonitorTerm,
            params=dict(
                robot_cfg=SceneEntityCfg("robot"),
                motion_reference_cfg=SceneEntityCfg("motion_reference"),
                masking=True,
            ),
        ),
        "shadowing_joint_pos": MonitorTermCfg(
            func=ShadowingJointPosMonitorTerm,
            params=dict(
                robot_cfg=SceneEntityCfg("robot"),
                motion_reference_cfg=SceneEntityCfg("motion_reference"),
                masking=True,
            ),
        ),
        "shadowing_joint_vel": MonitorTermCfg(
            func=ShadowingJointVelMonitorTerm,
            params=dict(
                robot_cfg=SceneEntityCfg("robot"),
                motion_reference_cfg=SceneEntityCfg("motion_reference"),
                masking=True,
            ),
        ),
        "shadowing_link_pos_b": MonitorTermCfg(
            func=ShadowingLinkPosMonitorTerm,
            params=dict(
                robot_cfg=SceneEntityCfg("robot"),
                motion_reference_cfg=SceneEntityCfg("motion_reference"),
                in_base_frame=True,
                masking=True,
            ),
        ),
        "shadowing_link_pos_w": MonitorTermCfg(
            func=ShadowingLinkPosMonitorTerm,
            params=dict(
                robot_cfg=SceneEntityCfg("robot"),
                motion_reference_cfg=SceneEntityCfg("motion_reference"),
                in_base_frame=False,
                masking=True,
            ),
        ),
    }


@dataclass(kw_only=True)
class PerceptiveShadowingEnvCfg(InstinctRlEnvCfg):
    scene: PerceptiveShadowingSceneCfg = field(default_factory=lambda: PerceptiveShadowingSceneCfg())
    decimation: int = 4
    commands: dict = field(default_factory=make_perceptive_commands)
    actions: dict = field(default_factory=make_actions)
    observations: dict = field(default_factory=make_observations)
    rewards: dict = field(default_factory=lambda: MultiRewardCfg({"rewards": make_rewards()}))
    events: dict = field(default_factory=make_events)
    curriculum: dict = field(default_factory=make_curriculum)
    terminations: dict = field(default_factory=make_terminations)
    monitors: dict = field(default_factory=make_monitors)

    def __post_init__(self):
        # All managers are already dicts, no conversion needed!
        # general settings
        self.decimation = 4
        self.episode_length_s = 10.0
        # simulation settings
        self.sim.mujoco.timestep = 1.0 / 50.0 / self.decimation
        # Use task-level solver caps consistent with mjlab examples instead of
        # relying on MujocoCfg global defaults (100/50).
        self.sim.mujoco.iterations = 10
        self.sim.mujoco.ls_iterations = 20
        # MuJoCo 3.5's native CCD can exhaust the old 128-iteration ceiling on
        # the motion-matched perceptive terrain.
        self.sim.mujoco.ccd_iterations = 128
        self.sim.nconmax = 128
        self.sim.njmax = 512
        self.sim.contact_sensor_maxmatch = 128
