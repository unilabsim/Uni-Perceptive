"""Ported InstinctMJ perceptive-shadowing event terms (DR subset).

Adaptation decisions (vs the mjlab ``dr`` engine):

- ``mdp.dr.geom_friction`` / ``dr.pd_gains`` / ``dr.pseudo_inertia`` are used
  directly from UniLab's pinned model-field event classes in the env cfg
  translation (``unilab.envs.mdp.geom_friction`` / ``pd_gains`` /
  ``randomize_rigid_body_mass``); they are not re-declared here.
- ``randomize_rigid_body_com`` delegates to UniLab's pinned
  ``randomize_rigid_body_com`` model-field event.
- ``randomize_default_joint_pos`` maps onto UniLab's encoder-bias channel
  (``entity.data.encoder_bias_tensor``, consumed by ``joint_pos_rel(biased=...)``):
  mjlab mutates the default joint pos table, UniLab keeps the table cold and
  expresses the same calibration error as a per-env encoder bias.
- ``randomize_ray_offsets`` / ``randomize_camera_offsets`` collapse into
  ``randomize_camera_mount_offsets``: UniLab's depth camera is the task-owned
  ray pattern (``tasks.shadowing.perception``), so installation errors become
  per-env mount offsets attached to the env and consumed by ``DepthImage``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from uniperceptive.tasks.shadowing.motion_reference import math_compat as math_utils

if TYPE_CHECKING:
    from unilab.envs import ManagerBasedRlEnv
    from unilab.managers import SceneEntityCfg

CAMERA_MOUNT_OFFSETS_ATTR = "_shadowing_camera_mount_offsets"
"""Env attribute the per-env camera mount offsets are stored under.

Contract: ``DepthImage`` reads this attribute at trace time and applies
``offset_pos`` / ``offset_quat_wxyz`` on top of the pattern's nominal mount
(see ``perception.make_depth_camera_pattern``). Missing attribute = no
installation error (play defaults).
"""


def _randomize_prop_by_op(
    data: torch.Tensor,
    distribution_params: tuple[float, float],
    env_ids: torch.Tensor | slice | None,
    property_ids: torch.Tensor | slice | None,
    operation: Literal["add", "scale", "abs"] = "add",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
) -> torch.Tensor:
    """Sample-and-apply helper kept verbatim from InstinctMJ (pure torch)."""
    data_randomized = data.clone()
    env_selector = slice(None) if env_ids is None else env_ids
    property_selector = slice(None) if property_ids is None else property_ids

    if data_randomized.ndim == 1:
        index = env_selector
    elif isinstance(env_selector, torch.Tensor) and isinstance(property_selector, torch.Tensor):
        # Reshape for outer-product indexing: env_ids[:, None] x property_ids[None, :]
        index = (env_selector.long().unsqueeze(1), property_selector.long().unsqueeze(0))
    else:
        index = (env_selector, property_selector)
    target = data_randomized[index]

    if distribution == "uniform":
        sampled = math_utils.sample_uniform(
            distribution_params[0],
            distribution_params[1],
            target.shape,
            device=data_randomized.device,
        )
    elif distribution == "log_uniform":
        sampled = math_utils.sample_log_uniform(
            distribution_params[0],
            distribution_params[1],
            target.shape,
            device=data_randomized.device,
        )
    elif distribution == "gaussian":
        sampled = math_utils.sample_gaussian(
            distribution_params[0],
            distribution_params[1],
            target.shape,
            device=data_randomized.device,
        )

    if operation == "add":
        randomized_target = target + sampled
    elif operation == "scale":
        randomized_target = target * sampled
    elif operation == "abs":
        randomized_target = sampled

    data_randomized[index] = randomized_target
    return data_randomized


def randomize_default_joint_pos(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    offset_distribution_params: tuple[float, float],
    operation: Literal["add", "scale", "abs"] = "add",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """Randomize the joint default positions (calibration error) as encoder bias.

    mjlab mutated ``asset.data.default_joint_pos`` in place and patched the
    action-term offset; UniLab keeps the default table cold and routes the same
    error through ``encoder_bias_tensor`` (added back by
    ``mdp.joint_pos_rel(biased=True)``). The action term reads the biased
    default through the same channel, so no separate offset patch is needed.
    """
    entity = env.scene[asset_cfg.name]
    bias = entity.data.encoder_bias_tensor.to(env.device)

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=env.device)
    joint_ids = (
        slice(None)
        if asset_cfg.joint_ids == slice(None)
        else torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=env.device)
    )

    if offset_distribution_params is not None:
        sampled = _randomize_prop_by_op(
            bias,
            offset_distribution_params,
            env_ids,
            joint_ids,
            operation=operation,
            distribution=distribution,
        )[env_ids][:, joint_ids]
        bias[env_ids, joint_ids] = sampled
    # default_joint_pos_nominal: exported as-is; UniLab keeps the cold table.


def randomize_camera_mount_offsets(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    offset_pose_ranges: dict[str, tuple[float, float]],
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """Sample per-env depth-camera installation errors (startup).

    Replaces InstinctMJ's ``randomize_ray_offsets`` (on the camera sensor's
    ray_starts/directions) and ``randomize_camera_offsets`` (dr.cam_pos /
    dr.cam_quat): same sampling space, applied as a per-env mount offset the
    ``DepthImage`` term composes with the nominal mount quaternion.

    Keys: ``x``/``y``/``z`` (position, meters) and ``roll``/``pitch``/``yaw``
    (radians) — identical to the InstinctMJ ``offset_pose_ranges`` layout.
    """
    num_env_ids = env.scene.num_envs if env_ids is None else len(env_ids)
    device = env.device
    range_list = [
        offset_pose_ranges.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=device)  # (6, 2)
    if distribution != "uniform":
        raise NotImplementedError(
            f"randomize_camera_mount_offsets supports uniform only, got {distribution!r}"
        )
    samples = math_utils.sample_uniform(
        ranges[:, 0], ranges[:, 1], (num_env_ids, 6), device=device
    )
    position = samples[..., :3]
    rotation = math_utils.quat_from_euler_xyz(
        samples[..., 3], samples[..., 4], samples[..., 5]
    )  # (N, 4) wxyz
    setattr(
        env,
        CAMERA_MOUNT_OFFSETS_ATTR,
        {"offset_pos": position, "offset_quat_wxyz": rotation, "env_ids": env_ids},
    )


__all__ = [
    "CAMERA_MOUNT_OFFSETS_ATTR",
    "_randomize_prop_by_op",
    "randomize_camera_mount_offsets",
    "randomize_default_joint_pos",
]
