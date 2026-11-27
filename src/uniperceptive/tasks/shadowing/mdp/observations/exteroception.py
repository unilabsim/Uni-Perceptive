"""Ported InstinctMJ exteroception observation terms.

Adaptation: UniLab has no scene sensor registry — the perceptive-shadowing
depth camera is the task-owned ray pattern in ``tasks.shadowing.perception``
(``DepthImage`` term, which already applies the image-plane projection and the
active noise pipeline: depth normalization + crop/resize). The legacy
``visualizable_image(sensor_cfg, data_type="distance_to_image_plane_noised")``
signature is kept as a shim that delegates to the env-registered
``DepthImage`` instance; the env cfg translation wires ``DepthImage`` directly
and keeps this shim only for parity with other configs that call it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch
from unilab.managers import ManagerTermBase, ManagerTermBaseCfg, SceneEntityCfg

from ..events.randomization import _randomize_prop_by_op

if TYPE_CHECKING:
    from unilab.envs import ManagerBasedRlEnv as ManagerBasedEnv

    from uniperceptive.tasks.shadowing.perception import DepthImage

DEPTH_IMAGE_TERM_ATTR = "_shadowing_depth_image_term"
"""Env attribute the wiring sets to the shared ``DepthImage`` term instance."""


def _debug_visualize_image(
    image: torch.Tensor,
    scale_up_vis: int = 5,
    window_name: str = "vis_image",
) -> None:
    """Visualize images in a cv2 window for debugging purposes (lazy cv2 import)."""
    import cv2  # optional debug dependency; imported only when debug_vis is on

    # automatically normalize images to [0, 255]
    img = (image * 255.0 / image.max()).cpu().numpy().astype("uint8")  # (H, W)
    # Scale up the image for better visualization
    img = cv2.resize(img, (img.shape[1] * scale_up_vis, img.shape[0] * scale_up_vis), interpolation=cv2.INTER_AREA)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.imshow(window_name, img)
    cv2.waitKey(1)


def visualizable_image(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("camera"),
    data_type: str = "distance_to_image_plane_noised",
    debug_vis: bool = False,
    scale_up_vis: int = 5,
    history_skip_frames: int = 0,
) -> torch.Tensor:
    """Depth image from the task-owned ray pattern (InstinctMJ parity shim).

    InstinctMJ read ``sensor.data.output["distance_to_image_plane_noised"]``
    from the NoisyGroupedRayCasterCamera — the post-noise-pipeline image. The
    UniLab ``DepthImage`` term computes the identical pipeline, so the shim
    delegates to the wiring-registered instance. ``history_skip_frames`` only
    applies when the registered term produces a history dimension (UniLab
    traces fresh at observation time; the InstinctMJ 60 Hz update-period
    semantics have no per-step staleness on this side).
    """
    del sensor_cfg  # the pattern carries its own attachment config
    if "history" in data_type:
        raise NotImplementedError(
            "history data types require the wiring-level history buffer; the "
            "perceptive-shadowing cfg does not use them."
        )
    depth_term: DepthImage | None = getattr(env, DEPTH_IMAGE_TERM_ATTR, None)
    if depth_term is None:
        raise RuntimeError(
            "visualizable_image requires the wiring to register the DepthImage "
            f"term on the env as `{DEPTH_IMAGE_TERM_ATTR}`."
        )
    images = depth_term(env)  # (N, 1, H, W)
    if debug_vis:
        _debug_visualize_image(
            images[0, 0], scale_up_vis=scale_up_vis, window_name="depth_image"
        )
    return images


class delayed_visualizable_image(ManagerTermBase):
    """Delayed image sampling from a history-carrying depth source.

    Kept for config parity; the perceptive-shadowing cfg does not use it (the
    source ``data_histories`` field is commented out). The UniLab wiring must
    provide a history buffer through the same ``DEPTH_IMAGE_TERM_ATTR``
    registry before this term can run.
    """

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedEnv):
        super().__init__(env)
        self.data_type = cfg.params["data_type"]  # must have "history" in the data_type
        assert "history" in self.data_type, "data_type must have 'history' in it"
        self.delayed_frame_ranges = cfg.params.get("delayed_frame_ranges", (0, 0))  # (min_delay, max_delay)
        self.delayed_frame_distribution: Literal["uniform", "log_uniform"] = cfg.params.get(
            "delayed_frame_distribution", "uniform"
        )
        self._num_delayed_frames = torch.zeros(env.num_envs, device=env.device)
        self.history_skip_frames = max(cfg.params.get("history_skip_frames", 1), 1)
        self.num_output_frames = max(cfg.params.get("num_output_frames", 0), 1)
        depth_term = getattr(env, DEPTH_IMAGE_TERM_ATTR, None)
        if depth_term is None or not hasattr(depth_term, "history_length"):
            raise RuntimeError(
                "delayed_visualizable_image requires a history-carrying depth "
                f"source registered as `{DEPTH_IMAGE_TERM_ATTR}`."
            )
        self.sensor_history_length = depth_term.history_length

        # build frame offset based on num_output_frames and history_skip_frames
        # use reverse order because [:, -1] gets the latest frame in sensor data.
        self.frame_offset = torch.flip(
            torch.arange(
                0,
                self.num_output_frames * self.history_skip_frames,
                self.history_skip_frames,
                device=env.device,
            ),
            dims=(0,),
        )  # (num_output_frames,)

        self.check_delay_bounds()

    def check_delay_bounds(self) -> None:
        """Raise if the delayed frame ranges exceed the history length."""
        max_delayed_frames = self.delayed_frame_ranges[1]
        frames_needed_if_no_delay = (self.num_output_frames - 1) * self.history_skip_frames + 1
        if (frames_needed_if_no_delay + max_delayed_frames) > self.sensor_history_length:
            raise ValueError(
                "The delayed frame ranges are too large for the sensor history length. The maximum delayed frames is"
                f" {max_delayed_frames}, but the frames needed if no delay is {frames_needed_if_no_delay}, which is"
                f" {frames_needed_if_no_delay + max_delayed_frames}."
            )

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._num_delayed_frames[env_ids] = _randomize_prop_by_op(
            self._num_delayed_frames[env_ids].unsqueeze(-1),
            self.delayed_frame_ranges,
            None,
            slice(None),
            operation="abs",
            distribution=self.delayed_frame_distribution,
        ).squeeze(-1)  # (N,)

    def __call__(
        self,
        env: ManagerBasedEnv,
        data_type: str,
        sensor_cfg: SceneEntityCfg = SceneEntityCfg("camera"),
        history_skip_frames: int = 0,
        num_output_frames: int = 0,
        delayed_frame_ranges: tuple[int, int] = (0, 0),
        delayed_frame_distribution: Literal["uniform", "log_uniform"] = "uniform",
        debug_vis: bool = False,
        scale_up_vis: int = 5,
    ) -> torch.Tensor:
        """Get the delayed frames from the registered history-carrying source."""
        depth_term = getattr(env, DEPTH_IMAGE_TERM_ATTR, None)
        if depth_term is None or not hasattr(depth_term, "history_buffer"):
            raise RuntimeError(
                "delayed_visualizable_image requires a history buffer registered "
                f"as `{DEPTH_IMAGE_TERM_ATTR}`."
            )
        images = depth_term.history_buffer().clone()  # (N, history, H, W)
        frame_indices = (
            self.sensor_history_length - self.frame_offset.unsqueeze(0) - self._num_delayed_frames.unsqueeze(1) - 1
        )  # (N, num_output_frames)
        frame_indices = frame_indices.to(torch.long)
        assert (frame_indices >= 0).all(), f"frame_indices should be non-negative, but got {frame_indices}"
        assert (
            frame_indices < self.sensor_history_length
        ).all(), f"frame_indices should be less than the sensor history length {self.sensor_history_length}"
        batch_indices = (
            torch.arange(images.shape[0], device=images.device)
            .unsqueeze(1)
            .expand(-1, frame_indices.shape[1])
            .to(torch.long)
        )
        delayed_frames = images[batch_indices, frame_indices]  # (N, num_output_frames, H, W)
        if debug_vis:
            _debug_visualize_image(
                delayed_frames.permute(1, 2, 0, 3).flatten(start_dim=0, end_dim=1).flatten(start_dim=1, end_dim=2),
                scale_up_vis,
            )
        return delayed_frames  # still delayed_frames[:, -1] shall be the latest frame.
