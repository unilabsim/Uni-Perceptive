"""mjlab sensor ``GridPatternCfg``, verbatim (BSD-3-Clause); see NOTICE.

Source: mjlab ``sensor/raycast_sensor.py`` (indent normalized to 4 spaces).
Used only as the ray-pattern field type of the ported virtual-obstacle cfgs.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import torch


@dataclass
class GridPatternCfg:
    """Grid pattern - parallel rays in a 2D grid."""

    size: tuple[float, float] = (1.0, 1.0)
    """Grid size (length, width) in meters."""

    resolution: float = 0.1
    """Spacing between rays in meters."""

    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    """Ray direction in frame-local coordinates."""

    def generate_rays(
        self, mj_model: mujoco.MjModel | None, device: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate ray pattern (local_offsets, local_directions)."""
        del mj_model  # Unused for grid pattern
        size_x, size_y = self.size
        res = self.resolution

        x = torch.arange(
            -size_x / 2, size_x / 2 + res * 0.5, res, device=device, dtype=torch.float32
        )
        y = torch.arange(
            -size_y / 2, size_y / 2 + res * 0.5, res, device=device, dtype=torch.float32
        )
        grid_x, grid_y = torch.meshgrid(x, y, indexing="xy")

        num_rays = grid_x.numel()
        local_offsets = torch.zeros((num_rays, 3), device=device, dtype=torch.float32)
        local_offsets[:, 0] = grid_x.flatten()
        local_offsets[:, 1] = grid_y.flatten()

        direction = torch.tensor(self.direction, device=device, dtype=torch.float32)
        direction = direction / direction.norm()
        local_directions = direction.unsqueeze(0).expand(num_rays, 3).clone()

        return local_offsets, local_directions


__all__ = ["GridPatternCfg"]
