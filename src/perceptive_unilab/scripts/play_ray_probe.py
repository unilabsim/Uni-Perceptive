"""Interactive play with a live view of the uni_ray forward-scan image.

Wraps ``NormalizedRayScan._trace_once`` at runtime (class level, covering both
the observation-manager instance and the action-term instance) and renders the
16x32 ray-distance image that the policy actually sees, live, during normal
interactive play. Library code is untouched; close the viewer window to stop.

Display modes (``RAY_PROBE_MODE``):

- ``ansi`` (default): draws the 16x32 image in the terminal with the same
  turbo colormap as the saved PNG, using half-block characters (two image
  pixels per terminal cell: foreground = top pixel, background = bottom
  pixel), so the block is a fixed 32 columns wide and immune to terminal
  resize. Blue = near, green/yellow = mid, red = far/miss, and a raw-zero
  reading (the suspected failure mode) is magenta.
- ``image``: same coloring but saved as PNG frames under
  ``RAY_PROBE_DUMP_DIR`` (default ``/tmp/ray_probe``) instead of the terminal,
  one frame every ``RAY_PROBE_EVERY`` calls plus every zero frame. Works
  headless (Agg backend).

Numeric stats print every ``RAY_PROBE_EVERY``-th call and immediately on any
zero frame; a fully zero frame is flagged ``!!! ALL-ZERO FRAME``.

Only the observation-manager scan instance (the one the policy actually sees)
is drawn; the action term's separate teleop-rule instance is ignored, and
``ansi`` draws at most one frame per env step (post-reset re-traces within
the same step are skipped) with per-line erase codes so interleaved output
cannot desync the in-place redraw. Set ``RAY_PROBE_ROWS=0`` to hide the
per-row minimum distances printed under the stats line.

Usage (same CLI as ``play_interactive.py``)::

    uv run --extra ray python scripts/play_ray_probe.py \
        --algo ppo --task g1_navigation_raycast_unitree --sim mujoco \
        algo.load_run=2026-10-28_06-56-07_mujoco algo.checkpoint=3400 \
        env.actions.navigation.log_goal=true env.actions.navigation.show_rays=true
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

import unilab.scripts.play_interactive as play_interactive_module
from perceptive_unilab.tasks.navigation.ray_observation import HEIGHT, WIDTH, NormalizedRayScan


class _RayProbe:
    _turbo_lut: np.ndarray | None = None

    def __init__(self, every: int, mode: str, dump_dir: str) -> None:
        self.every = max(1, every)
        self.mode = mode
        self.dump_dir = dump_dir
        self.calls = 0
        self._drawn_lines = 0
        self._original = NormalizedRayScan._trace_once
        self._mpl = None
        self._last_step: int | None = None
        self._show_rows = os.environ.get("RAY_PROBE_ROWS", "1") not in ("0", "false", "False")

    def install(self) -> None:
        probe = self

        def _traced(self: NormalizedRayScan, env, ray_pattern=None):  # noqa: ANN001
            distances = probe._original(self, env, ray_pattern)
            if probe._is_action_term_scan(self, env):
                # The action term owns a second scan instance (teleop rule
                # only); the policy never sees it, so never draw it.
                return distances
            probe.report(distances, self.ray_pattern.max_distance, env)
            return distances

        NormalizedRayScan._trace_once = _traced

    def _is_action_term_scan(self, scan: NormalizedRayScan, env) -> bool:
        try:
            term = env.action_manager.get_term("navigation")
        except (AttributeError, KeyError):
            return False
        return getattr(term, "_scan", None) is scan

    def _image(self, distances: torch.Tensor, max_distance: float) -> np.ndarray:
        """Env-0 (HEIGHT, WIDTH) normalized image; zeros mapped to NaN."""
        image = (
            distances.detach()[0].reshape(HEIGHT, WIDTH).float().cpu().numpy().astype(np.float64)
        )
        normalized = image / max_distance
        normalized[image == 0.0] = np.nan
        return normalized

    def _turbo_rgb(self, normalized: np.ndarray) -> np.ndarray:
        """``(HEIGHT, WIDTH, 3)`` uint8 with the saved PNG's turbo colormap.

        Raw-zero readings (NaN after ``_image``) map to magenta so the suspected
        failure mode stays visible under the new colormap.
        """
        if _RayProbe._turbo_lut is None:
            import matplotlib

            matplotlib.use("Agg")
            from matplotlib import colormaps

            _RayProbe._turbo_lut = (
                colormaps["turbo"](np.linspace(0.0, 1.0, 256))[:, :3] * 255.0
            ).astype(np.uint8)
        value = np.clip(np.nan_to_num(normalized, nan=-1.0), 0.0, 1.0)
        rgb = _RayProbe._turbo_lut[(value * 255.0).astype(np.int64)]
        return np.where(
            np.isnan(normalized)[..., None],
            np.array((255, 0, 255), dtype=np.uint8),
            rgb,
        )

    def _draw_ansi(self, normalized: np.ndarray, stats: str) -> None:
        lines = [f"\033[1m{stats}\033[0m\033[K"]
        if self._show_rows:
            filled = np.where(np.isnan(normalized), np.inf, normalized)
            row_min = np.min(filled, axis=1)
            row_min = np.where(np.isinf(row_min), np.nan, row_min)
            cells = " ".join(
                " na" if np.isnan(value) else f"{value * 3.0:.1f}" for value in row_min
            )
            lines.append(f"rowmin[m] {cells}\033[K")
        # Half-block rendering: one terminal cell carries two image pixels
        # (foreground = top pixel, background = bottom pixel) in the same turbo
        # colors as the saved PNG. The block is 32 columns x 8 rows regardless
        # of terminal size, so resize/wrap cannot distort it.
        rgb = self._turbo_rgb(normalized)
        for pair in range(HEIGHT // 2):
            top = rgb[2 * pair]
            bottom = rgb[2 * pair + 1]
            cells = []
            for column in range(WIDTH):
                r, g, b = top[column]
                r2, g2, b2 = bottom[column]
                cells.append(f"\033[38;2;{r};{g};{b};48;2;{r2};{g2};{b2}m\u2580")
            lines.append("".join(cells) + "\033[0m\033[K")
        lines.append("turbo: blue=near green/yellow=mid red=far/miss raw-zero=magenta\033[K")
        block = "\n".join(lines)
        if self._drawn_lines:
            # Move the cursor back up onto the previous frame and redraw it.
            block = f"\033[{self._drawn_lines}A\r" + block
        sys.stdout.write(block + "\n")
        sys.stdout.flush()
        self._drawn_lines = len(lines)

    def _dump_png(self, normalized: np.ndarray, step: int) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        os.makedirs(self.dump_dir, exist_ok=True)
        shown = np.nan_to_num(normalized, nan=-0.1)
        plt.imsave(
            os.path.join(self.dump_dir, f"frame_step{step:07d}.png"),
            shown,
            vmin=0.0,
            vmax=1.0,
            cmap="turbo",
        )

    def _show_mpl(self, normalized: np.ndarray, stats: str) -> None:
        import matplotlib

        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt

        if self._mpl is None:
            plt.ion()
            figure, axis = plt.subplots(figsize=(8, 4))
            self._mpl = (
                figure,
                axis,
                axis.imshow(np.zeros((HEIGHT, WIDTH)), vmin=0.0, vmax=1.0, cmap="turbo"),
            )
            axis.set_title("uni_ray forward scan (env 0)")
            figure.canvas.manager.set_window_title("ray probe")
        figure, axis, image = self._mpl
        shown = np.nan_to_num(normalized, nan=-0.1)
        image.set_data(shown)
        axis.set_title(f"uni_ray forward scan (env 0)  {stats}", fontsize=9)
        figure.canvas.draw_idle()
        figure.canvas.flush_events()

    def report(
        self,
        distances: torch.Tensor,
        max_distance: float,
        env,
    ) -> None:
        self.calls += 1
        flat = distances.detach().reshape(-1).float()
        total = int(flat.numel())
        zeros = int((flat == 0).sum())
        hits = int(((flat > 0) & (flat < max_distance)).sum())
        loud = zeros > 0
        report_now = loud or self.calls % self.every == 0
        if not report_now:
            return
        step = getattr(env, "common_step_counter", -1)
        if self.mode == "ansi" and step == self._last_step:
            # A post-reset recompute within the same env step re-traces;
            # drawing it would interleave a second block and desync redraw.
            return
        self._last_step = step
        if zeros == total:
            tag = "!!! ALL-ZERO FRAME"
        elif loud:
            tag = "WARN partial zeros"
        else:
            tag = "ray"
        stats = (
            f"#{self.calls} step={step} {tag}: zeros={zeros}/{total} "
            f"hits={hits} min={flat.min():.3f} mean={flat.mean():.3f} "
            f"max={flat.max():.3f}"
        )
        normalized = self._image(distances, max_distance)
        if self.mode == "image":
            if report_now:
                self._dump_png(normalized, step)
            print(f"[ray-probe] {stats}", flush=True)
        elif self.mode == "mpl":
            print(f"[ray-probe] {stats}", flush=True)
            try:
                self._show_mpl(normalized, stats)
            except Exception as exc:  # fall back to ANSI when no display
                print(f"[ray-probe] mpl unavailable ({exc}); switching to ansi", flush=True)
                self.mode = "ansi"
                self._draw_ansi(normalized, stats)
        else:
            self._draw_ansi(normalized, stats)


def main(argv: list[str] | None = None) -> None:
    probe = _RayProbe(
        every=int(os.environ.get("RAY_PROBE_EVERY", "10")),
        mode=os.environ.get("RAY_PROBE_MODE", "ansi").strip().lower(),
        dump_dir=os.environ.get("RAY_PROBE_DUMP_DIR", "/tmp/ray_probe"),
    )
    probe.install()
    play_interactive_module.main(argv)


if __name__ == "__main__":
    main()
