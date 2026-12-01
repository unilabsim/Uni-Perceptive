"""Run the UniLab PPO entrypoint with navigation overlays in Viser."""

from __future__ import annotations

import runpy

from uniperceptive.tasks.navigation.viser_overlays import navigation_viser_overlays


def main() -> None:
    with navigation_viser_overlays():
        runpy.run_module("unilab.scripts.train_rsl_rl", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
