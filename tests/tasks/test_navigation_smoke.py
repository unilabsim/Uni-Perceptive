"""Registry-level smoke tests for the perceptive navigation task."""

from __future__ import annotations

import pytest


def test_task_module_registers_on_import() -> None:
    """The navigation module imports cleanly and registers the task."""
    from unilab.base.registry import contains, list_registered_envs

    from uniperceptive.tasks.navigation import make_navigation_env  # noqa: F401

    assert contains("G1NavigationRayCastUnitree")
    assert "G1NavigationRayCastUnitree" in list_registered_envs()


def test_bootstrap_contract_declares_navigation_module() -> None:
    """The unilab.tasks entry point target declares the registry module."""
    from uniperceptive.tasks import __unilab_registry_modules__

    assert "uniperceptive.tasks.navigation" in __unilab_registry_modules__


def test_low_level_default_assets_exist() -> None:
    """The frozen ONNX low-level backend ships with the package."""
    from uniperceptive.tasks.navigation.low_level import DEFAULT_DEPLOY, DEFAULT_ONNX

    assert DEFAULT_ONNX.is_file() and DEFAULT_ONNX.suffix == ".onnx"
    assert DEFAULT_DEPLOY.is_file()


@pytest.mark.slow
def test_navigation_env_constructs_and_steps() -> None:
    """Full MuJoCo construction smoke; requires the mujoco extra."""
    from importlib.resources import files
    from pathlib import Path

    import torch
    from omegaconf import OmegaConf
    from unilab.base.config_adapter import EnvConfigAdapter
    from unilab.base.registry import ensure_registries, make

    root = Path(__file__).resolve().parents[2]
    task = root / "src/uniperceptive/conf/ppo/task/g1_navigation_raycast_unitree"
    cfg = OmegaConf.merge(
        OmegaConf.load(str(files("unilab").joinpath("conf/ppo/config.yaml"))),
        OmegaConf.load(task / "base.yaml"),
        OmegaConf.load(task / "mujoco.yaml"),
        {"training": {"device": "cpu"}},
    )
    override = EnvConfigAdapter(cfg, root_dir=root).build_task_env_cfg_override()
    ensure_registries(packages=("uniperceptive.tasks.navigation",))
    env = make(
        "G1NavigationRayCastUnitree",
        sim_backend="mujoco",
        num_envs=1,
        env_cfg_override=override,
    )
    try:
        obs, info = env.reset()
        assert obs is not None
        for _ in range(3):
            env.step(torch.zeros((1, env.action_space.shape[-1]), device=env.device))
    finally:
        env.close()
