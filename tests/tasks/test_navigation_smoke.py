"""Registry-level smoke tests for the perceptive navigation task."""

from __future__ import annotations

import pytest


def test_task_module_registers_on_import() -> None:
    """The navigation module imports cleanly and registers the task."""
    from perceptive_unilab.tasks.navigation import make_navigation_env  # noqa: F401
    from unilab.base.registry import contains, list_registered_envs

    assert contains("G1NavigationRayCastUnitree")
    assert "G1NavigationRayCastUnitree" in list_registered_envs()


def test_bootstrap_contract_declares_navigation_module() -> None:
    """The unilab.tasks entry point target declares the registry module."""
    from perceptive_unilab.tasks import __unilab_registry_modules__

    assert "perceptive_unilab.tasks.navigation" in __unilab_registry_modules__


def test_low_level_default_assets_exist() -> None:
    """The frozen ONNX low-level backend ships with the package."""
    from perceptive_unilab.tasks.navigation.low_level import DEFAULT_DEPLOY, DEFAULT_ONNX

    assert DEFAULT_ONNX.is_file() and DEFAULT_ONNX.suffix == ".onnx"
    assert DEFAULT_DEPLOY.is_file()


@pytest.mark.slow
def test_navigation_env_constructs_and_steps() -> None:
    """Full MuJoCo construction smoke; requires the mujoco extra."""
    from unilab.base.registry import ensure_registries, make

    ensure_registries(packages=("perceptive_unilab.tasks.navigation",))
    env = make("G1NavigationRayCastUnitree", sim_backend="mujoco", num_envs=1)
    try:
        obs, info = env.reset()
        assert obs is not None
        for _ in range(3):
            env.step(env.action_space.sample())
    finally:
        env.close()