"""Playback regressions for UniLab 1.6.4 / UniSim 2.9."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from uniperceptive.cli import build_command
from uniperceptive.tasks.navigation.manager_terms import NavigationAction
from uniperceptive.tasks.navigation.ray_observation import NormalizedRayScan

TASK_CONFIG = (
    Path(__file__).resolve().parents[2]
    / "src/uniperceptive/conf/ppo/task/g1_navigation_raycast_unitree"
)


def test_ray_show_alias_is_normalized_before_hydra() -> None:
    command = build_command(
        "eval",
        algo="ppo",
        task="g1_navigation_raycast_unitree",
        sim="mujoco",
        overrides=(
            "env.actions.navigation.log_goal=true",
            "env.actions.navigation.ray_show=true",
            "training.play_env_num=9",
        ),
    )
    assert "env.actions.navigation.show_rays=true" in command
    assert "env.actions.navigation.ray_show=true" not in command
    assert "training.play_env_num=9" in command


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_playback_spacing_reaches_the_renderer(backend: str) -> None:
    cfg = OmegaConf.merge(
        OmegaConf.load(TASK_CONFIG / "base.yaml"),
        OmegaConf.load(TASK_CONFIG / f"{backend}.yaml"),
    )
    assert cfg.training.play_env_num == 1
    assert cfg.training.render_spacing == 12.0


def test_debug_overlay_imports_and_applies_env_origin_once() -> None:
    origins = torch.tensor([[0.0, 0.0, 0.0], [12.0, 24.0, 0.0]])
    fake_scan = SimpleNamespace(
        ray_pattern=SimpleNamespace(max_distance=3.0),
        ensure_bound=lambda env: None,
        ray_debug=lambda env: (
            np.array([[[0.0, 0.0, 0.8], [0.0, 0.0, 0.8]], [[12.0, 24.0, 0.8], [12.0, 24.0, 0.8]]]),
            np.array([[[1.0, 0.0, 0.8], [3.0, 0.0, 0.8]], [[13.0, 24.0, 0.8], [15.0, 24.0, 0.8]]]),
        ),
    )
    action = SimpleNamespace(
        cfg=SimpleNamespace(log_goal=True, show_rays=True),
        _device=torch.device("cpu"),
        num_envs=2,
        _scan=fake_scan,
        goal=torch.tensor([[3.0, 1.0, 0.0], [15.0, 25.0, 0.0]]),
        _env=SimpleNamespace(
            scene=SimpleNamespace(
                env_origins=lambda device: origins,
                read_plan=SimpleNamespace(ready=True),
            )
        ),
    )
    overlays = NavigationAction.playback_debug_overlay_getter(action)()
    for primitives in overlays:
        assert len(primitives) == 3  # goal + one hit endpoint + one hit segment
        assert primitives[0].pos == (3.0, 1.0, 0.25)
        assert primitives[1].pos == (1.0, 0.0, 0.8)
        assert primitives[2].kind == "box"
        assert primitives[2].pos == (0.5, 0.0, 0.8)
        assert primitives[2].size == (0.005, 0.005, 0.5)


def test_cached_distances_refresh_debug_instance_ray_buffers() -> None:
    scan = SimpleNamespace(
        raw_distances=lambda env: torch.tensor([[1.0]]),
        _ray_origins=torch.full((1, 1, 3), float("nan")),
        _ray_directions=torch.full((1, 1, 3), float("nan")),
        _refresh_full_pose=lambda plan: "fresh pose",
    )

    def refresh(pose):
        assert pose == "fresh pose"
        scan._ray_origins = torch.tensor([[[2.0, 3.0, 0.8]]])
        scan._ray_directions = torch.tensor([[[1.0, 0.0, 0.0]]])

    scan._refresh_attachment_rays = refresh
    origins, endpoints = NormalizedRayScan.ray_debug(
        scan, SimpleNamespace(scene=SimpleNamespace(read_plan=object()))
    )
    np.testing.assert_allclose(origins, [[[2.0, 3.0, 0.8]]])
    np.testing.assert_allclose(endpoints, [[[3.0, 3.0, 0.8]]])


@pytest.mark.slow
def test_grid_renderer_offsets_every_robot_geom_once() -> None:
    from importlib.resources import files
    from tempfile import TemporaryDirectory

    import mujoco
    from unilab.base import registry
    from unilab.base.config_adapter import EnvConfigAdapter
    from unisim.backend.mujoco.playback import resolve_render_play_model_files
    from unisim.visualization.render_many import _set_worker_state

    cfg = OmegaConf.merge(
        OmegaConf.load(str(files("unilab").joinpath("conf/ppo/config.yaml"))),
        OmegaConf.load(TASK_CONFIG / "base.yaml"),
        OmegaConf.load(TASK_CONFIG / "mujoco.yaml"),
        {
            "training": {"play_only": True, "device": "cpu"},
            "env": {"actions": {"navigation": {"log_goal": True, "show_rays": True}}},
        },
    )
    registry.ensure_registries(packages=("uniperceptive.tasks.navigation",))
    override = EnvConfigAdapter(cfg, root_dir=TASK_CONFIG.parents[5]).build_play_env_cfg_override()
    env = registry.make(
        "G1NavigationRayCastUnitree", sim_backend="mujoco", num_envs=1, env_cfg_override=override
    )
    try:
        for _ in range(2):
            env.reset()
            env.step(torch.zeros((1, 3)))
            action = env.action_manager.get_term("navigation")
            overlays = action.playback_debug_overlay_getter()()
            assert len(overlays[0]) > 1
            origins, endpoints = action._scan.ray_debug(env)
            assert np.isfinite(origins).all()
            assert np.isfinite(endpoints).all()
            distances = np.linalg.norm(endpoints - origins, axis=-1)
            assert np.all((distances > 0) & (distances <= 3.00001))
            torso = env.scene.read_plan.ray_pose_view("robot", ("robot/torso_link",))
            np.testing.assert_allclose(origins[:, 0], torso.pos_w[:, 0].cpu().numpy(), atol=1e-5)
        snapshot = env.get_physics_state_snapshot()[0]
        with TemporaryDirectory() as output:
            model_path = resolve_render_play_model_files(env, num_envs=1, tmp_dir=output)
            model = mujoco.MjModel.from_xml_path(model_path)
            baseline, shifted = mujoco.MjData(model), mujoco.MjData(model)
            _set_worker_state(model, baseline, snapshot, np.array([0.0, 0.0]))
            _set_worker_state(model, shifted, snapshot, np.array([12.0, 24.0]))
            ids = [
                i
                for i in range(model.ngeom)
                if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith(
                    "robot/"
                )
            ]
            np.testing.assert_allclose(
                shifted.geom_xpos[ids] - baseline.geom_xpos[ids],
                np.tile([12.0, 24.0, 0.0], (len(ids), 1)),
            )
    finally:
        env.close()
