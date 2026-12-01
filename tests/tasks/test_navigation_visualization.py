"""Playback regressions for UniLab 1.6.4 / UniSim 2.9."""

from contextlib import nullcontext
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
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
            "training.play_render_mode=viser",
            "training.play_env_num=9",
        ),
    )
    assert "env.actions.navigation.show_rays=true" in command
    assert "env.actions.navigation.ray_show=true" not in command
    assert "training.play_env_num=9" in command
    assert command[2] == "uniperceptive.scripts.eval_viser"


def test_viser_draws_navigation_overlays_for_the_visible_envs(monkeypatch) -> None:
    from unilab.visualization import viser_playback
    from unisim.backend.base import DebugPrimitive
    from unisim.visualization.debug_primitives import quat_from_z_axis

    from uniperceptive.tasks.navigation.viser_overlays import navigation_viser_overlays

    handles = {}

    def add(name, *args, **kwargs):
        del args
        handles[name] = Mock(**kwargs)
        return handles[name]

    server = SimpleNamespace(
        scene=SimpleNamespace(
            add_icosphere=add, add_line_segments=add, add_point_cloud=add, add_grid=add
        )
    )
    goal = DebugPrimitive(kind="sphere", pos=(3, 2, 0.25), size=(0.08,))
    hit = DebugPrimitive(kind="sphere", pos=(1, 0, 0.8), size=(0.03,))
    segment = DebugPrimitive(
        kind="box",
        pos=(0.5, 0, 0.8),
        size=(0.005, 0.005, 0.5),
        quat=quat_from_z_axis((1, 0, 0)),
    )
    getter = Mock(return_value=[None, [goal], None, [goal, hit, segment]])
    env = SimpleNamespace(get_playback_debug_overlays=lambda: getter)
    create_scenes = Mock(
        side_effect=lambda *args, **kwargs: [
            {"scene": Mock(_position_offset=np.zeros(3), _handles={}), "model": object()}
        ]
    )
    monkeypatch.setattr(viser_playback, "_build_scene_entries", create_scenes)

    with navigation_viser_overlays():
        for mode, offset in (("all", [3, 0, 0]), ("single", [0, 0, 0])):
            entries = viser_playback._build_scene_entries(
                server,
                env,
                mode=mode,
                selected_visible_idx=1,
                visible_env_indices=np.array([1, 3]),
                spacing=6,
            )
            scene = entries[0]["scene"]
            scene.update(object())
            marker = handles["/navigation_debug/env_3/goal"]
            rays = handles["/navigation_debug/env_3/rays"]
            hits = handles["/navigation_debug/env_3/hits"]
            assert marker.visible and rays.visible and hits.visible
            np.testing.assert_allclose(marker.position, np.array(goal.pos) + offset)
            np.testing.assert_allclose(rays.position, offset)
            np.testing.assert_allclose(
                rays.points,
                [[[0, 0, 0.8], [1, 0, 0.8]]],
                atol=1e-6,
            )
            np.testing.assert_allclose(hits.points, [[1, 0, 0.8]])
            if mode == "all":
                assert not handles["/navigation_debug/env_1/rays"].visible
            scene.close()
            for handle in (marker, rays, hits):
                handle.remove.assert_called_once()
            handles.clear()

    assert getter.call_count == 2
    assert viser_playback._build_scene_entries is create_scenes


@pytest.mark.parametrize("mode", ["all", "single"])
def test_viser_centers_the_grid_and_hides_inactive_obstacles(mode) -> None:
    import mujoco
    from unilab.visualization import viser_playback

    from uniperceptive.tasks.navigation.viser_overlays import navigation_viser_overlays

    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <geom type="plane" size="0 0 0.05"/>
            <geom type="sphere" size="0.15" pos="0 0 0.5"/>
            <body mocap="true" name="obstacle" pos="2 0 0.2">
              <geom type="box" size="0.15 0.15 0.2"/>
            </body>
          </worldbody>
        </mujoco>
    """)
    env = SimpleNamespace(
        get_playback_model=lambda _: model,
        get_physics_state_layout=lambda: SimpleNamespace(nq=0, nv=0, nmocap=1),
        play_capabilities=SimpleNamespace(supports_mocap_playback=False),
        get_playback_debug_overlays=lambda: None,
    )
    handles = {}

    def add(name, **kwargs):
        handles[name] = Mock(**kwargs)
        return handles[name]

    server = SimpleNamespace(
        atomic=nullcontext,
        scene=Mock(add_grid=add, add_batched_meshes_simple=add, add_icosphere=add, add_box=add),
    )
    with navigation_viser_overlays():
        (entry,) = viser_playback._build_scene_entries(
            server,
            env,
            mode=mode,
            selected_visible_idx=8,
            visible_env_indices=np.arange(9),
            spacing=6,
        )

        ground = handles["/navigation/ground"]
        assert ground.width == ground.height == 24
        assert ground.shadow_opacity == 0 and ground.plane_opacity == 1
        if mode == "all":
            for index, data in enumerate(entry["data"]):
                data.mocap_pos[0, 2] = -10 if index % 2 else 0.2
                mujoco.mj_forward(model, data)
            entry["scene"].update(entry["data"])
            robot_positions = handles["/mujoco/batch/geom/1"].batched_positions
            np.testing.assert_allclose(
                robot_positions[:, :2], [(x, y) for x in (-6, 0, 6) for y in (-6, 0, 6)]
            )
            np.testing.assert_array_equal(
                handles["/mujoco/batch/geom/2"].batched_scales,
                np.arange(9) % 2 == 0,
            )
            handles["/mujoco/batch/ground"].remove.assert_called_once()
        else:
            data = entry["data"]
            data.mocap_pos[0, 2] = -10
            mujoco.mj_forward(model, data)
            entry["scene"].update(data)
            assert handles["/mujoco/single/geom/1"].position == (0, 0, 0.5)
            assert not handles["/mujoco/single/geom/2"].visible
            handles["/mujoco/single/geom/0"].remove.assert_called_once()
        entry["scene"].close()
        ground.remove.assert_called_once()


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_playback_spacing_reaches_the_renderer(backend: str) -> None:
    cfg = OmegaConf.merge(
        OmegaConf.load(TASK_CONFIG / "base.yaml"),
        OmegaConf.load(TASK_CONFIG / f"{backend}.yaml"),
    )
    assert cfg.training.play_env_num == 1
    assert cfg.training.render_spacing == 12.0


@pytest.mark.parametrize("backend", ["mujoco", "mjwarp"])
def test_navigation_skips_post_training_playback(backend: str) -> None:
    from unilab.training.run import should_run_playback

    with initialize_config_dir(
        config_dir=str(files("unilab") / "conf" / "ppo"), version_base="1.3"
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                f"hydra.searchpath=[file://{TASK_CONFIG.parent.parent}]",
                f"task=g1_navigation_raycast_unitree/{backend}",
            ],
        )
    options = {
        "no_play": cfg.training.no_play,
        "play_render_mode": cfg.training.play_render_mode,
    }
    assert not should_run_playback(play_only=False, **options)
    assert should_run_playback(play_only=True, **options)
    if backend == "mjwarp":
        assert cfg.training.play_render_mode == "record"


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
