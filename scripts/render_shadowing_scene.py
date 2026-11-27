"""Shadowing 场景 + 参考动作的可视化渲染（报告用）。

产出（docs/experiments/assets/shadowing_preview/）：
- terrain_grid_top.png   3×3 地形网格俯视全景
- cell<id>_ref_<k>.png   指定 terrain 上、参考动作第 k 帧摆位下的侧视渲染
  （机器人 qpos 直接摆参考动作的姿态，验证 reference↔terrain 对齐）

用法：
    MUJOCO_GL=egl .venv/bin/python scripts/render_shadowing_scene.py
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BASE = os.path.join(ROOT, "src/uniperceptive/assets")
TERRAIN_DIR = os.path.join(BASE, "terrains/motion_matched_kneeClimbStep1")
ROBOT_XML = os.path.join(BASE, "robots/g1/shadowing_popsicle/g1.xml")
TERRAIN_XML = os.path.join(TERRAIN_DIR, "motion_matched_terrain.xml")
OUT_DIR = os.path.join(ROOT, "docs/experiments/assets/shadowing_preview")

# 9 格布局（与 env 装配一致）
LAYOUT = [[0, 1, 2], [3, 4, 5], [0, 3, 5]]
CELL = (30.0, 16.0)
ORIGIN = (15.0, 8.0, 0.0)  # InstinctMJ: spawn origin = size/2, size/2, -border_height

# 演示动作：terrain 2（50cm 台阶）上的膝行上台阶
DEMO_TERRAIN_ID = 2
DEMO_NPZ = os.path.join(
    BASE, "motions/20251116_50cm_kneeClimbStep1/50cm_kneeClimbStep/kneelClimbStep1-x-0.1-ziwen-retargeted.npz"
)
DEMO_FRAMES = [0, 160, 320, 480, 640, 800]


def build_scene_model():
    """MjSpec 组合（各文件自己的 meshdir 由 mujoco 按文件位置解析）。"""
    import mujoco

    robot_spec = mujoco.MjSpec.from_file(ROBOT_XML)
    terrain_spec = mujoco.MjSpec.from_file(TERRAIN_XML)
    frame = robot_spec.worldbody.add_frame(pos=[0.0, 0.0, 0.0])
    robot_spec.attach(terrain_spec, frame=frame)
    robot_spec.visual.global_.offwidth = 1600
    robot_spec.visual.global_.offheight = 900
    return robot_spec.compile()


def cell_origin(row: int, col: int) -> tuple[float, float, float]:
    return (row * CELL[0] + ORIGIN[0], col * CELL[1] + ORIGIN[1], ORIGIN[2])


def find_cell(terrain_id: int) -> tuple[int, int]:
    for row, cols in enumerate(LAYOUT):
        for col, tid in enumerate(cols):
            if tid == terrain_id:
                return row, col
    raise KeyError(terrain_id)


def _save_png(rgb: "np.ndarray", path: str) -> None:
    from PIL import Image

    Image.fromarray(np.ascontiguousarray(rgb)).save(path)


def main() -> None:
    import mujoco

    os.makedirs(OUT_DIR, exist_ok=True)
    model = build_scene_model()
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=1280)

    # ---- 1) 全局俯视 ----
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [45.0, 24.0, 0.5]
    cam.distance = 95.0
    cam.azimuth = -90.0
    cam.elevation = -88.0
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=cam)
    top_path = os.path.join(OUT_DIR, "terrain_grid_top.png")
    _save_png(renderer.render(), top_path)
    print("已输出:", top_path)

    # ---- 2) 参考动作摆位渲染 ----
    demo = np.load(DEMO_NPZ)
    base_pos = demo["base_pos_w"]
    base_quat = demo["base_quat_w"]  # wxyz
    joint_pos = demo["joint_pos"]
    row, col = find_cell(DEMO_TERRAIN_ID)
    ox, oy, oz = cell_origin(row, col)

    # qpos 布局: free joint (7) + 29 关节（popsicle 关节序 = 动作关节序）
    nq_joints = model.nq - 7
    assert nq_joints == joint_pos.shape[1], f"关节维不匹配: {nq_joints} vs {joint_pos.shape[1]}"

    # 侧视相机：看向该 cell 的动作区域
    cam.lookat[:] = [ox, oy + 1.0, 0.8]
    cam.distance = 6.0
    cam.azimuth = -90.0
    cam.elevation = -12.0

    for k, frame in enumerate(DEMO_FRAMES):
        data.qpos[:] = 0.0
        data.qpos[0:3] = [ox + base_pos[frame, 0], oy + base_pos[frame, 1], oz + base_pos[frame, 2]]
        data.qpos[3:7] = base_quat[frame]
        data.qpos[7:] = joint_pos[frame]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        path = os.path.join(OUT_DIR, f"cell_t{DEMO_TERRAIN_ID}_ref_{k:02d}_f{frame}.png")
        _save_png(renderer.render(), path)
        print("已输出:", path)

    print("完成。输出目录:", OUT_DIR)


if __name__ == "__main__":
    sys.exit(main())