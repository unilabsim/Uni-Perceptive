"""Render the motion-matched reference replay on the shadowing terrain.

报告用可视化：按 InstinctMJ supermimic 分支的 play 语义，把数据集的每个
地形各生成一行场景，参考动作以 ghost 机器人（半透明参考体）回放——与
InstinctMJ 的 ``robot_reference`` 一致（无碰撞、按 ``visualizing_robot_offset``
放置）。输出离屏渲染的 PNG 帧（可拼报告）或 mp4。

用法::

    python src/uniperceptive/scripts/render_reference_play.py \
        --terrain 2 --motion 50cm_kneeClimbStep/kneelClimbStep1-x-0.1-ziwen-retargeted.npz \
        --frames 120 --stride 4 --out /tmp/ref_play

不依赖 unilab runtime（纯 mujoco），适合迁移验证阶段的快速目视检查。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
_ASSETS = os.path.join(_REPO, "src/uniperceptive/assets")
_ROBOT_XML = os.path.join(_ASSETS, "robots/g1/shadowing_popsicle/g1.xml")
_DATASET = os.path.join(_ASSETS, "motions/20251116_50cm_kneeClimbStep1")

TERRAIN_SIZE = (30.0, 16.0)


def build_scene(terrain_rows: list[int]) -> "tuple[mujoco.MjModel, dict]":
    """按 play 布局组装场景：每个数据集地形单独一行（对齐 InstinctMJ play 补丁）。"""
    import mujoco
    import yaml

    with open(os.path.join(_DATASET, "metadata.yaml")) as f:
        metadata = yaml.safe_load(f)
    terrains = metadata["terrains"]

    xml = ['<mujoco model="shadowing reference play">']
    # include 的 meshdir 相对主文件解析——主文件在 /tmp，需绝对覆盖
    robot_dir = os.path.dirname(_ROBOT_XML)
    xml.append(f'  <compiler meshdir="{robot_dir}/meshes" angle="radian" autolimits="true"/>')
    xml.append(f'  <include file="{_ROBOT_XML}"/>')  # 主机器人（跟随者占位）
    asset_lines: list[str] = []
    body_lines: list[str] = []
    origins: dict[int, tuple[float, float, float]] = {}
    seen: set[int] = set()
    for row, terrain_id in enumerate(terrain_rows):
        entry = terrains[terrain_id]
        stl = os.path.join(_DATASET, entry["terrain_file"])
        import trimesh

        mesh = trimesh.load(stl, process=False)
        mesh.merge_vertices(digits_vertex=4)
        stem = f"play_visual_{terrain_id}"
        out = os.path.join(_DATASET, entry["terrain_file"].replace(".stl", "_welded.stl"))
        if not os.path.exists(out):
            mesh.export(out)
        if terrain_id not in seen:
            seen.add(terrain_id)
            asset_lines.append(f'  <mesh name="{stem}" file="{out}"/>')
        body_pos = (row * TERRAIN_SIZE[0], 0.0, 0.0)
        body_lines.append(f'  <body name="terrain_row{row}" pos="{body_pos[0]} 0 0">')
        body_lines.append(
            f'    <geom name="{stem}" type="mesh" mesh="{stem}" group="2" contype="0" conaffinity="0"/>'
        )
        body_lines.append("  </body>")
        origins[terrain_id] = (body_pos[0] + TERRAIN_SIZE[0] / 2, TERRAIN_SIZE[1] / 2, 0.0)
    xml.append("  <asset>")
    xml.extend(asset_lines)
    xml.append("  </asset>")
    xml.append("  <worldbody>")
    xml.extend(body_lines)
    xml.append("  </worldbody>")
    xml.append("</mujoco>")
    scene_xml = os.path.join(os.path.dirname(_ROBOT_XML), "play_scene.xml")
    with open(scene_xml, "w") as f:
        f.write("\n".join(xml))
    model = mujoco.MjModel.from_xml_path(scene_xml)
    return model, {"origins": origins, "terrains": terrains}


def load_motion(rel_path: str) -> dict:
    import numpy as np

    data = np.load(os.path.join(_DATASET, rel_path), allow_pickle=True)
    return {
        "framerate": float(data["framerate"]),
        "joint_pos": data["joint_pos"],
        "base_pos_w": data["base_pos_w"],
        "base_quat_w": data["base_quat_w"],
        "joint_names": [str(n) for n in data["joint_names"]],
    }


def main() -> None:
    import mujoco

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain", type=int, default=2, help="metadata.yaml 的 terrain_id")
    parser.add_argument("--motion", type=str, default=None, help="motion 文件相对路径（默认取该地形的第一个）")
    parser.add_argument("--frames", type=int, default=120, help="渲染帧数")
    parser.add_argument("--stride", type=int, default=4, help="动作帧步长（渲染间隔）")
    parser.add_argument("--out", type=str, default="/tmp/ref_play", help="输出目录")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()

    import yaml

    with open(os.path.join(_DATASET, "metadata.yaml")) as f:
        metadata = yaml.safe_load(f)
    motion_rel = args.motion
    if motion_rel is None:
        match = next(
            (e["motion_file"] for e in metadata["motion_files"] if int(e["terrain_id"]) == args.terrain),
            None,
        )
        if match is None:
            raise SystemExit(f"terrain {args.terrain} 没有配对动作")
        motion_rel = match

    model, meta = build_scene([args.terrain])
    data = mujoco.MjData(model)
    motion = load_motion(motion_rel)
    origin = meta["origins"][args.terrain]
    framerate = motion["framerate"]
    stride_s = args.stride / framerate

    # 参考体的关节名对齐（npz 的 joint_names 即 popsicle 顺序）
    qpos_adr = {}
    for i, name in enumerate(motion["joint_names"]):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            qpos_adr[model.jnt_qposadr[jid]] = i

    os.makedirs(args.out, exist_ok=True)
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)

    # ghost 用独立 data 实例（同一模型第二实例由 mujoco 不支持——用主实例渲染，
    # ghost 姿态直接写进主实例：报告阶段只回放参考，不需要同时渲染跟随者）
    t_frame = 0
    for f_idx in range(args.frames):
        src = min(f_idx * args.stride, motion["joint_pos"].shape[0] - 1)
        data.qpos[:] = 0.0
        data.qpos[0:3] = motion["base_pos_w"][src] + np.array(origin)
        data.qpos[3:7] = motion["base_quat_w"][src]
        for adr, i in qpos_adr.items():
            data.qpos[adr] = motion["joint_pos"][src, i]
        mujoco.mj_forward(model, data)

        # 相机跟踪躯干（对齐 InstinctMJ play 的躯干跟踪改动）
        torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        torso = data.xpos[torso_id]
        cam = mujoco.MjvCamera()
        cam.lookat[:] = torso
        cam.distance = 3.0
        cam.azimuth = 130.0
        cam.elevation = -15.0
        renderer.update_scene(data, camera=cam)
        out_path = os.path.join(args.out, f"frame_{t_frame:04d}.png")
        renderer.render()
        from PIL import Image

        # renderer.render() 返回 ndarray
        frame = renderer.render()
        Image.fromarray(frame).save(out_path)
        t_frame += 1
        _ = stride_s
    print(f"已渲染 {t_frame} 帧 → {args.out}")
    print(f"ffmpeg 拼视频: ffmpeg -framerate 25 -i {args.out}/frame_%04d.png -c:v libx264 -pix_fmt yuv420p ref_play.mp4")


if __name__ == "__main__":
    main()