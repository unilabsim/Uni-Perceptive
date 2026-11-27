"""unisim ray_scene 的 mesh 数据读取补丁（mujoco 3.11 适配）。

背景：mujoco 3.11 编译多 mesh 模型时做跨 mesh 顶点焊接，`mesh_face` 的
索引空间与 `mesh_vert` 的段边界（vertadr/vertnum）不再对齐，且与声明顺序
相关（最小复现：两个不同 STL 即触发，faces max 随声明序变化）。unisim
`ray_scene.ray_collision_from_mujoco_model` 按旧布局（faces < 段内
vertnum）读取，多 mesh 地形场景必然越界。导航任务的射线目标全是
capsule/plane，未暴露此问题；shadowing 是首个 mesh 地形任务。

修复：包一层模型代理——已注册源文件（terrain/robot 的 STL）的 mesh 数据
改从磁盘源文件读取（源文件层面的顶点/面天然自洽），其余数组透传。这保持
unisim 的其余逻辑不变；正确修法应进 unisim 上游（按 mujoco 3.11 的 mesh
编译语义重写读取，沿 unisim#536 先例提 PR）。
"""

from __future__ import annotations

import os
import re
import threading

import numpy as np

_MESH_SOURCE_FILES: dict[str, str] = {}
_REBUILD_LOG: list = []
"""mesh 名 → 源 mesh 文件绝对路径（terrain/robot XML 解析而来）。"""

_LOCK = threading.Lock()
_PATCHED = False


def register_mesh_sources_from_xml(xml_path: str, entity_prefix: str = "") -> int:
    """解析 MJCF 的 <mesh name file> 声明，登记源文件绝对路径。

    ``entity_prefix``：编译后 mesh 的模型名带实体前缀（如 ``robot/``、
    ``motion_matched_terrain/``），注册 key 需与之对齐。
    """
    import xml.etree.ElementTree as ET

    xml_path = os.path.abspath(xml_path)
    base = os.path.dirname(xml_path)
    # MJCF 的 mesh file 相对 compiler@meshdir（默认 XML 目录）
    meshdir = ""
    for _, elem in ET.iterparse(xml_path, events=("start",)):
        if elem.tag == "compiler" and elem.get("meshdir"):
            meshdir = elem.get("meshdir")
            break
    count = 0
    for _, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag == "mesh" and elem.get("name") and elem.get("file"):
            path = os.path.abspath(os.path.join(base, meshdir, elem.get("file")))
            if os.path.exists(path):
                with _LOCK:
                    _MESH_SOURCE_FILES[entity_prefix + elem.get("name")] = path
                count += 1
    return count


def _load_stl_arrays(path: str) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    mesh = trimesh.load(path, process=False)
    return (
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int32).reshape(-1),
    )


def _align_transform(source: np.ndarray, target_subset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """求刚体 T=(R,t)：T(source) 的最近邻应落在 target_subset 上（ICP，2 轮）。

    mujoco 3.11 编译时对 mesh 顶点施加 mesh_pos/mesh_quat 刚体变换并把顶点
    焊接进全局池；编译段顶点是 T(STL 顶点) 的子集。用 ICP 恢复 T 后，服务
    T(全部 STL 顶点) + STL 原始 faces（自洽且与 geom pose 的补偿一致）。
    """
    from scipy.spatial import cKDTree

    src = np.asarray(source, dtype=np.float64)
    tgt = np.asarray(target_subset, dtype=np.float64)
    tree = cKDTree(tgt)
    _, idx = tree.query(src, k=1)
    R = np.eye(3)
    t = np.zeros(3)
    for _ in range(3):
        moved = src @ R.T + t
        _, idx = tree.query(moved, k=1)
        pairs_src = moved
        pairs_tgt = tgt[idx]
        mu_s, mu_t = pairs_src.mean(0), pairs_tgt.mean(0)
        H = (pairs_src - mu_s).T @ (pairs_tgt - mu_t)
        U, _, Vt = np.linalg.svd(H)
        D = np.eye(3)
        D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
        R_new = Vt.T @ D @ U.T
        t_new = mu_t - R_new @ mu_s
        if np.allclose(R_new, R, atol=1e-10) and np.allclose(t_new, t, atol=1e-10):
            R, t = R_new, t_new
            break
        R, t = R_new, t_new
    return R, t


class _MeshModelProxy:
    """对 ray_scene 暴露修正后的 mesh_* 数组；其余属性透传原模型。"""

    def __init__(self, model) -> None:
        self._model = model
        self._cache: dict[str, np.ndarray] | None = None

    def _rebuild(self) -> dict[str, np.ndarray]:
        if self._cache is not None:
            return self._cache
        model = self._model
        verts_out, faces_out = [], []
        vertadr, vertnum, faceadr, facenum = [], [], [], []
        cursor_v = cursor_f = 0
        for mid in range(model.nmesh):
            name = _mesh_name(model, mid)
            source = _MESH_SOURCE_FILES.get(name)
            va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            fa, fn = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
            compiled_faces = np.asarray(model.mesh_face[fa : fa + fn * 3], dtype=np.int32).reshape(-1)
            _REBUILD_LOG.append((name, bool(source), n_v if False else 0, source))
            if source:
                # 有源 mesh 无条件服务 STL 数据（ICP 对齐 + 磁盘缓存 T）：
                # mujoco 3.11 的编译 faces 索引空间随全局焊接池变化，编译数组
                # 不再段内自洽——以源文件的顶点/面为准。
                import hashlib

                stl_verts, faces = _load_stl_arrays(source)
                stat = os.stat(source)
                cache_key = hashlib.sha1(
                    f"{name}|{source}|{stat.st_size}|{stat.st_mtime_ns}|{vn}".encode()
                ).hexdigest()[:16]
                cache_file = os.path.join(
                    os.path.dirname(source), f".transform_cache/{name}.{cache_key}.npz"
                )
                if os.path.exists(cache_file):
                    data = np.load(cache_file)
                    R, t = data["R"], data["t"]
                else:
                    compiled = np.asarray(model.mesh_vert[va : va + vn], dtype=np.float64)
                    R, t = _align_transform(stl_verts, compiled)
                    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
                    np.savez(cache_file, R=R, t=t)
                verts = (stl_verts @ R.T + t).astype(np.float32)
                n_v, n_f = len(verts), len(faces) // 3
                _REBUILD_LOG[-1] = (name, True, n_v, int(faces.max()) if len(faces) else -1)
            else:
                va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
                fa, fn = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
                verts = np.asarray(model.mesh_vert[va : va + vn], dtype=np.float32)
                # 无源 mesh（不应出现）：过滤越界面兜底，保证代理永不产生
                # 越界索引；一次性告警。
                valid = compiled_faces < vn
                if not bool(valid.all()):
                    if not getattr(self, "_warned_invalid_faces", False):
                        self._warned_invalid_faces = True
                        print(f"[mujoco_mesh_patch] mesh {name!r} 有 {int((~valid).sum())} 个越界索引被过滤")
                    faces = compiled_faces[valid]
                n_v, n_f = vn, len(faces) // 3
                _REBUILD_LOG[-1] = (name, False, n_v, int(faces.max()) if len(faces) else -1)
            vertadr.append(cursor_v)
            vertnum.append(n_v)
            faceadr.append(cursor_f)
            facenum.append(n_f)
            verts_out.append(verts)
            faces_out.append(faces)
            cursor_v += n_v
            cursor_f += n_f
        self._cache = {
            "mesh_vert": np.concatenate(verts_out, axis=0) if verts_out else np.zeros((0, 3), np.float32),
            "mesh_face": np.concatenate(faces_out, axis=0) if faces_out else np.zeros((0,), np.int32),
            "mesh_vertadr": np.asarray(vertadr, dtype=np.int32),
            "mesh_vertnum": np.asarray(vertnum, dtype=np.int32),
            "mesh_faceadr": np.asarray(faceadr, dtype=np.int32),
            "mesh_facenum": np.asarray(facenum, dtype=np.int32),
        }
        return self._cache

    def __getattr__(self, name: str):
        if name in {
            "mesh_vert", "mesh_face", "mesh_vertadr", "mesh_vertnum",
            "mesh_faceadr", "mesh_facenum",
        }:
            return self._rebuild()[name]
        return getattr(self._model, name)


def _mesh_name(model, mid: int) -> str:
    try:
        import mujoco

        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid)
    except Exception:
        name = None
    return name or ""


def apply_patch() -> None:
    """给 unisim ray_scene 换上代理读取（幂等）。"""
    global _PATCHED
    if _PATCHED:
        return
    from unisim.backend import ray_scene

    original = ray_scene.ray_collision_from_mujoco_model

    def patched(model, *args, **kwargs):
        proxy = _MeshModelProxy(model)
        try:
            return original(proxy, *args, **kwargs)
        except (IndexError, ValueError) as exc:
            # 修正读取仍失败：记录代理构建的异常根因后回退原实现
            import traceback

            print(f"[mujoco_mesh_patch] 代理读取失败，回退原始实现: {exc}")
            traceback.print_exc(limit=8)
            return original(model, *args, **kwargs)

    ray_scene.ray_collision_from_mujoco_model = patched
    # backend.mujoco.backend 用 from-import 直接绑定了原函数——同步替换
    try:
        from unisim.backend.mujoco import backend as _mujoco_backend

        if getattr(_mujoco_backend.ray_collision_from_mujoco_model, "_shadowing_patched", None) is None:
            patched._shadowing_patched = True
            _mujoco_backend.ray_collision_from_mujoco_model = patched
    except ImportError:
        pass
    patched._shadowing_patched = True
    _PATCHED = True


__all__ = ["apply_patch", "register_mesh_sources_from_xml"]