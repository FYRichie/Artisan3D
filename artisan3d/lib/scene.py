"""The run's meshes where they stand now: each object's mesh at its row's transform, each room
part as its own mesh, and each view's observed points. Read from disk on every call.

    objects(ids=None)          -> {instance_id: (V world (n, 3), F (m, 3))}
    room_parts()               -> {part_id: (V, F, kind)}
    mask_cloud(row)            -> (n, 3) world points under the row's masks, at each view's depth
    input_cloud(stride=4)      -> (n, 3) world points of every view's depth (the input points)

Face arrays are returned READ-ONLY, so `distance.faces_tensor` keeps one device copy per mesh.
"""
from __future__ import annotations

import os

import numpy as np

from artisan3d.lib import run

_MESH: dict = {}


def load_mesh(path: str):
    """(V, F) of a mesh file in its own coordinates, cached per file version, read-only."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
    if key not in _MESH:
        import trimesh
        m = trimesh.load(path, force="mesh", process=False)
        V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
        V.setflags(write=False)
        F.setflags(write=False)
        _MESH[key] = (V, F)
    return _MESH[key]


def pose(row: dict) -> np.ndarray | None:
    t = row.get("transform")
    a = None if t is None else np.asarray(t, float).reshape(-1)
    return a.reshape(4, 4) if a is not None and a.size == 16 else None


def world(row: dict):
    """(V world, F) of one row's mesh at its transform."""
    V, F = load_mesh(row["mesh_path"])
    T = pose(row)
    return V @ T[:3, :3].T + T[:3, 3], F


def objects(ids=None) -> dict:
    out = {}
    for r in run.instances():
        if ids is not None and r.get("instance_id") not in ids:
            continue
        if r.get("mesh_path") and os.path.exists(r["mesh_path"]) and pose(r) is not None:
            out[r["instance_id"]] = world(r)
    return out


def room_parts() -> dict:
    room = run.path("room")
    if not os.path.exists(room):
        return {}
    V, F = load_mesh(room)
    out = {}
    for p in run.parts():
        idx = np.asarray([i for i in p.get("faces") or [] if 0 <= i < len(F)], np.int64)
        if not len(idx):
            continue
        vid, inv = np.unique(F[idx].reshape(-1), return_inverse=True)
        f = inv.reshape(-1, 3).astype(np.int64)
        f.setflags(write=False)
        out[p["part_id"]] = (V[vid], f, p.get("kind", ""))
    return out


def _unproject(pose_: dict, mask: np.ndarray | None, stride: int = 1) -> np.ndarray:
    from artisan3d.forkable.shared import cross_view_ref as cvr
    d = cvr.load_depth(pose_["depth_path"])
    H, W = d.shape
    m = np.ones_like(d, bool) if mask is None else mask
    if stride > 1:
        keep = np.zeros_like(m)
        keep[::stride, ::stride] = True
        m = m & keep
    return cvr.unproject(m, d, cvr.intrinsics(pose_, H, W), cvr.c2w(pose_))


def mask_cloud(row: dict) -> np.ndarray:
    from artisan3d.forkable.shared import cross_view_ref as cvr
    views = run.views()
    pts = []
    for m in row.get("masks") or []:
        vi, mp = int(m.get("view_idx", -1)), m.get("mask_path", "")
        if 0 <= vi < len(views) and mp and os.path.exists(mp):
            pts.append(_unproject(views[vi], cvr.load_mask(mp)))
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def input_cloud(stride: int = 4) -> np.ndarray:
    pts = [_unproject(v, None, stride) for v in run.views() if v.get("depth_path")]
    return np.concatenate(pts) if pts else np.zeros((0, 3))
