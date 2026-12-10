"""A texture unit on disk: what every texture tool reads and writes, and what `load_run` loads.

A UNIT is an object (its instance_id) or a room part (its part_id). Its directory
`texture/<unit>/` holds:

    albedo.png        RGB, sRGB, reflectance only
    roughness.png     L (0 = mirror, 255 = fully rough)
    metallic.png      L
    normal.png        RGB, tangent space (+R along u, +G along v; flat = 128,128,255)
    transparency.png  L, objects only — the transmission weight, never alpha
    the mesh the maps are on, with its UVs, in PREPARED coordinates:
        object      textured.glb
        room part   prepared.npz {vertices, faces, uv}
    built_on.json     {mesh_path, mesh_sig}: the mesh file the maps were made for (completeness
                      re-opens the unit when that file changes)

PREPARED coordinates: prepared = (v - centre) * 0.99999 / extent over the unit's own box — an
object's canonical mesh, a room part's faces of room.obj in world space. UVs are Blender's
convention (origin bottom-left, v up): texel row = (1 - v) * H.

    kind(uid)                   -> "object" | "surface"
    unit_dir(uid)               -> texture/<uid>
    source_mesh(uid)            -> (V, F, to_world 4x4): the mesh the unit is made on, in its own
                                   frame (object: canonical, part: world), and its pose
    prepare(V)                  -> (Vp, centre, extent)
    write_mesh(uid, Vp, F, UV)  the unit's UV mesh (textured.glb | prepared.npz) + built_on.json
    read_mesh(uid)              -> (Vp, F, UV) or None
    world_mesh(uid)             -> (V world, F, UV) or None: the UV mesh where the cameras see it
    write_maps(uid, {name: array}) / read_maps(uid) -> {name: float array 0..1}
    uv_raster(uid, res)         -> {face, bary, world, mask}: per texel of the atlas, which face,
                                   where on it, and the world point
    view_raster(uid, view)      -> {face, uv, depth, mask}: per pixel of input view `view`, the
                                   unit's face, UV and planar depth where it is the frontmost
                                   surface of the scene
"""
from __future__ import annotations

import json
import os

import numpy as np

from artisan3d.lib import run

MAPS = {"object": ("albedo", "roughness", "metallic", "transparency", "normal"),
        "surface": ("albedo", "roughness", "metallic", "normal")}
GRAY = ("roughness", "metallic", "transparency")
FLAT_NORMAL = (128, 128, 255)
GLB, NPZ, BUILT_ON = "textured.glb", "prepared.npz", "built_on.json"
SCALE = 0.99999


def kind(uid: str) -> str:
    if any(r.get("instance_id") == uid for r in run.instances()):
        return "object"
    if any(p.get("part_id") == uid for p in run.parts()):
        return "surface"
    raise KeyError(f"{uid!r} is neither an object (instances.json) nor a room part (parts.json)")


def unit_dir(uid: str) -> str:
    return run.path("texture", uid)


def _row(uid: str) -> dict:
    return next(r for r in run.instances() if r.get("instance_id") == uid)


def source_path(uid: str) -> str:
    """The file the unit's maps are made for: an object's mesh_path, a part's room.obj."""
    return _row(uid)["mesh_path"] if kind(uid) == "object" else run.path("room")


def source_mesh(uid: str):
    """(V, F, to_world): the unit's mesh in its own frame and the 4x4 that puts it in the room."""
    from artisan3d.lib import scene
    if kind(uid) == "object":
        r = _row(uid)
        V, F = scene.load_mesh(r["mesh_path"])
        T = scene.pose(r)
        return np.asarray(V, float), np.asarray(F, np.int64), (np.eye(4) if T is None else T)
    V, F, _ = scene.room_parts()[uid]
    return np.asarray(V, float), np.asarray(F, np.int64), np.eye(4)


def prepare(V: np.ndarray):
    lo, hi = V.min(0), V.max(0)
    centre, extent = (lo + hi) / 2.0, float((hi - lo).max())
    return (V - centre) * (SCALE / max(extent, 1e-12)), centre, extent


def prepared_to_world(uid: str) -> np.ndarray:
    """4x4: prepared coordinates -> world, from the unit's source mesh as it is on disk now."""
    V, _, T = source_mesh(uid)
    _, centre, extent = prepare(V)
    P = np.eye(4)
    P[:3, :3] *= extent / SCALE
    P[:3, 3] = centre
    return T @ P


def write_mesh(uid: str, Vp: np.ndarray, F: np.ndarray, UV: np.ndarray) -> str:
    """Write the unit's UV mesh (prepared coordinates) and stamp built_on.json with its source."""
    import trimesh
    d = unit_dir(uid)
    os.makedirs(d, exist_ok=True)
    if kind(uid) == "object":
        m = trimesh.Trimesh(np.asarray(Vp, float), np.asarray(F, np.int64), process=False,
                            visual=trimesh.visual.TextureVisuals(uv=np.asarray(UV, float)))
        out = os.path.join(d, GLB)
        m.export(out)
    else:
        out = os.path.join(d, NPZ)
        np.savez(out, vertices=np.asarray(Vp, float), faces=np.asarray(F, np.int64),
                 uv=np.asarray(UV, float))
    src = source_path(uid)
    run.write_json(os.path.join(d, BUILT_ON), {"mesh_path": os.path.abspath(src), "mesh_sig": run.file_sig(src)})
    return out


def read_mesh(uid: str):
    d = unit_dir(uid)
    if kind(uid) == "object":
        p = os.path.join(d, GLB)
        if not os.path.exists(p):
            return None
        from artisan3d.tools.shared.load_run import read_glb
        return read_glb(p)
    p = os.path.join(d, NPZ)
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return np.asarray(z["vertices"], float), np.asarray(z["faces"], np.int64), np.asarray(z["uv"], float)


def world_mesh(uid: str):
    got = read_mesh(uid)
    if got is None:
        return None
    Vp, F, UV = got
    M = prepared_to_world(uid)
    return Vp @ M[:3, :3].T + M[:3, 3], F, UV


def write_maps(uid: str, arrays: dict) -> dict:
    """Write maps (float 0..1 or uint8; HxW for the gray maps, HxWx3 for albedo and normal)."""
    from PIL import Image
    d = unit_dir(uid)
    os.makedirs(d, exist_ok=True)
    out = {}
    for name, a in arrays.items():
        a = np.asarray(a)
        if a.dtype != np.uint8:
            a = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        if name in GRAY and a.ndim == 3:
            a = a[..., 0]
        out[name] = os.path.join(d, f"{name}.png")
        Image.fromarray(a).save(out[name])
    return out


def read_maps(uid: str, names=None) -> dict:
    from PIL import Image
    d, out = unit_dir(uid), {}
    for name in names or MAPS[kind(uid)]:
        p = os.path.join(d, f"{name}.png")
        if os.path.exists(p):
            im = Image.open(p)
            out[name] = np.asarray(im.convert("L" if name in GRAY else "RGB"), np.float32) / 255.0
    return out


def _rast_uv(F, UV, res):
    import nvdiffrast.torch as dr
    import torch
    dev = torch.device("cuda")
    H, W = (res, res) if np.isscalar(res) else res
    uv = torch.tensor(UV, dtype=torch.float32, device=dev)
    clip = torch.stack([uv[:, 0] * 2 - 1, uv[:, 1] * 2 - 1, torch.zeros_like(uv[:, 0]),
                        torch.ones_like(uv[:, 0])], -1)[None].contiguous()
    tri = torch.tensor(F, dtype=torch.int32, device=dev)
    rast, _ = dr.rasterize(dr.RasterizeCudaContext(device=dev), clip, tri, resolution=[H, W])
    return torch.flip(rast[0], [0]).cpu().numpy()           # row 0 = v 1 (top of the image)


def uv_raster(uid: str, res=1024) -> dict:
    """Per texel of the unit's atlas: face (-1 off the atlas), barycentrics, world point."""
    got = world_mesh(uid)
    if got is None:
        raise FileNotFoundError(f"{uid} has no UV mesh yet ({unit_dir(uid)})")
    V, F, UV = got
    r = _rast_uv(F, UV, res)
    face = r[..., 3].astype(np.int64) - 1
    mask = face >= 0
    b = np.stack([r[..., 0], r[..., 1], 1 - r[..., 0] - r[..., 1]], -1)
    f = np.clip(face, 0, None)
    world = (b[..., :1] * V[F[f, 0]] + b[..., 1:2] * V[F[f, 1]] + b[..., 2:] * V[F[f, 2]])
    world[~mask] = np.nan
    return {"face": face, "bary": b, "world": world, "mask": mask}


def view_raster(uid: str, view: int, tol_m: float = 0.02) -> dict:
    """Per pixel of input view `view`: the unit's face (-1 where it is not seen) and UV, where the
    unit is within `tol_m` of the frontmost surface of the whole scene on disk (the room parts and
    every posed object, rasterized: `verification/quality/geometry.py`)."""
    import nvdiffrast.torch as dr
    import torch

    from artisan3d.forkable.shared import cross_view_ref as cvr
    from artisan3d.verification.quality import geometry

    got = world_mesh(uid)
    if got is None:
        raise FileNotFoundError(f"{uid} has no UV mesh yet ({unit_dir(uid)})")
    V, F, UV = got
    p = run.views()[view]
    W, H = int(p["width"]), int(p["height"])
    K = cvr.intrinsics(p, H, W)
    dev = torch.device("cuda")
    w2c = np.linalg.inv(cvr.c2w(p))
    c = np.c_[V, np.ones(len(V))] @ w2c.T
    x, y, z = c[:, 0], c[:, 1], c[:, 2]
    w = -z
    n, f_ = geometry.NEAR, geometry.FAR
    clip = np.stack([2 * (K[0, 0] * x + K[0, 2] * w) / W - w, 2 * (-K[1, 1] * y + K[1, 2] * w) / H - w,
                     -(f_ + n) / (f_ - n) * z - 2 * f_ * n / (f_ - n), w], -1)
    tri = torch.tensor(F, dtype=torch.int32, device=dev)
    rast, _ = dr.rasterize(dr.RasterizeCudaContext(device=dev),
                           torch.tensor(clip, dtype=torch.float32, device=dev)[None].contiguous(), tri,
                           resolution=[H, W])
    attr = torch.tensor(np.c_[UV, w], dtype=torch.float32, device=dev)[None].contiguous()
    out, _ = dr.interpolate(attr, rast, tri)
    out, face = out[0].cpu().numpy(), rast[0, ..., 3].cpu().numpy().astype(np.int64) - 1
    _, scene_d, _ = next(geometry.rasterize([view]))
    mask = (face >= 0) & np.isfinite(scene_d) & (out[..., 2] <= scene_d + tol_m)
    face[~mask] = -1
    return {"face": face, "uv": out[..., :2], "depth": out[..., 2], "mask": mask}
