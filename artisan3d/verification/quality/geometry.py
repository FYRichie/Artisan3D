"""The geometric reading: the run's geometry as it is on disk, rasterized into every input view
(nvdiffrast, on the GPU) and compared with the input depth and normal maps (`compare.py`).
Rasterization, not ray tracing: the nearest surface's depth and normal are all it needs, so 100
views take seconds.

    rasterize(views=None) -> iterator of (view index, depth (H, W), normal (H, W, 3))
    measure(out_dir)      -> {measured, mean: {depth: {...}, normal: {...}}, views: {view_NNN: {...}},
                              n_views, seconds}

What is drawn: every room part (`background/room.obj`) and every object with a mesh and a pose, at
its transform. Both sides of every triangle. The conventions are `render_passes.py`'s, so
`compare.py` reads either: depth is PLANAR metres, normals are world-space face normals as the
mesh is wound (not turned toward the camera), NaN where nothing is hit. `measure` keeps each
view's difference images (`compare.py`'s) under out_dir/view_NNN/.
"""
from __future__ import annotations

import os
import tempfile
import time

import numpy as np

from artisan3d.lib import run, scene

NEAR, FAR = 0.01, 1000.0


def _scene_mesh():
    """(V world, F, face normals) of every room part and every posed object, as one mesh."""
    meshes = [(v, f) for v, f, _ in scene.room_parts().values()] + list(scene.objects().values())
    if not meshes:
        return None
    Vs, Fs, off = [], [], 0
    for v, f in meshes:
        Vs.append(np.asarray(v, np.float64))
        Fs.append(np.asarray(f, np.int64) + off)
        off += len(v)
    V, F = np.concatenate(Vs), np.concatenate(Fs)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 1e-20, n / np.maximum(ln, 1e-20), np.nan)
    return V, F, n


def rasterize(views=None):
    """Yield (view index, planar depth (H, W), world normal (H, W, 3)) for each input view
    (`views`: indices, default all), NaN where nothing is hit."""
    import nvdiffrast.torch as dr
    import torch

    from artisan3d.forkable.shared import cross_view_ref as cvr

    poses = run.views()
    mesh = _scene_mesh()
    dev = torch.device("cuda")
    if mesh is not None:
        V, F, N = mesh
        pos = torch.tensor(np.c_[V, np.ones(len(V))], dtype=torch.float64, device=dev)
        tri = torch.tensor(F, dtype=torch.int32, device=dev)
        fn = torch.tensor(N, dtype=torch.float32, device=dev)
        ctx = dr.RasterizeCudaContext(device=dev)
    for i in (range(len(poses)) if views is None else views):
        p = poses[i]
        W, H = int(p["width"]), int(p["height"])
        if mesh is None:
            yield i, np.full((H, W), np.nan, np.float32), np.full((H, W, 3), np.nan, np.float32)
            continue
        K = cvr.intrinsics(p, H, W)
        w2c = torch.tensor(np.linalg.inv(cvr.c2w(p)), dtype=torch.float64, device=dev)
        x, y, z, _ = (pos @ w2c.T).unbind(-1)            # OpenGL camera: -Z forward, +Y up
        w = -z
        clip = torch.stack([2 * (K[0, 0] * x + K[0, 2] * w) / W - w,     # pixel u, left to right
                            2 * (-K[1, 1] * y + K[1, 2] * w) / H - w,    # pixel v, top row first
                            -(FAR + NEAR) / (FAR - NEAR) * z - 2 * FAR * NEAR / (FAR - NEAR),
                            w], -1).float()[None].contiguous()
        rast, _ = dr.rasterize(ctx, clip, tri, resolution=[H, W])
        depth, _ = dr.interpolate(w.float()[None, :, None].contiguous(), rast, tri)
        tid = rast[0, ..., 3].long()
        hit = tid > 0
        d = torch.where(hit, depth[0, ..., 0], torch.full_like(depth[0, ..., 0], float("nan")))
        n = torch.where(hit[..., None], fn[(tid - 1).clamp(min=0)], torch.full((H, W, 3), float("nan"), device=dev))
        yield i, d.cpu().numpy(), n.cpu().numpy()


def measure(out_dir: str) -> dict:
    from artisan3d.forkable.shared import compare
    t0 = time.time()
    views = {}
    with tempfile.TemporaryDirectory(prefix="geometry_") as tmp:
        for i, d, n in rasterize():
            cam = f"view_{i:03d}"
            dp, np_ = os.path.join(tmp, "depth.npy"), os.path.join(tmp, "normal.npy")
            np.save(dp, d)
            np.save(np_, n)
            views[cam] = {}
            for kind, path in (("depth", dp), ("normal", np_)):
                r = compare.run({"render": path, "view": i, "kind": kind, "out_dir": os.path.join(out_dir, cam)})
                views[cam][kind] = {k: x for k, x in r.items() if k not in ("kind", "view")}
    return {"measured": True, "views": views, "n_views": len(views), "seconds": round(time.time() - t0, 1)}
