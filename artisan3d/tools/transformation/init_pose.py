"""`init_pose`: a better start pose for one object, from its masks: MASt3R matches + Umeyama.

    python artisan3d/tools/transformation/init_pose.py --id armchair [--axis frame|free|x,y,z]

Use it for an object whose pose comes from far away — a SAM 3D pose read from one view — not for
one you built on the input points. Needs a mask in at least one view (the row's `masks`; make one
with `sam3 --for <id>`).

    start   the row's transform now
    round   render the mesh at the current pose in the object's views (grey, shaded: the matcher
            finds the same correspondences on shape as on colour) -> MASt3R dense matches with the masked photo -> each
            match lifted to a 3D pair (rendered depth on the mesh, the input depth in the room) ->
            RANSAC Umeyama: a spin about the axis + scale + translation, or a full similarity
    keep    the round (the start included) with the best silhouette agreement minus depth
            disagreement over those views

--axis: "frame" (default) = the axis contacts measured for it (transformation/scene_graph.json),
else free; "free" = a full rotation; "x,y,z" = a spin about that axis.
Measured on HyperSim's object boxes (50 objects): mean 3D IoU 0.37 for the SAM 3D pose as it
comes, 0.51 after this.
Writes transformation/init/<id>.json and prints JSON: {instance_id, transform (4x4), start_score,
score, round (0 = the start was best), inliers, views, axis, scale}. The row is not changed: look at
it in Blender, then `record_pose --transform transformation/init/<id>.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.forkable.shared import cross_view_ref as cvr  # noqa: E402
from artisan3d.lib import run, scene  # noqa: E402

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MAST3R_ROOT = os.path.join(_REPO, "third_party", "mast3r")
MAST3R_CKPT = os.path.join(_REPO, "checkpoints", "mast3r")
SIZE = 512                 # the matcher's input side, pixels
N_VIEWS = 5                # views per round: the largest masks
MIN_VIEW_PX = 500          # a view smaller than this carries too few matches to count
ITERS = 4                  # render-match-align rounds

_MODEL = None
_RAST = None


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _matches(render_rgb: np.ndarray, photo_rgb: np.ndarray):
    """MASt3R reciprocal nearest-neighbour matches between two SIZE x SIZE images, (xy0, xy1)."""
    global _MODEL
    import torch
    if MAST3R_ROOT not in sys.path:
        sys.path.insert(0, MAST3R_ROOT)
    if _MODEL is None:
        from mast3r.model import AsymmetricMASt3R
        _MODEL = AsymmetricMASt3R.from_pretrained(MAST3R_CKPT).to(_device()).eval()
    import mast3r.utils.path_to_dust3r  # noqa: F401  (puts the dust3r checkout on sys.path)
    from dust3r.inference import inference
    from mast3r.fast_nn import fast_reciprocal_NNs

    def view(img, idx):
        t = torch.from_numpy(np.ascontiguousarray(img)).float().permute(2, 0, 1)[None] / 255.0
        return {"img": (t - 0.5) / 0.5, "true_shape": np.int32([[SIZE, SIZE]]), "idx": idx,
                "instance": str(idx)}

    dev = _device()
    out = inference([(view(render_rgb, 0), view(photo_rgb, 1))], _MODEL, dev, batch_size=1, verbose=False)
    d0, d1 = out["pred1"]["desc"].squeeze(0).detach(), out["pred2"]["desc"].squeeze(0).detach()
    m0, m1 = fast_reciprocal_NNs(d0, d1, subsample_or_initxy1=8, device=dev, dist="dot",
                                 block_size=2 ** 13)
    ok = ((m0 >= 3) & (m0 < SIZE - 3)).all(1) & ((m1 >= 3) & (m1 < SIZE - 3)).all(1)
    return m0[ok], m1[ok]


def _render(world, faces, shade, pose, H, W):
    """(planar depth, 0 = background; grey rgb) of a posed mesh in one view (nvdiffrast CUDA)."""
    import nvdiffrast.torch as dr
    import torch
    global _RAST
    dev = _device()
    if _RAST is None:
        _RAST = dr.RasterizeCudaContext(device=dev)
    K = cvr.intrinsics(pose, H, W)
    w2c = np.linalg.inv(cvr.c2w(pose))
    n, f = 0.05, 100.0
    P = np.array([[2 * K[0, 0] / W, 0, 1 - 2 * K[0, 2] / W, 0],
                  [0, 2 * K[1, 1] / H, 2 * K[1, 2] / H - 1, 0],
                  [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)],
                  [0, 0, -1, 0]])
    v = torch.tensor(world, dtype=torch.float32, device=dev)
    cam = torch.cat([v, torch.ones_like(v[:, :1])], 1) @ torch.tensor(w2c.T, dtype=torch.float32, device=dev)
    clip = cam @ torch.tensor(P.T, dtype=torch.float32, device=dev)
    tri = torch.tensor(np.asarray(faces), dtype=torch.int32, device=dev)
    rast, _ = dr.rasterize(_RAST, clip[None].contiguous(), tri, (H, W))
    hit = rast[0, ..., 3:4] > 0
    z, _ = dr.interpolate((-cam[:, 2:3]).contiguous()[None], rast, tri)
    c, _ = dr.interpolate(torch.tensor(shade, dtype=torch.float32, device=dev)[None].contiguous(), rast, tri)
    depth = torch.flip(z[0, ..., 0] * hit[..., 0], [0]).cpu().numpy()
    rgb = (torch.flip(c[0] * hit, [0]).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return depth, rgb


def _shade(verts, faces):
    """Per-vertex grey from a fixed light in the mesh's own frame, so shape reads in the render."""
    import trimesh
    nrm = trimesh.Trimesh(verts, faces, process=False).vertex_normals
    light = np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5])
    g = 0.35 + 0.6 * np.clip(np.abs(nrm @ light), 0.0, 1.0)
    return np.repeat(g[:, None], 3, axis=1)


class _View:
    """One input view of the object: camera, photo masked to the object, its mask and depth."""

    def __init__(self, idx: int, pose: dict, mask_path: str):
        import cv2
        self.idx, self.pose = idx, pose
        self.mask = cvr.load_mask(mask_path)
        self.depth = cvr.load_depth(pose["depth_path"])
        self.H, self.W = self.depth.shape
        photo = cvr.load_rgb(pose["rgb_path"]).copy()
        keep = cv2.dilate(self.mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        photo[~keep] = 0
        self.photo = photo
        self.K, self.c2w = cvr.intrinsics(pose, self.H, self.W), cvr.c2w(pose)

    def unproject(self, u, v, d):
        x = (u + 0.5 - self.K[0, 2]) / self.K[0, 0] * d
        y = -(v + 0.5 - self.K[1, 2]) / self.K[1, 1] * d
        return (np.stack([x, y, -d, np.ones_like(d)], 1) @ self.c2w.T)[:, :3]


def _crop(img, y0, x0, side):
    """Square crop that may run past the image (zero padded), resized to SIZE."""
    import cv2
    out = np.zeros((side, side) + img.shape[2:], img.dtype)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(img.shape[0], y0 + side), min(img.shape[1], x0 + side)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def _pairs(view: _View, world, faces, shade):
    """(mesh points, room points) matched in one view, both in world metres."""
    rd, rgb = _render(world, faces, shade, view.pose, view.H, view.W)
    empty = (np.zeros((0, 3)), np.zeros((0, 3)))
    if (rd > 0).sum() < 50 or view.mask.sum() < 50:
        return empty
    ys, xs = np.nonzero((rd > 0) | view.mask)
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) * 1.15 / 2
    y0, x0 = int(round((ys.min() + ys.max()) / 2 - half)), int(round((xs.min() + xs.max()) / 2 - half))
    side = max(8, int(round(2 * half)))
    a, b = _matches(_crop(rgb, y0, x0, side), _crop(view.photo, y0, x0, side))
    if len(a) == 0:
        return empty
    s = side / SIZE
    ua, va = np.floor(a[:, 0] * s + x0).astype(int), np.floor(a[:, 1] * s + y0).astype(int)
    ub, vb = np.floor(b[:, 0] * s + x0).astype(int), np.floor(b[:, 1] * s + y0).astype(int)
    ok = ((ua >= 0) & (ua < view.W) & (va >= 0) & (va < view.H)
          & (ub >= 0) & (ub < view.W) & (vb >= 0) & (vb < view.H))
    ua, va, ub, vb = ua[ok], va[ok], ub[ok], vb[ok]
    d = view.depth[vb, ub]
    ok = (rd[va, ua] > 0) & view.mask[vb, ub] & np.isfinite(d) & (d > 0)
    return (view.unproject(ua[ok], va[ok], rd[va[ok], ua[ok]]),
            view.unproject(ub[ok], vb[ok], d[ok]))


def _rotation_between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-8:
        if c > 0:
            return np.eye(3)
        p = np.array([0.0, 1.0, 0.0]) if abs(a[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
        k = np.cross(a, p)
        k /= np.linalg.norm(k)
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + 2.0 * (K @ K)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


def umeyama(src, dst, axis=None):
    """(s, R, t) with dst ~ s R src + t; with `axis`, R spins about that axis only."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    if axis is None:
        U, _, Vt = np.linalg.svd(xd.T @ xs / len(xs))
        D = np.eye(3)
        if np.linalg.det(U) * np.linalg.det(Vt) < 0:
            D[2, 2] = -1
        R = U @ D @ Vt
    else:
        Ra = _rotation_between(np.asarray(axis, float), np.array([0.0, 0.0, 1.0]))
        a, b = (xs @ Ra.T)[:, :2], (xd @ Ra.T)[:, :2]
        U, _, Vt = np.linalg.svd(b.T @ a / len(a))
        D = np.diag([1.0, 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0])
        Rz = np.eye(3)
        Rz[:2, :2] = U @ D @ Vt
        R = Ra.T @ Rz @ Ra
    s = float((xd * (xs @ R.T)).sum() / ((xs ** 2).sum() + 1e-12))
    return s, R, mu_d - s * R @ mu_s


def _ransac(src, dst, thr, axis=None, iters=300, seed=0):
    rng = np.random.default_rng(seed)
    k = 3 if axis is None else 2
    if len(src) < max(20, k):
        return None
    best = None
    for _ in range(iters):
        idx = rng.choice(len(src), k, replace=False)
        s, R, t = umeyama(src[idx], dst[idx], axis)
        if not 0.33 < s < 3.0:
            continue
        inl = np.linalg.norm(src @ R.T * s + t - dst, axis=1) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 10:
        return None
    return umeyama(src[best], dst[best], axis) + (int(best.sum()),)


def _score(views, world, faces, shade, tol=0.05, miss_m=1.0):
    """Mean silhouette IoU (a rendered pixel outside the mask is discounted where the input depth
    shows something in front of it) minus twice the median |depth residual| inside the mask; a
    view the mesh no longer covers counts miss_m of residual. Higher is better."""
    ious, res = [], []
    for v in views:
        rd, _ = _render(world, faces, shade, v.pose, v.H, v.W)
        hit = rd > 0
        seen = hit & (v.mask | (v.depth >= rd - tol))
        union = (seen | v.mask).sum()
        ious.append((seen & v.mask).sum() / union if union else 0.0)
        both = hit & v.mask & np.isfinite(v.depth) & (v.depth > 0)
        res.append(float(np.median(np.abs(rd[both] - v.depth[both]))) if both.sum() > 20 else miss_m)
    return float(np.mean(ious)) - 2.0 * float(np.mean(res))


def init_pose(instance_id: str, axis: str = "frame") -> dict:
    row = next((r for r in run.instances() if r.get("instance_id") == instance_id), None)
    if row is None or scene.pose(row) is None:
        return {"error": f"no posed row {instance_id!r}"}
    views_all = run.views()
    sized = []
    for m in row.get("masks") or []:
        vi, mp = int(m.get("view_idx", -1)), m.get("mask_path", "")
        if 0 <= vi < len(views_all) and mp and os.path.exists(mp):
            n = int(cvr.load_mask(mp).sum())
            if n >= MIN_VIEW_PX:
                sized.append((n, vi, mp))
    if not sized:
        return {"error": f"{instance_id}: no mask of >= {MIN_VIEW_PX} px — make one with "
                         f"`sam3 --view N --text ... --keep best --for {instance_id}`"}
    views = [_View(vi, views_all[vi], mp) for _, vi, mp in sorted(sized, reverse=True)[:N_VIEWS]]
    if axis == "free":
        ax = None
    elif axis == "frame":
        g = run.read_json(os.path.join(run.run_dir(), "transformation", "scene_graph.json"), {}) or {}
        ax = (((g.get("measured") or {}).get(instance_id) or {}).get("frame") or {}).get("axis")
    else:
        ax = [float(x) for x in axis.split(",")]
    verts, faces = scene.load_mesh(row["mesh_path"])
    verts, faces = np.asarray(verts), np.asarray(faces)
    shade = _shade(verts, faces)
    T = scene.pose(row)
    world = (T[:3, :3] @ verts.T).T + T[:3, 3]
    thr = max(0.02, 0.05 * float(np.linalg.norm(np.ptp(world, axis=0))))
    start = _score(views, world, faces, shade)
    best = (start, T, 0, 0)
    for it in range(1, ITERS + 1):
        P, Q = zip(*[_pairs(v, world, faces, shade) for v in views])
        got = _ransac(np.concatenate(P), np.concatenate(Q), thr, ax)
        if got is None:
            break
        s, R, t, n = got
        S = np.eye(4)
        S[:3, :3], S[:3, 3] = s * R, t
        T = S @ T
        world = (T[:3, :3] @ verts.T).T + T[:3, 3]
        sc = _score(views, world, faces, shade)
        if sc > best[0]:
            best = (sc, T, it, n)
    sc, T, rnd, n = best
    out = {"instance_id": instance_id, "transform": T.tolist(), "start_score": round(start, 4),
           "score": round(sc, 4), "round": rnd, "inliers": n, "views": [v.idx for v in views],
           "axis": ax, "scale": round(float(abs(np.linalg.det(T[:3, :3])) ** (1 / 3)), 4)}
    run.write_json(os.path.join(run.run_dir(), "transformation", "init", f"{instance_id}.json"), out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--id", required=True)
    ap.add_argument("--axis", default="frame", help='"frame" | "free" | "x,y,z"')
    a = ap.parse_args()
    print(json.dumps(init_pose(a.id, a.axis)))


if __name__ == "__main__":
    main()
