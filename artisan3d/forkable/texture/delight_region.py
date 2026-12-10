"""Delight one unit's albedo from LIT / SHADOW / PROTECT marks made in an input view — the markup a
texture artist gives a delighting tool, executed as code.

The marks say what no measurement can: these places are the SAME material, some lit and some in
shadow. That turns the unknown illumination into a fit — a smooth field over the unit's own shape
(its ambient occlusion, its normals, its position) that takes the marked material to one
brightness everywhere. Dividing it out leaves reflectance; protected texels are never touched,
which keeps a real dark colour from being lifted with a shadow that is not there. Nothing is
typed: the marks are positions, every value comes from the unit's albedo.

The result is KEPT only if the albedo tracks the fitted shading less afterwards (|correlation| of
the albedo's denoised luminance with the shading falls); only then is albedo.png written (a copy
of the maps first goes to texture/<unit>/history/<n>/, as fill_region does).

Fork it when other features explain the unit's shading (a cylinder needs its normals, a wall its
height, a cushion the sofa that shades it — the ambient occlusion here is the unit's own only).

args (--json): {unit: str, view: int (the input view the marks were made in),
                marks: {"lit": [[x, y], ...], "shadow": [...], "protect": [...]}
                       — NORMALISED 0..1 pixel coordinates of that view (x right, y down),
                region: str (optional: a region name; only its texels are delit, default the unit),
                radius: float (optional, default 0.03: a mark's disc radius, fraction of the width),
                floor: float (optional, default 0.25: the darkest shading the fit may claim),
                write: bool (optional, default true: write the albedo when kept),
                out_dir: str (optional; default texture/<unit>/delight)}
returns:       {kept, shading_correlation_before, shading_correlation_after, shading_min,
                marked: {lit, shadow, protect} (texels), written, history?, shading_path, preview}
preview: [albedo | fitted shading | delit albedo] side by side, on the atlas.
"""
import os

import numpy as np

from artisan3d.forkable._io import main

DEFAULT_FLOOR = 0.25          # a field allowed to reach zero divides a crevice up to infinity
DEFAULT_RADIUS = 0.03         # a mark is a stroke, not a pixel
_RIDGE = 1e-3                 # a fit from a few marks must not swing on a feature nothing constrains
#: Median filter radius (texels) on the albedo's luminance before it is compared with the shading.
#: A median, and small: a Gaussian mixes texels that are charts apart on the atlas and erased the
#: signal (a crevice's own occlusion painted into a flat albedo read 0.11 instead of ~1).
_MEDIAN_PX = 2
AO_DIRECTIONS = 64            # shadow-map directions over the sphere for the ambient occlusion
AO_RES = 1024


def _luminance(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _denoise(field, hit, px=_MEDIAN_PX):
    from scipy import ndimage
    out = ndimage.median_filter(np.where(hit, field, 0.0), size=max(int(px) * 2 + 1, 3))
    return np.where(hit, out, 0.0)


def _correlation(a_lum, shading, sel):
    a, b = a_lum[sel], shading[sel]
    if a.size < 64 or a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return round(float(abs(np.corrcoef(a, b)[0, 1])), 4)


def _fibonacci(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], -1)


def ambient_occlusion(V, F, X, N, n_dirs=AO_DIRECTIONS, res=AO_RES):
    """Per point X (with normal N): the cosine-weighted share of directions over its hemisphere in
    which nothing of the mesh (V, F) lies between it and the outside — orthographic shadow maps,
    one per direction, rasterised with nvdiffrast."""
    import nvdiffrast.torch as dr
    import torch
    dev = torch.device("cuda")
    ctx = dr.RasterizeCudaContext(device=dev)
    tri = torch.tensor(F, dtype=torch.int32, device=dev)
    lo, hi = V.min(0), V.max(0)
    c, r = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2 + 1e-6
    bias = 2.5 * (2 * r / res)
    num = np.zeros(len(X))
    den = np.zeros(len(X))
    for d in _fibonacci(n_dirs):
        a = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)

        def proj(P):
            Q = P - c
            return Q @ a / r, Q @ b / r, Q @ d / r       # depth: larger = nearer the outside along d
        x, y, z = proj(V)
        clip = torch.tensor(np.stack([x, y, -z * 0.99, np.ones_like(x)], -1), dtype=torch.float32,
                            device=dev)[None].contiguous()
        rast, _ = dr.rasterize(ctx, clip, tri, resolution=[res, res])
        zz, _ = dr.interpolate(torch.tensor(z, dtype=torch.float32, device=dev)[None, :, None].contiguous(),
                               rast, tri)
        top = torch.where(rast[0, ..., 3] > 0, zz[0, ..., 0], torch.full_like(zz[0, ..., 0], -1e9)).cpu().numpy()
        px, py, pz = proj(X)
        col = np.clip(((px + 1) / 2 * res).astype(int), 0, res - 1)
        row = np.clip(((py + 1) / 2 * res).astype(int), 0, res - 1)
        open_ = pz * r >= top[row, col] * r - bias
        w = np.clip(N @ d, 0, None)
        num += w * open_
        den += w
    return np.where(den > 0, num / np.maximum(den, 1e-9), 1.0)


def _geometry(uid, uvr):
    """Per texel: ambient occlusion, world normal, normalised world position."""
    import trimesh

    from artisan3d.lib import texture
    V, F, _ = texture.world_mesh(uid)
    hit = uvr["mask"]
    scale = max(float(np.ptp(V, axis=0).max()), 1e-9)
    _, inv = np.unique(np.round(V / (scale * 1e-6)).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    Vw = np.zeros((inv.max() + 1, 3))
    Vw[inv] = V
    welded = trimesh.Trimesh(Vw, inv[F], process=False)
    vn = np.asarray(welded.vertex_normals)[inv]       # smooth normals across UV seams
    f = np.clip(uvr["face"], 0, None)[hit]
    bary = uvr["bary"][hit]
    n = (bary[:, :1] * vn[F[f, 0]] + bary[:, 1:2] * vn[F[f, 1]] + bary[:, 2:] * vn[F[f, 2]])
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    X = uvr["world"][hit]
    ao = ambient_occlusion(V, F, X, n)
    pos = (X - X.min(0)) / (np.ptp(X, axis=0) + 1e-6)
    return ao, n, pos


def run(args: dict) -> dict:
    import cv2
    from PIL import Image

    from artisan3d.lib import run as runlib
    from artisan3d.lib import texture
    from artisan3d.tools.texture import fill_region as fr
    from artisan3d.tools.texture import select_region as sr

    uid, view = args["unit"], int(args["view"])
    marks = args.get("marks") or {}
    radius = float(args.get("radius", DEFAULT_RADIUS))
    floor = float(args.get("floor", DEFAULT_FLOOR))
    out_dir = args.get("out_dir") or os.path.join(texture.unit_dir(uid), "delight")
    uvr = sr.texels(uid)
    hit = uvr["mask"].copy()
    if args.get("region"):
        reg = sr.read_region(uid, args["region"])
        if reg is None:
            return {"error": f"no region {args['region']!r} on {uid}; regions: {sr.regions(uid)}"}
        hit &= reg
    albedo = texture.read_maps(uid, ["albedo"]).get("albedo")
    if albedo is None:
        return {"error": f"{uid} has no albedo map yet"}
    h, w = hit.shape

    p = runlib.views()[view]
    Wv, Hv = int(p["width"]), int(p["height"])
    seen, row, col = sr.texels_in_view(uid, view)

    def marked(points):
        canvas = np.zeros((Hv, Wv), np.uint8)
        rr = max(int(radius * Wv), 2)
        for x, y in points:
            cv2.circle(canvas, (int(np.clip(x, 0, 1) * (Wv - 1)), int(np.clip(y, 0, 1) * (Hv - 1))), rr, 1, -1)
        out = np.zeros((h, w), bool)
        out[seen] = canvas[row[seen], col[seen]] > 0
        return out & hit

    lit, shadow = marked(marks.get("lit", [])), marked(marks.get("shadow", []))
    protect = marked(marks.get("protect", [])) if marks.get("protect") else np.zeros_like(hit)
    if not lit.any() or not shadow.any():
        return {"error": f"the lit or shadow marks landed on no texel of {uid} that view {view} sees "
                         f"(lit {int(lit.sum())}, shadow {int(shadow.sum())} texels)"}

    ao, n, pos = _geometry(uid, uvr)
    feats = np.zeros((h, w, 9), np.float64)
    full = uvr["mask"]
    feats[full] = np.concatenate([np.ones((len(ao), 1)), ao[:, None], ao[:, None] ** 2, n, pos], 1)

    low = _denoise(_luminance(albedo), hit)
    reference = float(np.median(low[lit])) or 1e-3
    target = np.clip(low / reference, floor, 1.5)
    train = (lit | shadow) & ~protect
    X, y = feats[train], target[train]
    coef = np.linalg.solve(X.T @ X + _RIDGE * np.eye(X.shape[1]), X.T @ y)
    shading = np.clip(feats @ coef, floor, 1.0)
    shading[~hit] = 1.0
    shading[protect] = 1.0

    measured = hit & ~protect
    before = _correlation(low, shading, measured)
    lifted = np.clip(albedo / np.maximum(shading[..., None], 1e-3), 0.0, 1.0)
    after = _correlation(_denoise(_luminance(lifted), hit), shading, measured)
    kept = bool(after < before - 1e-4)

    os.makedirs(out_dir, exist_ok=True)
    shading_path = os.path.join(out_dir, "shading.npy")
    np.save(shading_path, shading.astype(np.float32))
    preview = os.path.join(out_dir, "delight.png")
    panel = np.concatenate([albedo, np.repeat(shading[..., None], 3, axis=2), lifted], axis=1)
    Image.fromarray((np.clip(panel, 0, 1) * 255).astype(np.uint8)).save(preview)
    out = {"kept": kept, "shading_correlation_before": before, "shading_correlation_after": after,
           "shading_min": round(float(shading[measured].min()), 4) if measured.any() else None,
           "marked": {"lit": int(lit.sum()), "shadow": int(shadow.sum()), "protect": int(protect.sum())},
           "written": False, "shading_path": shading_path, "preview": preview}
    if kept and args.get("write", True):
        out["history"] = fr.snapshot(uid, {"source": "delight_region", "view": view, "marks": marks,
                                           "region": args.get("region", "")})
        texture.write_maps(uid, {"albedo": np.where(hit[..., None], lifted, albedo)})
        out["written"] = True
    return out


if __name__ == "__main__":
    main(run)
