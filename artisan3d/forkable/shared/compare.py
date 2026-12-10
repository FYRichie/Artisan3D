"""Compare an image you rendered in Blender with one input view: a few standard numbers and a
difference image. Fork it to report what your question needs.

args (--json): {"render": str (a .png for rgb; a .npy for depth (H,W) or normal (H,W,3)),
                "view": int (the input view, as in camera view_NNN),
                "kind": "rgb" | "depth" | "normal" (default: rgb for .png, depth for a 2-D .npy,
                        normal for a 3-channel .npy),
                "out_dir": str (default: beside the render)}
returns:       rgb:    {psnr, ssim, lpips, mean_abs_error}               the photometric example
               depth:  {abs_rel, sq_rel, rmse, rmse_log, delta1, delta2, delta3, coverage}
               normal: {mean_angle_deg, median_angle_deg, rmse_angle_deg, within_11_25,
                        within_22_5, within_30, coverage}                 the geometric example
               plus {kind, view, n_px, diff_path}

The geometric numbers are the standard ones of depth and surface-normal estimation, over the
pixels valid in both maps: AbsRel = mean |d - g| / g, SqRel = mean (d - g)^2 / g, RMSE, RMSE log,
delta_k = share of pixels with max(d/g, g/d) < 1.25^k; for normals the angle between the two
vectors, its mean, median and RMSE in degrees, and the share under 11.25, 22.5 and 30 degrees.

Conventions the input maps use, which a render must match: depth is PLANAR metres (distance
along the camera's view axis, not along the ray); normals are WORLD-space unit vectors facing
the camera; an invalid pixel is NaN or <= 0 (depth) / zero-length (normal). A render at a
different size is resized to the input's (nearest for depth/normal, area for rgb).
Difference image: rgb = |render - frame|; depth = signed error, red where the render is deeper
than the input, blue where nearer (saturating at 0.5 m); normal = angle, white at 0 deg to red
at 45 deg and beyond.
"""
from __future__ import annotations

import json
import os

import numpy as np

from artisan3d.forkable._io import main


def _view(v: int) -> dict:
    run = os.environ.get("OUTPUT_DIR", "")
    with open(os.path.join(run, "input.json")) as f:
        inp = json.load(f)
    pose = inp["camera_poses"][int(v)]
    return {"frame": inp["frames"][int(v)], "depth": pose.get("depth_path", ""),
            "normal": pose.get("normal_path", "")}


def _resize(a: np.ndarray, hw: tuple, nearest: bool) -> np.ndarray:
    import cv2
    if a.shape[:2] == hw:
        return a
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    return cv2.resize(a, (hw[1], hw[0]), interpolation=interp)


def _rgb(render: str, frame: str) -> tuple[dict, np.ndarray]:
    import cv2
    from skimage.metrics import structural_similarity
    f = cv2.cvtColor(cv2.imread(frame), cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    r = cv2.cvtColor(cv2.imread(render), cv2.COLOR_BGR2RGB).astype(np.float32)
    r = _resize(r, f.shape[:2], nearest=False).astype(np.float64) / 255.0
    mse = float(np.mean((r - f) ** 2))
    out = {"psnr": round(10 * np.log10(1.0 / max(mse, 1e-12)), 3),
           "ssim": round(float(structural_similarity(r, f, channel_axis=2, data_range=1.0)), 4),
           "lpips": _lpips(r, f),
           "mean_abs_error": round(float(np.mean(np.abs(r - f))), 4), "n_px": int(f.shape[0] * f.shape[1])}
    return out, (np.clip(np.abs(r - f) * 3.0, 0, 1) * 255).astype(np.uint8)


def _lpips(a: np.ndarray, b: np.ndarray):
    """LPIPS (AlexNet, the scorecard's), lower = more alike; None when it cannot be computed."""
    try:
        import lpips
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = lpips.LPIPS(net="alex", verbose=False).to(dev)

        def t(x):
            return torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1)[None].to(dev) * 2 - 1
        with torch.no_grad():
            return round(float(net(t(a), t(b)).item()), 4)
    except Exception:  # noqa: BLE001 — a missing package or weights reads as unmeasured
        return None


def _depth(render: str, ref: str) -> tuple[dict, np.ndarray]:
    e = np.load(ref).astype(np.float64)
    e = e[..., 0] if e.ndim == 3 else e
    r = _resize(np.load(render).astype(np.float32), e.shape, nearest=True).astype(np.float64)
    ok = np.isfinite(r) & (r > 0) & np.isfinite(e) & (e > 0)
    out = {"coverage": round(float(ok.mean()), 4), "n_px": int(ok.sum())}
    if ok.any():
        d, g = r[ok], e[ok]
        ratio = np.maximum(d / g, g / d)
        out.update(abs_rel=round(float(np.mean(np.abs(d - g) / g)), 5),
                   sq_rel=round(float(np.mean((d - g) ** 2 / g)), 5),
                   rmse=round(float(np.sqrt(np.mean((d - g) ** 2))), 5),
                   rmse_log=round(float(np.sqrt(np.mean((np.log(d) - np.log(g)) ** 2))), 5),
                   delta1=round(float(np.mean(ratio < 1.25)), 5),
                   delta2=round(float(np.mean(ratio < 1.25 ** 2)), 5),
                   delta3=round(float(np.mean(ratio < 1.25 ** 3)), 5))
    err = np.where(ok, r - e, 0.0)
    t = np.clip(err / 0.5, -1, 1)
    img = np.ones(e.shape + (3,))
    img[t > 0, 1] = img[t > 0, 2] = 1 - t[t > 0]          # deeper → red
    img[t < 0, 0] = img[t < 0, 1] = 1 + t[t < 0]          # nearer → blue
    img[~ok] = 0.0
    return out, (img * 255).astype(np.uint8)


def _normal(render: str, ref: str) -> tuple[dict, np.ndarray]:
    e = np.load(ref).astype(np.float64)
    r = _resize(np.load(render).astype(np.float32), e.shape[:2], nearest=True).astype(np.float64)
    ln_r, ln_e = np.linalg.norm(r, axis=-1), np.linalg.norm(e, axis=-1)
    ok = np.isfinite(ln_r) & np.isfinite(ln_e) & (ln_r > 1e-4) & (ln_e > 1e-4)
    out = {"coverage": round(float(ok.mean()), 4), "n_px": int(ok.sum())}
    ang = np.zeros(e.shape[:2])
    if ok.any():
        cos = np.sum(r * e, -1)[ok] / (ln_r[ok] * ln_e[ok])
        a = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        ang[ok] = a
        out.update(mean_angle_deg=round(float(a.mean()), 3),
                   median_angle_deg=round(float(np.median(a)), 3),
                   rmse_angle_deg=round(float(np.sqrt(np.mean(a ** 2))), 3),
                   within_11_25=round(float(np.mean(a < 11.25)), 4),
                   within_22_5=round(float(np.mean(a < 22.5)), 4),
                   within_30=round(float(np.mean(a < 30)), 4))
    t = np.clip(ang / 45.0, 0, 1)
    img = np.stack([np.ones_like(t), 1 - t, 1 - t], -1)
    img[~ok] = 0.0
    return out, (img * 255).astype(np.uint8)


def run(args: dict) -> dict:
    from PIL import Image
    render, view = args["render"], int(args["view"])
    kind = args.get("kind")
    if not kind:
        if render.endswith(".png"):
            kind = "rgb"
        else:
            kind = "normal" if np.load(render, mmap_mode="r").ndim == 3 else "depth"
    ref = _view(view)
    fn, key = {"rgb": (_rgb, "frame"), "depth": (_depth, "depth"), "normal": (_normal, "normal")}[kind]
    if not ref[key]:
        return {"error": f"view {view} has no input {key} map"}
    numbers, diff = fn(render, ref[key])
    out_dir = args.get("out_dir") or os.path.dirname(os.path.abspath(render))
    os.makedirs(out_dir, exist_ok=True)
    diff_path = os.path.join(out_dir, f"diff_{kind}_view{view:03d}.png")
    Image.fromarray(diff).save(diff_path)
    return {"kind": kind, "view": view, **numbers, "diff_path": diff_path}


if __name__ == "__main__":
    main(run)
