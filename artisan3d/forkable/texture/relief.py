"""A room part's normal map read off its own albedo, so the relief follows the albedo's pattern (grout,
pores, trowel marks and tile motifs line up in both maps). Writes texture/<part>/normal.png; the
other maps are untouched. An example — fork it to read the relief another way.

args (--json): {part: str (a room part with albedo.png and a prepared surface),
                region: str (optional: a UV mask png on the atlas; only its texels change),
                base_m: float (default 0.04), finest_m: float (default 0.004),
                depth_m: float (default 0.01), saturate: float (default 0.25),
                max_slope: float (default 0.5)}
returns:       {part, normal_path, mean_tilt_deg}

The albedo's DETAIL is its log luminance minus a median base over `base_m`: a step of any height (a
painted edge, a seam between two fills) stays in the base; texture finer than the window is detail,
down to `finest_m` (Gaussian sigma; finer is the fill's grain — the frames resolve about 1.5 cm).
Detail is height, darker = deeper, `depth_m` metres per unit of log luminance, saturating (tanh) at
`saturate` so a strong colour contrast is not a deep groove; the slope is capped at `max_slope`.
The normal is that height's gradient in tangent space: +R along the atlas columns, +G up the rows,
flat (128, 128, 255) off the part and on its rim. No camera resolves this relief at the frames'
resolution: it is a prior on what the observed pattern is made of, not a measurement.
"""
import os

import numpy as np

from artisan3d.forkable._io import main

FLAT = (128, 128, 255)
LOG_OFFSET = 0.02          # added to linear luminance before the log: a dark albedo's noise is not relief
MAX_RADIUS_PX = 12         # largest median radius (bounds the cost on a fine atlas)


def _luminance(albedo_u8: np.ndarray) -> np.ndarray:
    x = albedo_u8.astype(np.float32) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def normal_from_albedo(albedo_u8: np.ndarray, on: np.ndarray, px_per_m, base_m: float = 0.04,
                       finest_m: float = 0.004, depth_m: float = 0.01, saturate: float = 0.25,
                       max_slope: float = 0.5) -> np.ndarray:
    """(H, W, 3) uint8 tangent-space normal map of the relief in `albedo_u8` (sRGB (H, W, 3)) over
    the texels `on`, flat elsewhere. `px_per_m` = (along the width, along the height)."""
    from scipy import ndimage
    H, W = albedo_u8.shape[:2]
    out = np.empty((H, W, 3), np.uint8)
    out[:] = FLAT
    on = np.asarray(on, bool)
    if not on.any():
        return out
    pw, ph = float(px_per_m[0]), float(px_per_m[1])
    r = int(min(MAX_RADIUS_PX, max(1, round(base_m * 0.5 * (pw + ph)))))
    ll = np.log(_luminance(albedo_u8) + LOG_OFFSET)
    ll[~on] = float(ll[on].mean())                 # the gutter does not pull the base at the rim
    h = ll - ndimage.median_filter(ll, size=2 * r + 1)
    h = ndimage.gaussian_filter(h, finest_m * 0.5 * (pw + ph))
    h = saturate * np.tanh(h / saturate)
    h[~on] = 0.0
    d_row, d_col = np.gradient(h)
    sx = -depth_m * d_col * pw                     # dh/da; row 0 is the top, so dh/db = -dh/drow
    sy = depth_m * d_row * ph
    s = np.hypot(sx, sy)
    k = np.minimum(1.0, max_slope / np.maximum(s, 1e-9))
    n = np.stack([sx * k, sy * k, np.ones_like(s)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    enc = np.clip(np.rint((n + 1.0) * 127.5), 0, 255).astype(np.uint8)
    inner = ndimage.binary_erosion(on, iterations=1)   # a gradient across the rim is not relief
    out[inner] = enc[inner]
    return out


def mean_tilt_deg(normal_u8: np.ndarray, on: np.ndarray) -> float:
    """Mean angle of the normals over `on` from the surface normal, degrees (0 = flat)."""
    n = normal_u8.astype(np.float32) / 127.5 - 1.0
    z = np.clip(n[..., 2] / np.maximum(np.linalg.norm(n, axis=-1), 1e-6), -1.0, 1.0)
    on = np.asarray(on, bool)
    return round(float(np.degrees(np.arccos(z))[on].mean()), 2) if on.any() else 0.0


def run(args: dict) -> dict:
    from PIL import Image

    from artisan3d.lib import surface, texture
    part = args["part"]
    d = texture.unit_dir(part)
    albedo = np.asarray(Image.open(os.path.join(d, "albedo.png")).convert("RGB"))
    on = surface.load_mask(surface.obs_path(part, "on.png"), albedo.shape[:2])
    params = {k: float(args[k]) for k in ("base_m", "finest_m", "depth_m", "saturate", "max_slope") if k in args}
    region = surface.load_mask(args["region"], albedo.shape[:2]) if args.get("region") else None
    normal = normal_from_albedo(albedo, on & (True if region is None else region),
                                surface.record(part)["px_per_m"], **params)
    old = os.path.join(d, "normal.png")
    if region is not None and os.path.exists(old):
        rest = np.asarray(Image.open(old).convert("RGB").resize(albedo.shape[1::-1]))
        normal = np.where(region[..., None], normal, rest)
    path = texture.write_maps(part, {"normal": normal})["normal"]
    return {"part": part, "normal_path": path, "mean_tilt_deg": mean_tilt_deg(normal, on)}


if __name__ == "__main__":
    main(run)
