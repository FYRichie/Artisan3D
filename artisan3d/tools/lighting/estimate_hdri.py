"""`estimate_hdri`: estimate the outdoor environment map from the input frames (DPI) and record it.

    estimate_hdri.py [--views 0,3,7] [--steps 50] [--n-views 1] [--scale 1.0] [--normalize 0.5]
        [--gamma 2.2] [--spp 16] [--width 512] [--tol-m 0.05] [--seed 0]

A diffusion prior over outdoor equirect maps, each denoising step steered by a differentiable
Mitsuba re-render of the run against the frames (`lib/dpi.py`). The re-render holds every room part
and object with its maps, every light source at its CURRENT emission_scale and the sun as they are
in lighting/lighting.json, fixed: the map explains the light they leave unexplained. After the
intensity solve moved the light sources, estimate again.

Writes lighting/env.exr (linear radiance, 256 x 256 equirect), lighting/env_preview.png (the map,
normalised to its brightest texel) and lighting/env_views.png (per view: frame | re-render with the
new map | the measured pixels), and records the map in lighting.json (`hdri_path`; env.method
"dpi", rotation_deg 0, intensity_scale 1, the knobs under env.dpi). Recording re-opens every solved
intensity.

--views     the input views the error is read on (default all); each step renders --n-views of
            them (a random subset when fewer)
--steps     denoising steps (DDIM). 50 is a quick pass, 250-1000 a careful one; minutes per 50 at
            --n-views 1
--scale, --normalize, --gamma
            the sample x in [0, 1] maps to radiance scale * (x / normalize) ** gamma; the brightest
            texel the map can hold is scale * (1 / normalize) ** gamma (4.6 at the defaults)
--spp       samples per pixel of each step's render; --width the render's width in pixels (the
            frames are resized to it)
--tol-m     reconstruction vs input depth agreement for a pixel to count
The error is the frame's own (render clipped to 1, sRGB-encoded, vs the png) over the measured
pixels: reconstruction depth agrees with the input depth, the segmentation agrees, no light source.

Refused: no room, no opening (nothing outside is seen), a view without a frame, no view with enough
measured pixels. Runs a large model on the GPU in a spawned process.
Prints JSON: {hdri_path, steps, views, dropped_views, n_views, view_pixels, rmse {view: RMSE, sRGB
0..1, off denoised renders with the new map}, rmse_mean, radiance_max, radiance_mean, finite, shape,
n_emitters, sun_fixed, peak_gpu_bytes, picture, preview, seconds, recorded} or {error}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from artisan3d.lib import dpi, lighting  # noqa: E402


def estimate_hdri(views=None, steps: int = 50, n_views: int = 1, scale: float = 1.0, normalize: float = 0.5,
                  gamma: float = 2.2, spp: int = 16, width: int = 512, tol_m: float = 0.05, seed: int = 0) -> dict:
    res = dpi.estimate(views=views, steps=steps, n_views=n_views, scale=scale, normalize=normalize, gamma=gamma,
                       spp=spp, width=width, tol_m=tol_m, seed=seed)
    if "error" in res:
        return res
    if not res.get("finite"):
        return {**res, "recorded": False, "error": "the estimated map holds non-finite texels: not recorded"}
    lighting.set_hdri(res["hdri_path"], method="dpi", rotation_deg=0.0, intensity_scale=1.0,
                      dpi={"steps": int(steps), "views": res["views"], "n_views": int(n_views), "scale": float(scale),
                           "normalize": float(normalize), "gamma": float(gamma), "spp": int(spp),
                           "width": int(width), "seed": int(seed), "rmse_mean": res["rmse_mean"]})
    return {**res, "recorded": True}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--views", default="", help="comma-separated input views (default: all)")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--n-views", type=int, default=1, help="views rendered per denoising step")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--normalize", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=2.2)
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--tol-m", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    views = [int(v) for v in a.views.split(",") if v.strip()]
    print(json.dumps(estimate_hdri(views or None, a.steps, a.n_views, a.scale, a.normalize, a.gamma, a.spp,
                                   a.width, a.tol_m, a.seed)))


if __name__ == "__main__":
    main()
