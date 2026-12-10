"""`read_sun_contrast`: the sun's irradiance over the ambient irradiance, read off one surface in one
frame. Writes nothing.

    read_sun_contrast.py --view 3 --lit '[0.48, 0.71]' --unlit '[0.48, 0.86]' [--radius 2]

Pick a sunlit pixel and an unlit pixel of the SAME material (`[u, v]` in 0..1 of the frame, pixels
when > 1), close together so the ambient light is alike. Their linear ratio, the albedo cancelled,
is (sun + ambient) / ambient at that surface: a quick cue for the sun's irradiance against the sky
before a solve; the solve measures it. A clipped lit window makes the ratio a lower bound.

Prints JSON: {view, lit_linear: [r, g, b], unlit_linear, ratio: [r, g, b], clipped, note} or {error}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import run, sun as S  # noqa: E402


def read_sun_contrast(view: int, lit: list, unlit: list, radius: int = 2) -> dict:
    views = run.views()
    if not (0 <= int(view) < len(views)):
        return {"error": f"view {view} is out of range (0..{len(views) - 1})"}
    pose = views[int(view)]
    img = S.frame_linear(pose)
    if img is None:
        return {"error": f"the frame of view {view} could not be read ({pose.get('rgb_path')})"}
    h, w = img.shape[:2]
    _, _, _, _, fw, fh = S.intrinsics(pose)

    def window(uv):
        u, v = S.pixel(pose, uv)
        x, y = int(u * w / fw), int(v * h / fh)
        if not (0 <= x < w and 0 <= y < h):
            return np.zeros((0, 3))
        return img[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1].reshape(-1, 3)

    a, b = window(lit), window(unlit)
    if a.size == 0 or b.size == 0:
        return {"error": "a pick is outside the frame"}
    la, lb = a.mean(axis=0), b.mean(axis=0)
    clipped = bool((a >= S.CLIP_LINEAR).any())
    return {"view": int(view), "lit_linear": [round(float(v), 4) for v in la],
            "unlit_linear": [round(float(v), 4) for v in lb],
            "ratio": [round(float(x / max(y, 1e-4)), 3) for x, y in zip(la, lb)], "clipped": clipped,
            "note": ("(sun + ambient) / ambient on this surface, albedo cancelled"
                     + ("; the lit window is clipped, so this is a lower bound" if clipped else ""))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--view", type=int, required=True, help="the input view")
    ap.add_argument("--lit", type=json.loads, required=True, help="[u, v] inside the sun patch")
    ap.add_argument("--unlit", type=json.loads, required=True, help="[u, v] on the same material outside it")
    ap.add_argument("--radius", type=int, default=2, help="half-size of the averaged window")
    print(json.dumps(read_sun_contrast(**vars(ap.parse_args())), default=str))


if __name__ == "__main__":
    main()
