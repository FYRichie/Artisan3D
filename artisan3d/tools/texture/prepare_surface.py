"""`prepare_surface`: a room part's atlas and its observed reference, from the run as it is now.

    prepare_surface.py --part wall_3 [--res 1024]

The atlas: a flat part's room-facing plane rectangle (row 0 at the top of a wall), or an xatlas
unwrap for a part that is not one plane (`lib/surface.py` says which and why). The UV mesh goes to
texture/<part>/prepared.npz, the atlas facts to surface.json. --res: texels on the atlas's long side
(a power of two; default ~4 mm texels, at most 2048).

The reference: every inverse-rendered frame (texture/_inverse_rendering/) backward-warped onto the
atlas where a camera saw the part — the part frontmost in the whole scene at that pixel (room parts
and posed objects, rasterized), and no instance mask over it — averaged over those views, under
texture/<part>/observed/. The recorded mask ops (`mask_surface_reference`) are replayed over it.
Run it again after the room or an object's pose changed: a new UV layout removes the maps made on
the old one (each fill's copy stays under fills/).

Seconds to a minute (GPU). Prints JSON: {part, uv, shape, px_per_m, planarity, mesh_path,
covered_fraction (seen after the mask ops, the share of the part the fill keeps), seen_fraction,
visible_fraction (before instance masks), disagreeing_fraction, single_view_fraction, n_views_used,
views: [{view, texels}], mask_ops, mask_ops_notes, reference: {albedo, roughness, metallic,
coverage, mask_overlay}, maps_removed, seconds} or {error}. mask_overlay.png shows the seen set:
dimmed = unseen, magenta = the views disagree there, red/green = removed/added by an op.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from artisan3d.lib import inverse, run, surface, texture  # noqa: E402


def prepare_surface(part: str, res: int | None = None) -> dict:
    t0 = time.time()
    try:
        if texture.kind(part) != "surface":
            return {"error": f"{part} is an object; this tool prepares room parts (parts.json)"}
    except KeyError as e:
        return {"error": str(e)}
    if not inverse.cached(run.run_dir()):
        return {"error": "no inverse-rendered frame in texture/_inverse_rendering/ (run preparation "
                         "makes them)"}
    had = [m for m in texture.MAPS["surface"] if os.path.exists(os.path.join(texture.unit_dir(part), f"{m}.png"))]
    rec = surface.prepare(part, res)
    obs = surface.write_reference(part, surface.observe(part))
    if not obs.get("n_views_used"):
        obs["note"] = ("no view saw this part: wherever it projects, another part, an object or an "
                       "instance mask is in front of it")
    gone = [m for m in had if not os.path.exists(os.path.join(texture.unit_dir(part), f"{m}.png"))]
    keep = ("covered_fraction", "seen_fraction", "visible_fraction", "disagreeing_fraction",
            "single_view_fraction", "n_views_used", "views", "mask_ops", "mask_ops_notes", "note")
    return {"part": part, "uv": rec["uv"], "shape": rec["shape"], "px_per_m": rec["px_per_m"],
            "planarity": rec["planarity"], "mesh_path": os.path.join(texture.unit_dir(part), texture.NPZ),
            **{k: obs[k] for k in keep if k in obs},
            "reference": {k: surface.obs_path(part, f"{k}.png") if k in ("coverage", "mask_overlay")
                          else surface.obs_path(part, f"reference_{k}.png")
                          for k in ("albedo", "roughness", "metallic", "coverage", "mask_overlay")},
            "maps_removed": gone, "seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", required=True, help="the room part id (background/parts.json)")
    ap.add_argument("--res", type=int, default=None, help="texels on the atlas's long side")
    a = ap.parse_args()
    print(json.dumps(prepare_surface(a.part, a.res)))


if __name__ == "__main__":
    main()
