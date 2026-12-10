"""`sun_direction_from_patch`: the sun's direction from sunlit patches in one frame and the opening
the light comes through. Writes nothing.

    sun_direction_from_patch.py --view 3 --points '[[0.41, 0.72], [0.55, 0.81]]' [--opening_id s7]

Each pick (`[u, v]` in 0..1 of the frame, pixels when > 1) is unprojected with the frame's planar
depth to a world point. Light reaching it from outside came through an opening, so the sun lies in
the cone that opening's outline (`contour_world` in background/openings.json) subtends from the
point. With two or more picks — the far ends of one patch, or two patches lit through the same
opening — the cones are intersected: a patch pins the elevation by its distance from the sill and
the azimuth by its offset from the jambs, and its far end from the window gives the tightest cone.
The estimate is the middle of the intersection (with one pick, of its cone).

--opening_id: the opening the light comes through; omitted, every opening is measured and the one
that puts the sun highest is taken (daylight enters from above).

Prints JSON: {view, points: [{uv, world, depth_m, openings: [cone, ...]}], opening_id,
elevation_deg, azimuth_deg, direction (the way the light travels), cone: {elevation_deg: [lo, hi],
azimuth_deg: [lo, hi]}, note?, record: the `record_sun` call} or {error}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import run, sun as S  # noqa: E402


def _wrap(a: float) -> float:
    return ((a + 180.0) % 360.0) - 180.0


def sun_direction_from_patch(view: int, points: list, opening_id: str = "") -> dict:
    views = run.views()
    if not (0 <= int(view) < len(views)):
        return {"error": f"view {view} is out of range (0..{len(views) - 1})"}
    openings = [o for o in run.openings() if isinstance(o, dict)]
    if not openings:
        return {"error": "this room has no recorded openings: no sun enters it"}
    if opening_id:
        openings = [o for o in openings if str(o.get("id", "")) == str(opening_id)]
        if not openings:
            return {"error": f"no opening {opening_id!r} in openings.json"}
    pose = views[int(view)]
    depth = S.depth_map(pose)
    if depth is None:
        return {"error": f"view {view} has no readable depth map ({pose.get('depth_path')})"}
    out_points = []
    for uv in points or []:
        d = S.depth_at(pose, uv, depth=depth)
        if d is None:
            return {"error": f"no usable depth under pick {uv} in view {view}"}
        p = S.unproject(pose, uv, d)
        out_points.append({"uv": [float(uv[0]), float(uv[1])], "world": [round(float(v), 3) for v in p],
                           "depth_m": round(d, 3),
                           "openings": [c for c in (S.opening_cone(p, o) for o in openings) if c]})
    if not out_points:
        return {"error": "give at least one pick"}
    by_id: dict[str, list] = {}
    for pt in out_points:
        for c in pt["openings"]:
            by_id.setdefault(c["opening_id"], []).append(c)
    if not by_id:
        return {"error": "no opening has an outline (contour_world) to measure against"}
    chosen = (str(opening_id) if opening_id else
              max(by_id, key=lambda k: np.mean([c["elevation_deg"] for c in by_id[k]])))
    cones = by_id[chosen]
    if len(cones) < len(out_points):
        return {"error": f"opening {chosen} has no cone from every pick"}
    el_lo = max(c["cone"]["elevation_deg"][0] for c in cones)
    el_hi = min(c["cone"]["elevation_deg"][1] for c in cones)
    ref = cones[0]["azimuth_deg"]
    rel = [(_wrap(c["cone"]["azimuth_deg"][0] - ref), _wrap(c["cone"]["azimuth_deg"][1] - ref)) for c in cones]
    az_lo, az_hi = max(r[0] for r in rel), min(r[1] for r in rel)
    note = ""
    if el_lo <= el_hi and az_lo <= az_hi:
        el, az = (el_lo + el_hi) / 2.0, (ref + (az_lo + az_hi) / 2.0) % 360.0
    else:
        el = float(np.mean([c["elevation_deg"] for c in cones]))
        az = (ref + float(np.mean([_wrap(c["azimuth_deg"] - ref) for c in cones]))) % 360.0
        note = ("the picks' cones do not intersect: they are not lit through the same opening, or a "
                "pick is not on a sunlit patch; the estimate is the mean direction to the opening")
    if el <= 0:
        note = (note + "; " if note else "") + "the opening is below the picks: a sun cannot light them through it"
    return {"view": int(view), "points": out_points, "opening_id": chosen,
            "elevation_deg": round(el, 2), "azimuth_deg": round(az, 2),
            "direction": S.direction_from_angles(el, az),
            "cone": {"elevation_deg": [round(el_lo, 2), round(el_hi, 2)],
                     "azimuth_deg": [round((ref + az_lo) % 360.0, 2), round((ref + az_hi) % 360.0, 2)]},
            **({"note": note} if note else {}),
            "record": f"record_sun.py --elevation_deg {el:.1f} --azimuth_deg {az:.1f}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--view", type=int, required=True, help="the input view")
    ap.add_argument("--points", type=json.loads, required=True,
                    help="JSON [[u, v], ...] picks on sunlit patches, in 0..1 of the frame (pixels when > 1)")
    ap.add_argument("--opening_id", default="", help="the opening the light comes through (default: every one)")
    print(json.dumps(sun_direction_from_patch(**vars(ap.parse_args())), default=str))


if __name__ == "__main__":
    main()
