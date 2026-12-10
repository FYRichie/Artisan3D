"""`sun_sharpness_from_shadow`: the sun's angular diameter from the width of one shadow edge in a
frame. Writes nothing.

    sun_sharpness_from_shadow.py --view 3 --line '[0.52, 0.64, 0.52, 0.80]'
        [--elevation_deg 38.5 --azimuth_deg 81] [--width 5]

Draw a short line ACROSS a shadow edge the sun casts, at right angles to the edge, on one flat
surface (`[u0, v0, u1, v1]` in 0..1 of the frame, pixels when > 1; either end may be the lit one).
The tool reads the frame's linear luminance along it (the mean over a band --width pixels wide),
finds the penumbra — the 90%..10% transition — and unprojects its two ends with the frame's planar
depth. From the transition's middle it casts toward the sun (the given angles, default the recorded
sun) to the occluder: the room (background/room.obj, its openings cut), a placed object, or else the
plane of the opening the light enters through. The angle the penumbra subtends from the occluder
edge, divided by 0.687 (the share of a uniform disc's diameter its edge's 10..90% transition spans),
is the disc's angular diameter: the real sun is 0.53 deg. The angle is read across the plane of
the occluder edge and the sun's ray, so a grazing surface does not widen the reading; a line drawn
askew to the edge does. A frame's own blur (focus, motion, compression) widens the
edge too, so a reading is an upper bound; read a few edges.

Prints JSON: {view, sun: {elevation_deg, azimuth_deg}, penumbra_px, penumbra_m, penumbra_deg,
occluder: {kind: "mesh" | "opening", distance_m, opening_id?}, angular_diameter_deg, profile,
record} or {error}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import lighting, run, scene, sun as S  # noqa: E402


#: A hit nearer than this is the surface the edge lies on (its depth is a few mm off), not an occluder.
MIN_OCCLUDER_M = 0.03


def _meshes() -> list:
    """[(V, F)] in world metres: the room with its openings cut, and every placed object."""
    out = []
    room = run.path("room")
    if os.path.exists(room):
        out.append(scene.load_mesh(room))
    out += list(scene.objects().values())
    return out


def sun_sharpness_from_shadow(view: int, line: list, elevation_deg=None, azimuth_deg=None,
                              width: int = 5) -> dict:
    views = run.views()
    if not (0 <= int(view) < len(views)):
        return {"error": f"view {view} is out of range (0..{len(views) - 1})"}
    pose = views[int(view)]
    if len(line or []) != 4:
        return {"error": "--line is [u0, v0, u1, v1]"}
    if elevation_deg is None or azimuth_deg is None:
        sun = S.sun_of(lighting.read()["env"])
        if sun is None:
            return {"error": "no sun recorded and no --elevation_deg/--azimuth_deg given: the occluder "
                             "is found by casting toward the sun"}
        el, az = S.angles_of(sun["direction"])
    else:
        el, az = float(elevation_deg), float(azimuth_deg)
    toward_sun = -np.asarray(S.direction_from_angles(el, az), float)
    img = S.frame_linear(pose)
    if img is None:
        return {"error": f"the frame of view {view} could not be read ({pose.get('rgb_path')})"}
    depth = S.depth_map(pose)
    if depth is None:
        return {"error": f"view {view} has no readable depth map"}
    lum = S.luminance(img)
    h, w = lum.shape
    _, _, _, _, fw, fh = S.intrinsics(pose)
    p0, p1 = S.pixel(pose, line[:2]), S.pixel(pose, line[2:4])
    length_px = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    if length_px < 4:
        return {"error": "the line is shorter than 4 pixels"}
    n = int(max(64, 4 * length_px))
    q0, q1 = (p0[0] * w / fw, p0[1] * h / fh), (p1[0] * w / fw, p1[1] * h / fh)
    profile = S.line_profile(lum, q0, q1, n, max(1, int(width)))
    tr = S.transition(profile)
    if tr is None:
        return {"error": "no bright-to-dark transition along the line: draw it across the shadow edge, "
                         "on one surface", "profile": [round(float(v), 4) for v in profile[::max(1, n // 64)]]}
    i90, i10 = tr
    step = 1 if i10 > i90 else -1

    def world(i):
        t = i / (n - 1.0)
        uv = (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))
        d = S.depth_at(pose, uv, depth=depth)
        return None if d is None else S.unproject(pose, uv, d)

    w90, w10 = world(i90), world(i10)
    if w90 is None or w10 is None:
        return {"error": "no usable depth under the penumbra's ends"}
    # The occluder: cast from the transition's middle toward the dark end; the first sample whose
    # ray hits sits just inside the shadow, so its hit is next to the occluder's edge.
    meshes = _meshes()
    occluder, start = None, None
    end = int(np.clip(i10 + step * max(4, abs(i10 - i90)), 0, n - 1))
    for i in range((i90 + i10) // 2, end + step, step):
        p = world(i)
        if p is None:
            continue
        t = S.first_hit(p, toward_sun, meshes, t_min=MIN_OCCLUDER_M) if meshes else None
        if t is not None:
            occluder, start = {"kind": "mesh", "distance_m": round(t, 3)}, p
            break
    if occluder is None:
        start = world((i90 + i10) // 2)
        for o in run.openings():
            t = S.opening_plane_hit(start, toward_sun, o) if start is not None else None
            if t is not None:
                occluder = {"kind": "opening", "distance_m": round(t, 3), "opening_id": str(o.get("id", ""))}
                break
    if occluder is None:
        return {"error": "nothing found toward the sun from the edge: the edge is not a sun shadow, "
                         "or the sun direction is wrong", "penumbra_m": round(float(np.linalg.norm(w10 - w90)), 4)}
    edge = start + occluder["distance_m"] * toward_sun
    # The shadow line's direction on the surface: across the drawn line, within the surface (a point
    # a few pixels to the side of the transition's middle, made perpendicular to the line).
    mid, off = (i90 + i10) // 2, max(3.0, float(width))
    t_mid = mid / (n - 1.0)
    uv_mid = (p0[0] + t_mid * (p1[0] - p0[0]), p0[1] + t_mid * (p1[1] - p0[1]))
    side_px = np.array([-(p1[1] - p0[1]), p1[0] - p0[0]]) / length_px * off
    d_side = S.depth_at(pose, (uv_mid[0] + side_px[0], uv_mid[1] + side_px[1]), depth=depth)
    d_mid = S.depth_at(pose, uv_mid, depth=depth)
    if d_side is None or d_mid is None:
        return {"error": "no usable depth beside the line's middle"}
    along_line = (w10 - w90) / max(float(np.linalg.norm(w10 - w90)), 1e-9)
    side = S.unproject(pose, (uv_mid[0] + side_px[0], uv_mid[1] + side_px[1]), d_side) - S.unproject(pose, uv_mid, d_mid)
    side -= (side @ along_line) * along_line
    if float(np.linalg.norm(side)) < 1e-6:
        return {"error": "the surface beside the line has no extent across it"}
    diam, theta = S.diameter_from_edge(w90, w10, edge, toward_sun, side / np.linalg.norm(side))
    return {"view": int(view), "sun": {"elevation_deg": el, "azimuth_deg": az},
            "penumbra_px": round(abs(i10 - i90) * length_px / (n - 1), 2),
            "penumbra_m": round(float(np.linalg.norm(w10 - w90)), 4), "penumbra_deg": theta,
            "occluder": occluder, "angular_diameter_deg": diam,
            "profile": [round(float(v), 4) for v in profile[::max(1, n // 64)]],
            "record": (f"record_sun.py --elevation_deg {el:.1f} --azimuth_deg {az:.1f} "
                       f"--angular_diameter_deg {diam:.2f}")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--view", type=int, required=True, help="the input view")
    ap.add_argument("--line", type=json.loads, required=True,
                    help="[u0, v0, u1, v1] across the shadow edge, in 0..1 of the frame (pixels when > 1)")
    ap.add_argument("--elevation_deg", type=float, default=None, help="the sun to cast toward (default: the recorded sun)")
    ap.add_argument("--azimuth_deg", type=float, default=None)
    ap.add_argument("--width", type=int, default=5, help="pixels across the band the profile averages")
    print(json.dumps(sun_sharpness_from_shadow(**vars(ap.parse_args())), default=str))


if __name__ == "__main__":
    main()
