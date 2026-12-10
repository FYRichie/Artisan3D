"""The sun as its own source (`env.sun` in lighting/lighting.json), and the geometry the sun tools
share. `lib/lighting.set_sun` is the only writer of the record; this module only reads and measures.

The environment map carries the sky; it cannot carry a sun (an estimated map's brightest texel is a
few times the sky, the real sun 10^4 to 10^5 times it). So the sun is three parameters, each with a
tool that measures it:

    env.sun = {"direction": [x, y, z],        unit vector, the way the light TRAVELS (world, +Z up)
               "angular_diameter_deg": float, the disc's size (0.53 for the real sun)
               "irradiance": [r, g, b],       W/m^2 on a surface facing it
               "elevation_deg", "azimuth_deg", "method", "note"}
    env.sun = {"none": "<why>"}               a decided absence (overcast, no opening faces it)

Azimuth is measured from world +X toward +Y, elevation above the horizon (world +Z up).

    direction_from_angles(el, az) / angles_of(direction)
    sun_of(env) / is_none(env) / decided(env) / validate(sun) / normalised(sun)
    intrinsics(pose), pixel(pose, uv), depth_map(pose), depth_at(pose, uv), unproject(pose, uv, d)
    frame_linear(pose), luminance(rgb)
    opening_cone(point, opening), opening_plane_hit(origin, direction, opening)
    first_hit(origin, direction, meshes, t_min)
    line_profile(img, p0, p1, n, width), transition(profile),
    diameter_from_edge(p90, p10, edge, toward_sun, along_shadow)

numpy only; renderers are imported by the tools that need them.
"""
from __future__ import annotations

import math
import os

import numpy as np

#: The real sun's angular diameter, the default disc.
DEFAULT_ANGULAR_DIAMETER_DEG = 0.53
MAX_ANGULAR_DIAMETER_DEG = 30.0
#: The 10%..90% transition of a straight shadow edge under a uniform disc spans this share of the
#: disc's angular diameter (the visible share of a disc cut by a line reaches 0.9 at 0.687 radii
#: past its centre).
EDGE_10_90 = 0.687
#: A linear value at or above this reads as clipped in an 8-bit sRGB frame (250/255 -> 0.95).
CLIP_LINEAR = 0.95


def direction_from_angles(elevation_deg: float, azimuth_deg: float) -> list[float]:
    """The direction the light travels for a sun at this elevation and azimuth (unit vector)."""
    el, az = math.radians(float(elevation_deg)), math.radians(float(azimuth_deg))
    s = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
    return [round(-v, 6) for v in s]


def angles_of(direction) -> tuple[float, float]:
    """(elevation_deg, azimuth_deg) of the sun a travel direction points away from."""
    d = -np.asarray(direction, dtype=float)[:3]
    n = float(np.linalg.norm(d))
    if n <= 0:
        return 0.0, 0.0
    d = d / n
    return (round(math.degrees(math.asin(float(np.clip(d[2], -1, 1)))), 3),
            round(math.degrees(math.atan2(float(d[1]), float(d[0]))) % 360.0, 3))


def angle_between_deg(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(a @ b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def sun_of(env: dict | None) -> dict | None:
    """The recorded sun with a direction, else None (absent or decided none)."""
    s = (env or {}).get("sun")
    return s if isinstance(s, dict) and s.get("direction") is not None else None


def is_none(env: dict | None) -> bool:
    s = (env or {}).get("sun")
    return isinstance(s, dict) and "none" in s and s.get("direction") is None


def decided(env: dict | None) -> bool:
    return sun_of(env) is not None or is_none(env)


def validate(sun: dict) -> str:
    """Why this sun record cannot stand, or ""."""
    try:
        d = np.asarray(sun.get("direction"), dtype=float).reshape(3)
    except (TypeError, ValueError):
        return "direction must be three numbers"
    if not np.isfinite(d).all() or float(np.linalg.norm(d)) < 1e-6:
        return "direction must be a finite, non-zero vector"
    if -d[2] <= 0:
        return (f"the sun is below the horizon (elevation {angles_of(d)[0]:.1f} deg): the direction "
                f"is the way the light travels, so a sun above the room travels DOWN (z < 0)")
    try:
        diam = float(sun.get("angular_diameter_deg", 0) or 0)
    except (TypeError, ValueError):
        return "angular_diameter_deg must be a number"
    if not (0.0 < diam <= MAX_ANGULAR_DIAMETER_DEG):
        return f"angular_diameter_deg must be in (0, {MAX_ANGULAR_DIAMETER_DEG:g}], got {diam}"
    irr = sun.get("irradiance")
    if irr is not None:
        try:
            a = np.asarray(irr, dtype=float).reshape(3)
        except (TypeError, ValueError):
            return "irradiance must be three numbers"
        if not np.isfinite(a).all() or (a < 0).any():
            return "irradiance must be finite and non-negative"
    return ""


def normalised(sun: dict) -> dict:
    """The record as stored: unit direction, its angles, the diameter and irradiance as floats."""
    d = np.asarray(sun["direction"], dtype=float).reshape(3)
    d = d / np.linalg.norm(d)
    el, az = angles_of(d)
    out = {"direction": [round(float(v), 6) for v in d], "elevation_deg": el, "azimuth_deg": az,
           "angular_diameter_deg": round(float(sun["angular_diameter_deg"]), 4)}
    if sun.get("irradiance") is not None:
        out["irradiance"] = [round(float(v), 6) for v in np.asarray(sun["irradiance"], float)[:3]]
    for k in ("method", "note"):
        if sun.get(k):
            out[k] = str(sun[k])
    return out


# ── frames: pixels, depth, linear light (input.json poses: c2w OpenGL, horizontal fov) ───────────

def intrinsics(pose: dict) -> tuple[float, float, float, float, int, int]:
    """(fx, fy, cx, cy, W, H) in the frame's pixels."""
    w, h = int(pose.get("width") or 1024), int(pose.get("height") or 768)
    if "intrinsics" in pose:
        k = np.asarray(pose["intrinsics"], dtype=float).reshape(3, 3)
        return float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]), w, h
    fx = (w / 2.0) / math.tan(float(pose.get("fov") or math.radians(60.0)) / 2.0)
    return fx, fx, w / 2.0, h / 2.0, w, h


def pixel(pose: dict, uv) -> tuple[float, float]:
    """A pick as pixel coordinates: `[u, v]` in 0..1 of the frame, or pixels when either is > 1."""
    _, _, _, _, w, h = intrinsics(pose)
    u, v = float(uv[0]), float(uv[1])
    if u <= 1.0 and v <= 1.0:
        u, v = u * w, v * h
    return u, v


def depth_map(pose: dict):
    """(H, W) planar depth in metres, NaN/0 where none; None without a readable depth file."""
    p = str(pose.get("depth_path") or "")
    if not (p and os.path.exists(p)):
        return None
    from artisan3d.forkable.shared import cross_view_ref as cvr
    try:
        return cvr.load_depth(p)
    except Exception:  # noqa: BLE001 — an unreadable depth file is no depth
        return None


def depth_at(pose: dict, uv, radius: int = 2, depth=None) -> float | None:
    """Median valid depth (m) in a small window around a pick; None without usable depth."""
    depth = depth_map(pose) if depth is None else depth
    if depth is None:
        return None
    _, _, _, _, w, h = intrinsics(pose)
    u, v = pixel(pose, uv)
    dh, dw = depth.shape[:2]
    x, y = int(u * dw / float(w)), int(v * dh / float(h))
    win = depth[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
    win = win[np.isfinite(win) & (win > 0)]
    return float(np.median(win)) if win.size else None


def unproject(pose: dict, uv, d: float) -> np.ndarray:
    """The world point under a pick at planar depth `d` (OpenGL camera: -Z forward, +Y up)."""
    fx, fy, cx, cy, _, _ = intrinsics(pose)
    u, v = pixel(pose, uv)
    cam = np.array([(u - cx) * d / fx, -(v - cy) * d / fy, -d, 1.0])
    return (np.asarray(pose["c2w_matrix"], dtype=float).reshape(4, 4) @ cam)[:3]


def frame_linear(pose: dict) -> np.ndarray | None:
    """The frame as linear RGB in 0..1 (sRGB decoded), or None when it cannot be read."""
    from PIL import Image
    p = str(pose.get("rgb_path") or "")
    if not (p and os.path.exists(p)):
        return None
    x = np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


# ── the opening a patch is lit through (openings.json: contour_world, a planar polygon) ──────────

def _contour(opening: dict) -> np.ndarray | None:
    c = np.asarray(opening.get("contour_world") or [], dtype=float)
    return c if c.ndim == 2 and c.shape[0] >= 3 and c.shape[1] == 3 else None


def _dense(contour: np.ndarray, per_edge: int = 32) -> np.ndarray:
    """The outline sampled along its edges (an edge's highest point can lie between its ends)."""
    t = np.linspace(0.0, 1.0, per_edge, endpoint=False)[:, None]
    nxt = np.roll(contour, -1, axis=0)
    return np.concatenate([a + t * (b - a) for a, b in zip(contour, nxt)])


def opening_cone(point: np.ndarray, opening: dict) -> dict | None:
    """From a sunlit world point, the sun directions consistent with light entering through this
    opening: toward the opening's centre (as a travel direction), and the cone its outline
    subtends as elevation and azimuth ranges. None without an outline."""
    contour = _contour(opening)
    if contour is None:
        return None
    point = np.asarray(point, float)
    centre = (contour.min(axis=0) + contour.max(axis=0)) / 2.0
    to_centre = centre - point
    if float(np.linalg.norm(to_centre)) < 1e-6:
        return None
    el_c, az_c = angles_of(-to_centre)
    els, rel = [], []
    for p in _dense(contour):
        el, az = angles_of(-(p - point))
        els.append(el)
        rel.append(((az - az_c + 180.0) % 360.0) - 180.0)       # azimuth wraps at 360
    return {"opening_id": str(opening.get("id", "")), "wall": opening.get("wall"),
            "centre": [round(float(v), 3) for v in centre],
            "direction": direction_from_angles(el_c, az_c),
            "elevation_deg": el_c, "azimuth_deg": az_c,
            "cone": {"elevation_deg": [round(min(els), 2), round(max(els), 2)],
                     "azimuth_deg": [round((az_c + min(rel)) % 360.0, 2),
                                     round((az_c + max(rel)) % 360.0, 2)]},
            "distance_m": round(float(np.linalg.norm(to_centre)), 3)}


def opening_plane_hit(origin, direction, opening: dict) -> float | None:
    """Distance along `direction` from `origin` to this opening's plane when the ray crosses the
    plane within 5 cm of the outline (or inside it); None otherwise."""
    contour = _contour(opening)
    if contour is None:
        return None
    origin, direction = np.asarray(origin, float), np.asarray(direction, float)
    centre = contour.mean(axis=0)
    _, _, vt = np.linalg.svd(contour - centre)
    a, b, normal = vt
    denom = float(normal @ direction)
    if abs(denom) < 1e-9:
        return None
    t = float(normal @ (centre - origin)) / denom
    if t <= 1e-6:
        return None
    q = origin + t * direction - centre
    poly = np.c_[(contour - centre) @ a, (contour - centre) @ b]
    x = np.array([q @ a, q @ b])
    return t if _in_polygon(x, poly) or _polygon_distance(x, poly) <= 0.05 else None


def _in_polygon(x, poly) -> bool:
    inside, n = False, len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if (y0 > x[1]) != (y1 > x[1]) and x[0] < x0 + (x[1] - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _polygon_distance(x, poly) -> float:
    best = np.inf
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        e = q - p
        s = float(np.clip((x - p) @ e / max(float(e @ e), 1e-12), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(x - (p + s * e))))
    return best


def first_hit(origin, direction, meshes, t_min: float = 1e-4) -> float | None:
    """Distance (> t_min) to the nearest triangle a ray hits over [(V, F), ...] (both sides), or None."""
    o, d = np.asarray(origin, float), np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    best = None
    for V, F in meshes:
        V, F = np.asarray(V, float), np.asarray(F, np.int64)
        if not len(F):
            continue
        v0, e1, e2 = V[F[:, 0]], V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
        p = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, p)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - v0
        u = np.einsum("ij,ij->i", s, p) * inv
        q = np.cross(s, e1)
        v = (q @ d) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > t_min)
        if hit.any():
            m = float(t[hit].min())
            best = m if best is None else min(best, m)
    return best


# ── a shadow edge ────────────────────────────────────────────────────────────────────────────────

def line_profile(img: np.ndarray, p0, p1, n: int = 96, width: int = 1) -> np.ndarray:
    """`n` bilinear samples of a 2-D image along the pixel segment p0 -> p1, each the mean over
    `width` parallel lines one pixel apart (a band across the edge, which averages frame noise)."""
    h, w = img.shape[:2]
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    along = p1 - p0
    side = np.array([-along[1], along[0]]) / max(float(np.linalg.norm(along)), 1e-9)
    out = np.zeros(n)
    offs = np.arange(width) - (width - 1) / 2.0
    for o in offs:
        us = np.linspace(p0[0], p1[0], n) + o * side[0]
        vs = np.linspace(p0[1], p1[1], n) + o * side[1]
        x0 = np.clip(np.floor(us).astype(int), 0, w - 2)
        y0 = np.clip(np.floor(vs).astype(int), 0, h - 2)
        fx, fy = np.clip(us - x0, 0, 1), np.clip(vs - y0, 0, 1)
        out += ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1]
                + (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])
    return out / len(offs)


def transition(profile, lo: float = 0.1, hi: float = 0.9) -> tuple[int, int] | None:
    """Indices (last sample at or above `hi`, first sample past it at or below `lo`) of a profile
    read from its bright end toward its dark end, in the profile's own order. None when the
    profile has no range or no such crossing."""
    p = np.asarray(profile, dtype=float)
    if p.size < 4 or not np.isfinite(p).all():
        return None
    rng = float(p.max() - p.min())
    if rng <= 1e-6:
        return None
    q = (p - p.min()) / rng
    flip = q[0] < q[-1]
    if flip:
        q = q[::-1]
    above_hi, below_lo = np.flatnonzero(q >= hi), np.flatnonzero(q <= lo)
    if above_hi.size == 0 or below_lo.size == 0:
        return None
    i_hi = int(above_hi.max())
    after = below_lo[below_lo > i_hi]
    if after.size == 0:
        return None
    i_lo = int(after.min())
    if flip:
        return p.size - 1 - i_hi, p.size - 1 - i_lo
    return i_hi, i_lo


def diameter_from_edge(p90, p10, edge, toward_sun, along_shadow) -> tuple[float, float]:
    """(angular diameter deg, penumbra angle deg) of the uniform disc whose shadow edge goes from
    90% to 10% light between world points `p90` and `p10`, cast by the occluder edge at `edge`.

    The occluder edge, its shadow line on the surface (`along_shadow`) and the sun's centre ray all
    lie in one plane; the disc's light fades as the ray tilts out of that plane, so the penumbra is
    the difference of the two points' angles out of it, seen from the edge."""
    t = np.asarray(toward_sun, float)
    n = np.cross(t / np.linalg.norm(t), np.asarray(along_shadow, float))
    n = n / max(float(np.linalg.norm(n)), 1e-12)

    def tilt(p):
        v = np.asarray(p, float) - np.asarray(edge, float)
        return math.degrees(math.asin(float(np.clip(n @ v / max(float(np.linalg.norm(v)), 1e-12), -1, 1))))

    theta = abs(tilt(p90) - tilt(p10))
    return round(theta / EDGE_10_90, 3), round(theta, 3)
