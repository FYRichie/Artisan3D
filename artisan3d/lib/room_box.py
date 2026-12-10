"""The room's two boxes, read off the cameras' depth: the LIMIT box (`limit_box`, the deepest thing
any camera measured, widened to hold every camera) and the START box (`fit_start_box`, the inner
box whose six planes carry the most measured wall). Information for building the room: the walls
usually lie on the start box's planes, and nothing of the room lies beyond the limit.

Coordinate conventions (shared with the renderer): poses are GL camera-to-world (camera looks down
-Z, +Y up, +X right), depth maps are planar depth in metres, and the dataset's normal maps are
already world-space (read as stored).
"""

from __future__ import annotations

import numpy as np

import os

# The box fit's constants.
ERROR_REGION_AXIS_MIN = 0.85       # |n| on one axis above this -> an axis-aligned surface
START_BOX_MIN_SPAN_M = 1.0         # a start box thinner than this on any axis is degenerate
START_FREE_CELL_M = 0.15           # occupancy cell edge (m)
START_FREE_MAX_OUTSIDE_FRAC = 0.05 # a start box may have at most this share outside the room
START_PLANE_BIN_M = 0.05           # histogram bin for a candidate plane
START_PLANE_CELL_M = 0.10          # cell edge the measured AREA is counted in
START_PLANE_MAX_CANDIDATES = 3     # candidate planes considered per side
START_PLANE_MIN_AREA_FRAC = 0.15   # a candidate carries at least this share of its side's best
START_PLANE_TOL_M = 0.06           # points within this of a plane lie ON it
#: How far the LIMIT box reaches past the outermost camera eye on an axis where the cameras stand
#: outside the measured surfaces (nobody films with the lens against a wall).
CAMERA_MARGIN_M = 0.3


def _intrinsics_from_pose(pose: dict, W: int, H: int) -> tuple[float, float, float, float]:
    """(fx, fy, cx, cy) in pixels at resolution (W, H), from `intrinsics` (3x3), `fx/fy/cx/cy`, or
    `fov` (horizontal, radians; square pixels)."""
    if "intrinsics" in pose:
        K = np.array(pose["intrinsics"], dtype=np.float64).reshape(3, 3)
        return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if "fx" in pose:
        fx = float(pose["fx"])
        return fx, float(pose.get("fy", fx)), float(pose.get("cx", W / 2.0)), float(pose.get("cy", H / 2.0))
    fov_h = float(pose.get("fov", 1.2))
    fx = (W / 2.0) / np.tan(fov_h / 2.0)
    return fx, fx, W / 2.0, H / 2.0


def _load_npy(path: str) -> np.ndarray | None:
    if not path or not os.path.exists(path):
        return None
    try:
        return np.load(path).astype(np.float32)
    except Exception:  # noqa: BLE001
        return None


def _unproject_views(depth_paths, camera_poses, normal_paths=None, subsample: int = 8):
    """Every view's depth as world points, with the frames' own world normals beside them.

    Returns `(points Nx3, normals Nx3 | None, views_processed)`, or `(None, None, n)` when no view
    carried usable depth. Pixel (u, v, d) unprojects in GL camera space (image y down -> camera y
    up; the surface at z_cam = -d), then through c2w. Normal maps (`normal_paths`, else each pose's
    `normal_path`) are read as stored.
    """
    all_pts: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    views_processed = 0
    npaths = list(normal_paths or [])

    for i, (dpath, pose) in enumerate(zip(depth_paths, camera_poses)):
        depth = _load_npy(dpath)
        if depth is None:
            continue
        H, W = depth.shape[:2]
        fx, fy, cx, cy = _intrinsics_from_pose(pose, W, H)
        if "c2w_matrix" not in pose:
            continue
        c2w = np.array(pose["c2w_matrix"], dtype=np.float64).reshape(4, 4)

        us = np.arange(0, W, subsample)
        vs = np.arange(0, H, subsample)
        uu, vv = np.meshgrid(us, vs)
        uu, vv = uu.ravel(), vv.ravel()

        d = depth[vv, uu]
        valid = np.isfinite(d) & (d > 0)
        uu, vv, d = uu[valid], vv[valid], d[valid]
        if len(d) == 0:
            continue

        x_c = (uu - cx) * d / fx
        y_c = -(vv - cy) * d / fy
        z_c = -d
        pts_cam = np.stack([x_c, y_c, z_c, np.ones_like(d)], axis=0)  # (4, N)
        pts_world = (c2w @ pts_cam)[:3].T  # (N, 3)
        all_pts.append(pts_world)

        nrm_world = None
        npath = npaths[i] if i < len(npaths) else (pose.get("normal_path") or "")
        nmap = _load_npy(npath) if npath else None
        if nmap is not None and nmap.ndim == 3 and nmap.shape[2] >= 3 and nmap.shape[:2] == (H, W):
            nrm_world = nmap[vv, uu, :3].astype(np.float64)     # already world-space; no transform
            ln = np.linalg.norm(nrm_world, axis=1, keepdims=True)
            nrm_world = np.where(ln > 1e-6, nrm_world / np.maximum(ln, 1e-9), 0.0)
        all_nrm.append(nrm_world if nrm_world is not None
                       else np.zeros((len(d), 3), dtype=np.float64))
        views_processed += 1

    if not all_pts:
        return None, None, views_processed
    pts = np.concatenate(all_pts, axis=0)
    nrm = np.concatenate(all_nrm, axis=0)
    return pts, (nrm if np.any(np.linalg.norm(nrm, axis=1) > 0.5) else None), views_processed


#: How far into the room a surface may lie and still be a candidate for one SIDE of the box, as a
#: share of that axis's span. The two bands overlap, so a plane near the middle can serve either.
_SIDE_BAND = 0.6


def _carve_free_space(depth_paths, camera_poses, lim: dict, subsample: int = 8):
    """Two boolean grids over the limit box from the camera rays: FREE (a ray passed through the
    cell before its hit) and BEYOND (the cell lies past a ray's hit). A cell is outside the room
    when `beyond & ~free`; a cell no ray reached is neither.

    Returns `(free, beyond, origin, cell_m, shape)`; the grids are None when the grid would exceed
    40 M cells.
    """
    cell_m = max(float(START_FREE_CELL_M), 0.02)
    origin = np.array([lim["x_min"], lim["y_min"], lim["z_min"]], dtype=np.float64)
    far = np.array([lim["x_max"], lim["y_max"], lim["z_max"]], dtype=np.float64)
    shape = np.maximum(np.ceil((far - origin) / cell_m).astype(int), 1)
    if int(np.prod(shape)) > 40_000_000:
        return None, None, origin, cell_m, shape
    free = np.zeros(int(np.prod(shape)), dtype=bool)
    beyond = np.zeros(int(np.prod(shape)), dtype=bool)
    reach = float(np.linalg.norm(far - origin))
    n_steps = max(2, int(np.ceil(reach / cell_m)) + 1)
    steps = (np.arange(n_steps, dtype=np.float64) + 0.5) * cell_m
    margin = cell_m                       # a surface's own cell belongs to neither side

    for i, (dpath, pose) in enumerate(zip(depth_paths, camera_poses)):
        depth = _load_npy(dpath)
        if depth is None or "c2w_matrix" not in pose:
            continue
        H, W = depth.shape[:2]
        fx, fy, cx, cy = _intrinsics_from_pose(pose, W, H)
        c2w = np.array(pose["c2w_matrix"], dtype=np.float64).reshape(4, 4)
        eye, R = c2w[:3, 3], c2w[:3, :3]
        us = np.arange(0, W, subsample)
        vs = np.arange(0, H, subsample)
        uu, vv = np.meshgrid(us, vs)
        uu, vv = uu.ravel(), vv.ravel()
        d = depth[vv, uu].astype(np.float64)
        ok = np.isfinite(d) & (d > 0)
        uu, vv, d = uu[ok], vv[ok], d[ok]
        if len(d) == 0:
            continue
        # GL camera space: y up, forward -Z
        dirs_cam = np.stack([(uu - cx) / fx, -(vv - cy) / fy, -np.ones_like(d)], axis=1)
        dirs = dirs_cam @ R.T
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs = dirs / np.maximum(norms, 1e-9)
        # planar depth -> distance along the ray
        t_hit = d * norms[:, 0]
        # rays walked in chunks to bound memory
        for lo_i in range(0, len(t_hit), 4096):
            sl = slice(lo_i, lo_i + 4096)
            P = eye[None, None, :] + dirs[sl, None, :] * steps[None, :, None]
            idx = np.floor((P - origin) / cell_m).astype(np.int64)
            good = np.all((idx >= 0) & (idx < shape), axis=2)
            flat = ((idx[..., 0] * shape[1] + idx[..., 1]) * shape[2] + idx[..., 2])
            th = t_hit[sl][:, None]
            f = good & (steps[None, :] < th - margin)
            b = good & (steps[None, :] > th + margin)
            if f.any():
                free[flat[f]] = True
            if b.any():
                beyond[flat[b]] = True
    return free.reshape(shape), beyond.reshape(shape), origin, cell_m, shape


def _outside_fraction(box: dict, outside_grid, origin, cell_m, shape) -> float:
    """Share of a box's cells (cells whose CENTRE is in the box) the cameras placed outside the
    room. 0.0 when nothing was carved."""
    if outside_grid is None:
        return 0.0
    bmin = np.array([box["x_min"], box["y_min"], box["z_min"]], dtype=np.float64)
    bmax = np.array([box["x_max"], box["y_max"], box["z_max"]], dtype=np.float64)
    lo = np.ceil((bmin - origin) / cell_m - 0.5).astype(int)
    hi = np.floor((bmax - origin) / cell_m - 0.5).astype(int) + 1
    lo = np.clip(lo, 0, shape)
    hi = np.clip(hi, 0, shape)
    if np.any(hi <= lo):
        return 0.0
    sub = outside_grid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    return float(sub.mean()) if sub.size else 0.0


def _plane_candidates(coord: np.ndarray, cell_a: np.ndarray, cell_b: np.ndarray,
                      lo: float, hi: float) -> list:
    """The planes one side of the room could sit on: `[{value, area_m2}]`, largest area first.

    `coord` is each point's position along the side's axis and `cell_a`/`cell_b` its cell on the
    other two. A histogram finds the pile-ups; each kept candidate's value is the MEDIAN of its
    points within START_PLANE_TOL_M, and its area is the distinct cells within that tolerance times
    the cell area. Candidates are taken peak-first, each suppressing everything within a tolerance;
    at most START_PLANE_MAX_CANDIDATES, and none below START_PLANE_MIN_AREA_FRAC of the best area.
    """
    if coord.size == 0 or not np.isfinite([lo, hi]).all() or hi <= lo:
        return []
    bin_m = max(float(START_PLANE_BIN_M), 1e-3)
    tol = max(float(START_PLANE_TOL_M), bin_m)
    cell_area = max(float(START_PLANE_CELL_M), 1e-3) ** 2

    n_bins = int(np.ceil((hi - lo) / bin_m)) + 1
    if n_bins <= 0 or n_bins > 100_000:
        return []
    idx = np.clip(((coord - lo) / bin_m).astype(np.int64), 0, n_bins - 1)
    # count each (cell, bin) once: pack both cell indices and the bin into one key
    ca = (cell_a - cell_a.min()).astype(np.int64)
    cb = (cell_b - cell_b.min()).astype(np.int64)
    span_a, span_b = int(ca.max()) + 1, int(cb.max()) + 1
    if span_a <= 0 or span_b <= 0 or span_a * span_b > 2 ** 40:
        return []
    cell_key = ca * span_b + cb
    uniq = np.unique(idx * (span_a * span_b) + cell_key)
    per_bin = np.bincount((uniq // (span_a * span_b)).astype(np.int64),
                          minlength=n_bins).astype(np.float64)

    # rank each bin by the cells within a tolerance of it (only orders the search)
    half = max(1, int(round(tol / bin_m)))
    rank = np.convolve(per_bin, np.ones(2 * half + 1, dtype=np.float64), mode="same")

    want = max(1, int(START_PLANE_MAX_CANDIDATES))
    out: list[dict] = []
    taken = np.zeros(n_bins, dtype=bool)
    centres = lo + (np.arange(n_bins) + 0.5) * bin_m
    # a probe with no points near it spends no candidate slot
    for _ in range(4 * want + 8):
        if len(out) >= want:
            break
        scores = np.where(taken, -1.0, rank)
        b = int(np.argmax(scores))
        if scores[b] <= 0.0:
            break
        near = np.abs(coord - centres[b]) <= tol
        if not near.any():
            taken[b] = True
            continue
        value = float(np.median(coord[near]))
        on = np.abs(coord - value) <= tol
        area = float(np.unique(cell_key[on]).size) * cell_area
        taken |= np.abs(centres - value) <= tol
        out.append({"value": round(value, 4), "area_m2": round(area, 3)})
    out.sort(key=lambda c: -c["area_m2"])
    # the area floor is read off the measured areas, after ranking
    if out:
        floor = out[0]["area_m2"] * float(START_PLANE_MIN_AREA_FRAC)
        out = [c for c in out if c["area_m2"] >= floor]
    return out


def fit_start_box(depth_paths, camera_poses, normal_paths=None, limit: dict | None = None,
                  subsample: int = 8) -> dict:
    """The room the stage STARTS from: the box whose six planes carry the most measured wall.

    Per side, points whose normal is perpendicular to that axis (|n_axis| >= ERROR_REGION_AXIS_MIN;
    every point when there are no normal maps) and that lie within _SIDE_BAND of that side vote for
    plane candidates (`_plane_candidates`). All combinations are searched: a box is eligible when
    at most START_FREE_MAX_OUTSIDE_FRAC of it lies outside the room (`_carve_free_space`) and it
    spans START_BOX_MIN_SPAN_M on every axis; the winner holds the most CAMERAS, then the most
    measured area.

    `limit` bounds every candidate (default: the points' 0.5/99.5 percentiles). A side with no
    measured plane falls back to the limit's; with no eligible box the limit is returned whole.

    Returns {x_min .. z_max, fitted (False when the limit was returned), planes: {side: [...]},
    n_cameras_inside, n_cameras_total, measured_area_m2, n_boxes_inside_room, n_boxes_considered,
    views_processed, note} | {error, ...}.
    """
    keys = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
    lim = {k: float(limit[k]) for k in keys} if limit and all(k in (limit or {}) for k in keys) else None

    pts, nrm, views_processed = _unproject_views(depth_paths, camera_poses, normal_paths, subsample)
    if pts is None:
        return {"error": "No valid depth data found", "views_processed": views_processed,
                **(lim or {})}
    if lim is None:
        lim = {}
        for a, nm in enumerate(("x", "y", "z")):
            lim[f"{nm}_min"] = float(np.percentile(pts[:, a], 0.5))
            lim[f"{nm}_max"] = float(np.percentile(pts[:, a], 99.5))
    # nothing outside the limit votes for a plane
    inb = np.ones(len(pts), dtype=bool)
    for a, nm in enumerate(("x", "y", "z")):
        inb &= (pts[:, a] >= lim[f"{nm}_min"]) & (pts[:, a] <= lim[f"{nm}_max"])
    pts = pts[inb]
    nrm = nrm[inb] if nrm is not None else None
    if len(pts) == 0:
        return {**{k: round(float(lim[k]), 3) for k in keys}, "fitted": False,
                "views_processed": views_processed, "planes": {},
                "note": "no measured point lies inside the limit box — the limit is the start."}

    cell = max(float(START_PLANE_CELL_M), 1e-3)
    cells = np.floor(pts / cell).astype(np.int64)
    eyes = []
    for pose in (camera_poses or []):
        try:
            eyes.append(np.array(pose["c2w_matrix"], dtype=np.float64).reshape(4, 4)[:3, 3])
        except Exception:                                                      # noqa: BLE001
            continue
    eyes_arr = np.stack(eyes) if eyes else np.zeros((0, 3), dtype=np.float64)

    sides, planes_out = [], {}
    for a, nm in enumerate(("x", "y", "z")):
        other = [k for k in (0, 1, 2) if k != a]
        lo_a, hi_a = float(lim[f"{nm}_min"]), float(lim[f"{nm}_max"])
        span = max(hi_a - lo_a, 1e-6)
        if nrm is not None:
            # perpendicular to this axis; which SIDE it serves is read from where it lies
            perp = np.abs(nrm[:, a]) >= float(ERROR_REGION_AXIS_MIN)
        else:
            perp = np.ones(len(pts), dtype=bool)
        for side in ("min", "max"):
            near = (pts[:, a] <= lo_a + _SIDE_BAND * span if side == "min"
                    else pts[:, a] >= hi_a - _SIDE_BAND * span)
            sel = perp & near
            cands = _plane_candidates(pts[sel, a], cells[sel, other[0]], cells[sel, other[1]],
                                      lim[f"{nm}_min"], lim[f"{nm}_max"]) if sel.any() else []
            if not cands:
                cands = [{"value": float(lim[f"{nm}_{side}"]), "area_m2": 0.0}]
            sides.append((a, side, f"{nm}_{side}", cands))
            planes_out[f"{nm}_{side}"] = cands

    free, beyond, g_origin, g_cell, g_shape = _carve_free_space(depth_paths, camera_poses, lim,
                                                                subsample)
    outside = (beyond & ~free) if (free is not None and beyond is not None) else None
    max_out = float(START_FREE_MAX_OUTSIDE_FRAC)

    import itertools

    best, best_score, n_free, n_tried = None, None, 0, 0
    for combo in itertools.product(*[c for _a, _s, _k, c in sides]):
        box = {sides[i][2]: float(combo[i]["value"]) for i in range(6)}
        spans = [box[f"{nm}_max"] - box[f"{nm}_min"] for nm in ("x", "y", "z")]
        if min(spans) < float(START_BOX_MIN_SPAN_M):
            continue
        n_tried += 1
        out_frac = _outside_fraction(box, outside, g_origin, g_cell, g_shape)
        if out_frac > max_out:
            continue
        n_free += 1
        if len(eyes_arr):
            lo = np.array([box["x_min"], box["y_min"], box["z_min"]])
            hi = np.array([box["x_max"], box["y_max"], box["z_max"]])
            n_in = int(np.all((eyes_arr >= lo) & (eyes_arr <= hi), axis=1).sum())
        else:
            n_in = 0
        area = sum(float(c["area_m2"]) for c in combo)
        score = (n_in, area)
        if best_score is None or score > best_score:
            best, best_score = box, score

    if best is None:
        why = (f"no candidate box spans {START_BOX_MIN_SPAN_M} m on every axis"
               if not n_tried else
               f"none of the {n_tried} candidate boxes stays inside the room "
               f"(over {max_out:.0%} of every one reads as space behind a measured surface)")
        return {**{k: round(float(lim[k]), 3) for k in keys}, "fitted": False,
                "planes": planes_out, "views_processed": views_processed,
                "n_cameras_total": len(eyes_arr),
                "n_cameras_inside": len(eyes_arr),
                "note": f"{why} — the limit box is the start."}

    n_inside, area = best_score
    return {
        **{k: round(float(best[k]), 3) for k in keys},
        "fitted": True,
        "planes": planes_out,
        "n_cameras_inside": int(n_inside),
        "n_cameras_total": int(len(eyes_arr)),
        "measured_area_m2": round(float(area), 2),
        "n_boxes_inside_room": int(n_free),
        "n_boxes_considered": int(n_tried),
        "views_processed": views_processed,
        "note": (
            f"START box over {views_processed} views: the largest box the cameras place INSIDE "
            f"the room ({n_free} of {n_tried} candidates were), on the planes carrying the most "
            f"measured wall ({area:.1f} m2 between them), holding {n_inside}/{len(eyes_arr)} "
            f"cameras."
        ),
    }


def limit_box(depth_paths, camera_poses, subsample: int = 8) -> dict:
    """The room's LIMIT box: the 0.5th / 99.5th percentile of the world points per axis (a noise
    guard, not a margin), widened to hold every camera eye with CAMERA_MARGIN_M (a room cannot end
    in front of the camera that filmed it).

    Returns {x_min .. z_max, views_processed, total_points, widened_to_cameras, note} | {error}.
    """
    pts, _nrm, views_processed = _unproject_views(depth_paths, camera_poses, None, subsample)
    if pts is None:
        return {"error": "No valid depth data found", "views_processed": views_processed}

    # the half-percent is a noise guard against stray monocular-depth pixels, not a margin
    def _outer(values: np.ndarray) -> tuple[float, float]:
        return float(np.percentile(values, 0.5)), float(np.percentile(values, 99.5))

    lims = [list(_outer(pts[:, a])) for a in range(3)]
    eyes = np.array([np.asarray(p["c2w_matrix"], float).reshape(4, 4)[:3, 3]
                     for p in camera_poses if "c2w_matrix" in p]).reshape(-1, 3)
    widened = []
    for a, name in enumerate("xyz" if len(eyes) else ""):
        lo, hi = eyes[:, a].min() - CAMERA_MARGIN_M, eyes[:, a].max() + CAMERA_MARGIN_M
        if lo < lims[a][0]:
            widened.append(f"{name}_min {lims[a][0]:.3f} -> {lo:.3f}")
            lims[a][0] = lo
        if hi > lims[a][1]:
            widened.append(f"{name}_max {lims[a][1]:.3f} -> {hi:.3f}")
            lims[a][1] = hi
    (x_min, x_max), (y_min, y_max), (z_min, z_max) = lims

    return {
        "x_min": round(x_min, 3),
        "x_max": round(x_max, 3),
        "y_min": round(y_min, 3),
        "y_max": round(y_max, 3),
        "z_min": round(z_min, 3),
        "z_max": round(z_max, 3),
        "views_processed": views_processed,
        "total_points": int(len(pts)),
        "widened_to_cameras": widened,
        "note": (
            f"The room's LIMIT box from {len(pts):,} world-space points across "
            f"{views_processed} views (subsample={subsample}). The 0.5th/99.5th percentiles "
            "themselves, with no outward margin: every plane of it is a surface some camera "
            "measured, unless widened_to_cameras names a side moved out to hold the cameras. "
            "The START box (fit_start_box) lies inside it."
        ),
    }

