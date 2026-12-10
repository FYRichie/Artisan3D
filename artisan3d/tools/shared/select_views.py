"""View selection: which input views see a target, and the fewest that cover it.

A target becomes world sample bins. A bin is SEEN in a frame when it projects inside the image,
the frame's depth agrees there, and (when the bin has a normal) the camera faces it. Coverage is
the fraction of bins seen; facing the mean front-ness; sharpness the Laplacian variance under the
target. Reprojection only, no rendering.

Targets: room | wall:<part_id> | opening:<id> | object:<instance_id> | box:x0,y0,z0,x1,y1,z1
"""

from __future__ import annotations

import argparse

import json
import os
from typing import Optional

import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from artisan3d.lib import run  # noqa: E402

#: |rendered - input| depth at or under this counts as the same surface.
MATCH_DEPTH_TOL_M = 0.05
#: How many views the working set holds (0 = every posed view).
WORKING_VIEWS = 0


_NEAR_M = 0.05              # minimum camera depth
_FACING_MIN = 0.12          # |cos| below this is edge-on
_ROOM_VOXEL_M = 0.30        # scene-cloud bin size when the room is not partitioned
_PLANE_BIN_M = 0.35         # grid step on a plane (wall, opening, box face)
_MAX_BINS = 4000
_GAP_DEG = 20.0             # two picks must differ by this much in heading
_GAP_M = 0.30               # or this much in position
_COS_GAP = float(np.cos(np.radians(_GAP_DEG)))
_SHEET_COLS = 3
_SHEET_TILE = 420


def _views_dir() -> str:
    d = run.path("views")
    os.makedirs(d, exist_ok=True)
    return d


def _read_json(path: str, default):
    try:
        if path and os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    except (OSError, json.JSONDecodeError):
        pass
    return default


def scene_views() -> list:
    """The run's input views (input.json's camera_poses, each with its frame as rgb_path); []
    before the run is prepared."""
    return run.views()


def _posed(scene: list) -> list:
    """Indices of views that carry a pose and a depth map."""
    out = []
    for i, v in enumerate(scene):
        if not isinstance(v, dict):
            continue
        if v.get("c2w_matrix") is None and v.get("pose") is None:
            continue
        if not v.get("depth_path"):
            continue
        out.append(i)
    return out


_PARTS_MEMO: dict = {}


def room_partition() -> list:
    """The room's parts (background/parts.json). [] when there is no room or no partition yet.
    Memoised on the mesh file's identity."""
    mesh = run.path("room")
    if not mesh or not os.path.exists(mesh):
        return []
    try:
        key = (os.path.abspath(mesh), os.stat(mesh).st_mtime_ns, os.stat(mesh).st_size)
    except OSError:
        return []
    if key in _PARTS_MEMO:
        return _PARTS_MEMO[key]
    parts = run.parts()
    _PARTS_MEMO.clear()
    _PARTS_MEMO[key] = parts
    return parts


def _grid_on_plane(centre, u_axis, v_axis, u_half, v_half, step) -> np.ndarray:
    """Sample points across a rectangle in the plane (centre, u_axis, v_axis)."""
    nu = max(1, int(round(2.0 * u_half / max(step, 1e-6))))
    nv = max(1, int(round(2.0 * v_half / max(step, 1e-6))))
    us = (np.arange(nu) + 0.5) / nu * 2.0 * u_half - u_half
    vs = (np.arange(nv) + 0.5) / nv * 2.0 * v_half - v_half
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    pts = (np.asarray(centre, float)[None, :]
           + uu.reshape(-1, 1) * np.asarray(u_axis, float)[None, :]
           + vv.reshape(-1, 1) * np.asarray(v_axis, float)[None, :])
    return pts


def _basis_for(normal) -> tuple:
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) + 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u) + 1e-12
    v = np.cross(n, u)
    return n, u, v


def _part_bins(part: dict, step: float = _PLANE_BIN_M) -> tuple:
    """Sample points + normals over one room part's own extent."""
    n, u, v = _basis_for(part.get("normal") or [0.0, 0.0, 1.0])
    lo = np.asarray(part.get("aabb_min") or [0, 0, 0], float)
    hi = np.asarray(part.get("aabb_max") or [0, 0, 0], float)
    centre = np.asarray(part.get("centroid") or ((lo + hi) / 2.0), float)
    # Half-extents of the part's box measured along the in-plane axes.
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])], float) - centre[None, :]
    u_half = float(np.abs(corners @ u).max()) or 0.2
    v_half = float(np.abs(corners @ v).max()) or 0.2
    pts = _grid_on_plane(centre, u, v, u_half, v_half, step)
    return pts, np.repeat(n[None, :], len(pts), axis=0)


def _rect_bins(contour, step: float = _PLANE_BIN_M) -> tuple:
    """Sample points + normal over a recorded opening's contour (a world rectangle)."""
    c = np.asarray(contour, float)
    if c.ndim != 2 or c.shape[0] < 3:
        return np.zeros((0, 3)), np.zeros((0, 3))
    centre = c.mean(axis=0)
    d = c - centre[None, :]
    # The contour's plane normal is the least-varying direction.
    _, _, vt = np.linalg.svd(d, full_matrices=False)
    n, u, v = _basis_for(vt[-1])
    u_half = float(np.abs(d @ u).max()) or 0.1
    v_half = float(np.abs(d @ v).max()) or 0.1
    pts = _grid_on_plane(centre, u, v, u_half, v_half, step)
    return pts, np.repeat(n[None, :], len(pts), axis=0)


def _box_bins(lo, hi, step: float = _PLANE_BIN_M) -> tuple:
    """Sample points + normals over the six faces of a world box."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    centre, half = (lo + hi) / 2.0, np.maximum((hi - lo) / 2.0, 1e-3)
    pts, nrm = [], []
    for axis in range(3):
        for sgn in (-1.0, 1.0):
            n = np.zeros(3)
            n[axis] = sgn
            others = [a for a in range(3) if a != axis]
            u, v = np.zeros(3), np.zeros(3)
            u[others[0]], v[others[1]] = 1.0, 1.0
            c = centre.copy()
            c[axis] = centre[axis] + sgn * half[axis]
            p = _grid_on_plane(c, u, v, half[others[0]], half[others[1]], step)
            pts.append(p)
            nrm.append(np.repeat(n[None, :], len(p), axis=0))
    return np.concatenate(pts), np.concatenate(nrm)


def _voxelise(pts: np.ndarray, voxel: float, cap: int) -> np.ndarray:
    """One representative point per occupied voxel, subsampled deterministically to `cap`."""
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / max(voxel, 1e-6)).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    out = pts[np.sort(first)]
    if len(out) > cap:
        out = out[np.linspace(0, len(out) - 1, cap).astype(int)]
    return out


def _scene_cloud_bins(scene: list, idxs: list) -> np.ndarray:
    """The scene's own unprojected depth from every view, voxelised. Used when there is no room
    partition."""
    from artisan3d.forkable.shared import cross_view_ref as cvr

    per_view = max(1, int(20000 / max(1, len(idxs))))
    chunks = []
    for i in idxs:
        pose = scene[i]
        try:
            depth = cvr.load_depth(pose["depth_path"])
        except Exception:
            continue
        H, W = depth.shape[:2]
        stride = max(1, int(np.sqrt(max(1.0, (H * W) / float(per_view)))))
        mask = np.zeros((H, W), bool)
        mask[::stride, ::stride] = True
        mask &= np.isfinite(depth) & (depth > _NEAR_M)
        if not mask.any():
            continue
        try:
            pts = cvr.unproject(mask, depth, cvr.intrinsics(pose, H, W), cvr.c2w(pose))
        except Exception:
            continue
        if len(pts):
            chunks.append(pts)
    if not chunks:
        return np.zeros((0, 3))
    return _voxelise(np.concatenate(chunks), _ROOM_VOXEL_M, _MAX_BINS)


def _instance_bins(instance: dict, scene: list) -> np.ndarray:
    """An instance's world points: its placed mesh if it has one, else its masks + depth."""
    from artisan3d.forkable.shared import cross_view_ref as cvr

    mesh_path, transform = instance.get("mesh_path"), instance.get("transform")
    if mesh_path and transform and instance.get("placed") and os.path.exists(mesh_path):
        try:
            import trimesh

            m = trimesh.load(mesh_path, force="mesh", process=False)
            v = np.asarray(m.vertices, float)
            T = np.asarray(transform, float).reshape(4, 4)
            world = (T[:3, :3] @ v.T).T + T[:3, 3][None, :]
            return _voxelise(world, _PLANE_BIN_M / 2.0, _MAX_BINS)
        except Exception:
            pass
    chunks = []
    for m in instance.get("masks") or []:
        vi, mask_path = m.get("view_idx"), m.get("mask_path")
        if vi is None or not (0 <= vi < len(scene)) or not mask_path:
            continue
        pose = scene[vi]
        try:
            mask = cvr.load_mask(mask_path)
            depth = cvr.load_depth(pose["depth_path"])
            H, W = depth.shape[:2]
            if mask.shape[:2] != (H, W):
                import cv2

                mask = cv2.resize(mask.astype(np.uint8), (W, H),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
            pts = cvr.unproject(mask & np.isfinite(depth) & (depth > _NEAR_M), depth,
                                cvr.intrinsics(pose, H, W), cvr.c2w(pose))
        except Exception:
            continue
        if len(pts):
            chunks.append(pts)
    if not chunks:
        return np.zeros((0, 3))
    return _voxelise(np.concatenate(chunks), _PLANE_BIN_M / 2.0, _MAX_BINS)


def build_bins(target: str, scene: list, idxs: list) -> dict:
    """Turn a target string into world sample bins.

    Returns {points, normals|None, groups: {name: bin-index-array}, label, tol_m, error}.
    `groups` names the room parts a frame's `sees` list reports.
    """

    t = (target or "room").strip()
    kind, _, arg = t.partition(":")
    kind, arg = kind.strip().lower(), arg.strip()
    empty = {"points": np.zeros((0, 3)), "normals": None, "groups": {}, "label": t,
             "tol_m": MATCH_DEPTH_TOL_M, "error": ""}

    if kind in ("wall", "part", "surface"):
        parts = room_partition()
        rec = next((p for p in parts if p.get("part_id") == arg), None)
        if rec is None:
            names = ", ".join(p.get("part_id", "") for p in parts) or "none published"
            return {**empty, "error": f"unknown part {arg!r}; parts are: {names}"}
        pts, nrm = _part_bins(rec)
        return {**empty, "points": pts, "normals": nrm, "label": f"{rec['kind']} {arg}",
                "groups": {arg: np.arange(len(pts))},
                "tol_m": max(MATCH_DEPTH_TOL_M, _PLANE_BIN_M * 0.5)}

    if kind == "opening":
        recs = _read_json(run.path("openings"), []) or []
        rec = next((r for r in recs if r.get("id") == arg), None)
        if rec is None:
            names = ", ".join(str(r.get("id")) for r in recs) or "none recorded"
            return {**empty, "error": f"unknown opening {arg!r}; recorded: {names}"}
        pts, nrm = _rect_bins(rec.get("contour_world") or [], step=_PLANE_BIN_M / 2.0)
        return {**empty, "points": pts, "normals": nrm, "label": f"opening {arg}",
                "groups": {arg: np.arange(len(pts))},
                "tol_m": max(MATCH_DEPTH_TOL_M, _PLANE_BIN_M * 0.5)}

    if kind in ("object", "instance"):
        rows = _read_json(run.path("instances"), []) or []
        rec = next((r for r in rows if r.get("instance_id") == arg), None)
        if rec is None:
            names = ", ".join(str(r.get("instance_id")) for r in rows) or "none recorded"
            return {**empty, "error": f"unknown instance {arg!r}; recorded: {names}"}
        pts = _instance_bins(rec, scene)
        if not len(pts):
            return {**empty, "error": f"{arg} has no masks or placed mesh to locate it by"}
        return {**empty, "points": pts, "label": f"object {arg}",
                "groups": {arg: np.arange(len(pts))},
                "tol_m": max(MATCH_DEPTH_TOL_M, _PLANE_BIN_M * 0.5)}

    if kind == "box":
        try:
            nums = [float(x) for x in arg.replace("[", "").replace("]", "").split(",")]
            assert len(nums) == 6
        except (ValueError, AssertionError):
            return {**empty, "error": "box target is box:x0,y0,z0,x1,y1,z1 (six numbers)"}
        lo = np.minimum(nums[:3], nums[3:])
        hi = np.maximum(nums[:3], nums[3:])
        pts, nrm = _box_bins(lo, hi)
        return {**empty, "points": pts, "normals": nrm, "label": "box",
                "groups": {"box": np.arange(len(pts))},
                "tol_m": max(MATCH_DEPTH_TOL_M, _PLANE_BIN_M * 0.5)}

    if kind != "room":
        return {**empty, "error": f"unknown target {t!r}; targets: room | wall:<part_id> | "
                                  f"opening:<id> | object:<instance_id> | box:x0,y0,z0,x1,y1,z1"}

    parts = room_partition()
    if parts:
        pts_all, nrm_all, groups, cursor = [], [], {}, 0
        for p in parts:
            pts, nrm = _part_bins(p)
            if not len(pts):
                continue
            pts_all.append(pts)
            nrm_all.append(nrm)
            groups[p.get("part_id", f"part_{cursor}")] = np.arange(cursor, cursor + len(pts))
            cursor += len(pts)
        if pts_all:
            return {**empty, "points": np.concatenate(pts_all),
                    "normals": np.concatenate(nrm_all), "groups": groups,
                    "label": f"room ({len(groups)} parts)",
                    "tol_m": max(MATCH_DEPTH_TOL_M, _PLANE_BIN_M * 0.5)}
    pts = _scene_cloud_bins(scene, idxs)
    if not len(pts):
        return {**empty, "error": "no depth maps to build room bins from"}
    return {**empty, "points": pts, "label": "room (scene depth, no partition yet)",
            "tol_m": max(MATCH_DEPTH_TOL_M, _ROOM_VOXEL_M * 0.75)}


def _seen_in(pose: dict, pts: np.ndarray, normals: Optional[np.ndarray], tol: float):
    """(seen bool[N], facing float[N], uv float[N,2], candidate bool[N]) for one frame.
    `candidate` is the bins inside the frustum and facing the camera before the depth test."""
    from artisan3d.forkable.shared import cross_view_ref as cvr

    n = len(pts)
    none = (np.zeros(n, bool), np.zeros(n), np.zeros((n, 2)), np.zeros(n, bool))
    try:
        depth = cvr.load_depth(pose["depth_path"])
    except Exception:
        return none
    H, W = depth.shape[:2]
    try:
        K, c2w = cvr.intrinsics(pose, H, W), cvr.c2w(pose)
    except Exception:
        return none

    w2c = np.linalg.inv(c2w)
    cam = (w2c @ np.concatenate([pts, np.ones((n, 1))], axis=1).T).T
    d = -cam[:, 2]                                   # OpenGL forward is -Z; planar depth
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cx + fx * cam[:, 0] / d
        v = cy - fy * cam[:, 1] / d
    uv = np.stack([u, v], axis=1)

    ok = (d > _NEAR_M) & np.isfinite(u) & np.isfinite(v)
    ui = np.clip(np.round(np.where(ok, u, 0)).astype(int), 0, W - 1)
    vi = np.clip(np.round(np.where(ok, v, 0)).astype(int), 0, H - 1)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    candidate = ok.copy()

    obs = depth[vi, ui]
    ok &= np.isfinite(obs) & (np.abs(obs - d) <= tol)

    facing = np.ones(n)
    if normals is not None and len(normals) == n:
        to_cam = c2w[:3, 3][None, :] - pts
        to_cam /= (np.linalg.norm(to_cam, axis=1, keepdims=True) + 1e-12)
        facing = np.abs((to_cam * normals).sum(axis=1))
        ok &= facing > _FACING_MIN
        candidate &= facing > _FACING_MIN
    return ok, facing, uv, candidate


# Decoded grayscale frames, keyed on file identity, within a byte budget.
_GRAY_MEMO: dict = {}
_GRAY_MEMO_BYTES = 0
_GRAY_BUDGET_BYTES = 256 << 20


def _gray_frame(path: str):
    """The frame's grayscale pixels, or None when it cannot be read."""
    global _GRAY_MEMO_BYTES
    import cv2

    try:
        st = os.stat(path)
        key = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
    except OSError:
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    hit = _GRAY_MEMO.get(key)
    if hit is not None:
        return hit
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is not None:
        if _GRAY_MEMO_BYTES + img.nbytes > _GRAY_BUDGET_BYTES:
            _GRAY_MEMO.clear()
            _GRAY_MEMO_BYTES = 0
        _GRAY_MEMO[key] = img
        _GRAY_MEMO_BYTES += img.nbytes
    return img


def _sharpness(pose: dict, uv: np.ndarray, seen: np.ndarray) -> float:
    """Laplacian variance of the frame's pixels under the target."""
    if not seen.any():
        return 0.0
    try:
        import cv2

        rgb = _gray_frame(pose.get("rgb_path", ""))
        if rgb is None:
            return 0.0
        H, W = rgb.shape[:2]
        sel = uv[seen]
        x0, y0 = np.clip(sel.min(axis=0).astype(int), [0, 0], [W - 2, H - 2])
        x1, y1 = np.clip(sel.max(axis=0).astype(int) + 1, [x0 + 1, y0 + 1], [W, H])
        crop = rgb[y0:y1, x0:x1]
        if crop.size < 16:
            return 0.0
        return float(cv2.Laplacian(crop, cv2.CV_64F).var())
    except Exception:
        return 0.0


def score_target(target: str, scene: Optional[list] = None) -> dict:
    """Per-frame coverage/facing/sharpness for one target.

    Returns {frames: [{view_idx, coverage, facing, sharpness, score, seen: [bin idx]}],
             n_bins, groups, label, error}. Never raises.
    """
    scene = scene_views() if scene is None else scene
    idxs = _posed(scene)
    if not idxs:
        return {"frames": [], "n_bins": 0, "groups": {}, "label": target,
                "error": "no posed views with depth in input.json"}

    bins = build_bins(target, scene, idxs)
    if bins["error"]:
        return {"frames": [], "n_bins": 0, "groups": {}, "label": bins["label"],
                "error": bins["error"]}

    pts, nrm, tol = bins["points"], bins["normals"], bins["tol_m"]
    frames = []
    for i in idxs:
        pose = scene[i]
        if not isinstance(pose, dict):
            continue
        seen, facing, uv, candidate = _seen_in(pose, pts, nrm, tol)
        cov = float(seen.mean()) if len(seen) else 0.0
        if cov <= 0.0:
            continue
        face = float(facing[seen].mean())
        frames.append({"view_idx": i, "coverage": round(cov, 4), "facing": round(face, 3),
                       "sharpness": round(_sharpness(pose, uv, seen), 1),
                       "score": round(cov * face, 4), "seen": np.flatnonzero(seen),
                       "n_seen": int(seen.sum()), "n_candidate": int(candidate.sum())})

    return {"frames": frames, "n_bins": int(len(pts)), "groups": bins["groups"],
            "label": bins["label"], "error": ""}


def _pose_axes(pose: dict):
    from artisan3d.forkable.shared import cross_view_ref as cvr

    c = cvr.c2w(pose)
    return c[:3, 3], -c[:3, 2]        # position, forward


def _too_close(axes_a, axes_b) -> bool:
    """Two cameras are near-duplicates when they agree in both heading and position."""
    if axes_a is None or axes_b is None:
        return False
    (pa, fa), (pb, fb) = axes_a, axes_b
    return bool(float(np.dot(fa, fb)) > _COS_GAP and float(np.linalg.norm(pa - pb)) < _GAP_M)


def cover(scored: dict, n: int, scene: list) -> list:
    """Greedy weighted set cover with a pose gap; returns the chosen rows, best first. A cover
    completed before `n` is topped up with the best remaining non-duplicate frames."""
    rows = sorted(scored.get("frames", []), key=lambda r: (-r["score"], -r["sharpness"]))
    if not rows:
        return []
    seen_of = [set(int(x) for x in r["seen"]) for r in rows]
    reachable = set()
    for s in seen_of:
        reachable |= s

    axes: dict = {}

    def _near(a, b) -> bool:
        for i in (a, b):
            if i not in axes:
                pose = scene[i]
                try:
                    axes[i] = _pose_axes(pose) if isinstance(pose, dict) else None
                except Exception:
                    axes[i] = None
        return _too_close(axes[a], axes[b])

    groups = scored.get("groups", {})
    covered, chosen, picked = set(), [], []
    while len(chosen) < max(1, n) and covered < reachable:
        best, best_gain, best_fresh, best_k = None, 0.0, None, -1
        for k, r in enumerate(rows):
            if any(v == r["view_idx"] for v in picked):
                continue
            if any(_near(r["view_idx"], v) for v in picked):
                continue
            fresh = seen_of[k] - covered
            gain = len(fresh) * (0.5 + 0.5 * r["facing"])
            if gain > best_gain:
                best, best_gain, best_fresh, best_k = r, gain, fresh, k
        if best is None:
            break
        covered |= best_fresh
        chosen.append(_row(best, best_fresh, groups, len(reachable), seen_of[best_k]))
        picked.append(best["view_idx"])

    if len(chosen) < max(1, n):
        for k, r in enumerate(rows):
            if len(chosen) >= max(1, n):
                break
            if any(v == r["view_idx"] for v in picked):
                continue
            if any(_near(r["view_idx"], v) for v in picked):
                continue
            chosen.append(_row(r, set(), groups, len(reachable), seen_of[k]))
            picked.append(r["view_idx"])
    return chosen


def _row(r: dict, fresh: set, groups: dict, reachable: int, seen: Optional[set] = None) -> dict:
    seen = set(int(x) for x in r["seen"]) if seen is None else seen
    out = {"view_idx": int(r["view_idx"]), "score": r["score"], "coverage": r["coverage"],
           "facing": r["facing"], "sharpness": r["sharpness"],
           "new_bins": len(fresh), "reachable_bins": reachable}
    if groups:
        sees = [g for g, idx in groups.items() if seen.intersection(int(x) for x in idx)]
        if sees:
            out["sees"] = sorted(sees)
    return out


def working_views(scene: Optional[list] = None) -> list:
    """The room cover set of size `WORKING_VIEWS` (0 = every posed view)."""
    scene = scene_views() if scene is None else scene
    idxs = _posed(scene)
    if WORKING_VIEWS <= 0 or len(idxs) <= WORKING_VIEWS:
        return idxs

    picks = [r["view_idx"] for r in cover(score_target("room", scene), WORKING_VIEWS, scene)]
    return picks or idxs[:WORKING_VIEWS]


def spread_views(k: int, scene: Optional[list] = None) -> list:
    """`k` views covering the room; an even spread by index when there are no bins."""
    scene = scene_views() if scene is None else scene
    n = len(scene)
    if k <= 0 or n == 0:
        return []
    if n <= k:
        return list(range(n))
    try:
        scored = score_target("room", scene)
        picks = [r["view_idx"] for r in cover(scored, k, scene)]
        if picks:
            return sorted(picks)
    except Exception:
        pass
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)}) if k > 1 else [0]


def best_views(target: str, k: int = 1, scene: Optional[list] = None) -> list:
    """The `k` views that see `target` best, ranked by score (no set cover)."""
    scene = scene_views() if scene is None else scene
    try:
        scored = score_target(target, scene)
        if scored.get("error"):
            return []
        rows = sorted(scored["frames"], key=lambda r: (-r["score"], -r["sharpness"]))
        return [int(r["view_idx"]) for r in rows[:max(1, k)]]
    except Exception:
        return []


def source_views(target: str, masks: dict, others: Optional[dict] = None,
                 scene: Optional[list] = None, k: int = 1) -> list:
    """The views with the largest clean look at one object, for a picture to transfer from.

        score = clean pixels × (bins seen / bins the frame faces)

    ``masks`` is ``{view_idx: bool HxW | path}`` for the object, ``others`` the union of every
    other instance's masks. Clean pixels are the object's mask minus the others'.

    Returns rows sorted best first: ``[{view_idx, clean_px, mask_px, occluded_share, seen_ratio,
    score}]``; [] when nothing scores.
    """
    scene = scene_views() if scene is None else scene
    scored = score_target(target, scene)
    ratio = {int(r["view_idx"]): (r.get("n_seen", 0) / max(int(r.get("n_candidate") or 0), 1))
             for r in scored.get("frames") or []} if not scored.get("error") else {}
    rows = []
    for vi, m in (masks or {}).items():
        vi = int(vi)
        mask = _as_mask(m)
        if mask is None or not mask.any():
            continue
        other = _as_mask((others or {}).get(vi))
        clean = mask & ~other if other is not None and other.shape == mask.shape else mask
        occluded = 1.0 - float(clean.sum()) / float(mask.sum())
        r = ratio.get(vi, 1.0 if not ratio else 0.0)
        rows.append({"view_idx": vi, "clean_px": int(clean.sum()), "mask_px": int(mask.sum()),
                     "occluded_share": round(occluded, 4), "seen_ratio": round(float(r), 4),
                     "score": round(float(clean.sum()) * float(r), 1)})
    rows.sort(key=lambda r: (-r["score"], -r["clean_px"]))
    return rows[:max(1, int(k))]


def instance_masks(instance_id: str, scene: Optional[list] = None) -> tuple:
    """``(masks, others)`` per view for one instance: its own mask, and the union of all others'."""
    scene = scene_views() if scene is None else scene
    path = run.path("instances")
    try:
        with open(path) as f:
            rows = json.load(f)
    except (OSError, ValueError):
        return {}, {}
    mine: dict = {}
    others: dict = {}
    for row in rows if isinstance(rows, list) else []:
        for m in row.get("masks") or []:
            vi, mp = m.get("view_idx"), str(m.get("mask_path") or "")
            if vi is None or not mp:
                continue
            vi = int(vi)
            if not (0 <= vi < len(scene)):
                continue
            arr = _as_mask(mp)
            if arr is None:
                continue
            if str(row.get("instance_id")) == str(instance_id):
                mine[vi] = arr
            else:
                others[vi] = arr if vi not in others or others[vi].shape != arr.shape else (others[vi] | arr)
    return mine, others


def _as_mask(m):
    """A bool array from a bool array, a .npy path or an image path; None when there is none."""
    if m is None:
        return None
    if isinstance(m, np.ndarray):
        return m.astype(bool)
    p = str(m)
    if not os.path.exists(p):
        return None
    try:
        if p.endswith(".npy"):
            return np.load(p).astype(bool)
        from PIL import Image
        return np.asarray(Image.open(p).convert("L")) > 127
    except Exception:
        return None


def _contact_sheet(rows: list, scene: list, target: str, out_path: str) -> str:
    """A montage of the chosen frames with the target's seen bins stippled on, or ""."""
    try:
        import cv2
    except Exception:
        return ""
    if not rows:
        return ""
    scored_by_view = {}
    tiles = []
    for r in rows:
        pose = scene[r["view_idx"]]
        img = cv2.imread(pose.get("rgb_path", ""))
        if img is None:
            continue
        h, w = img.shape[:2]
        s = float(_SHEET_TILE) / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)))
        cv2.rectangle(img, (0, 0), (img.shape[1] - 1, 26), (0, 0, 0), -1)
        cv2.putText(img, f"view {r['view_idx']}  cov {r['coverage']:.2f}  "
                         f"sharp {r['sharpness']:.0f}", (6, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 255, 170), 1, cv2.LINE_AA)
        tiles.append(img)
        scored_by_view[r["view_idx"]] = True
    if not tiles:
        return ""
    th = max(t.shape[0] for t in tiles)
    tw = max(t.shape[1] for t in tiles)
    cols = min(_SHEET_COLS, len(tiles))
    rows_n = int(np.ceil(len(tiles) / cols))
    sheet = np.full((rows_n * th, cols * tw, 3), 18, np.uint8)
    for k, t in enumerate(tiles):
        r_, c_ = divmod(k, cols)
        sheet[r_ * th:r_ * th + t.shape[0], c_ * tw:c_ * tw + t.shape[1]] = t
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, sheet)
        return out_path
    except Exception:
        return ""


def select_views(target: str = "room", n: int = 4, purpose: str = "verify"):
    """The fewest input views that between them see the target, never two near-identical cameras.
    A `view_idx` is a position in input.json's camera_poses.

    Args:
        target: What to see.
                "room"                    — the whole room (every room part, or the scene's own
                                            depth when the room is not partitioned yet)
                "wall:<part_id>"          — one room part, e.g. "wall:wall_3"
                "opening:<id>"            — a recorded opening (openings.json)
                "object:<instance_id>"    — one instance, from its masks or its placed mesh
                "box:x0,y0,z0,x1,y1,z1"   — an arbitrary world box
        n:      How many views you want at most (1-12). A cover completed in fewer is topped up
                to `n` with the best remaining non-duplicate views (those add `new_bins: 0`);
                fewer come back only when no such view is left.
        purpose: "verify" (default) — the fewest views that between them SEE the target, for
                measuring against. "source" — for an `object:<id>` only: the views that give the
                largest CLEAN look at it, for a picture to transfer a material from; ranked by
                unoccluded mask pixels times the depth-verified share of what the frame faces.

    Returns:
        {target, n_bins, union_coverage, frames: [{view_idx, score, coverage, facing, sharpness,
        new_bins, sees}], contact_sheet}. `coverage` is the fraction of the target that view sees, `facing` how head-on it is (1 = straight at it),
        `sharpness` the Laplacian variance under the target (low = blurry), `new_bins` what that
        view adds that the ones before it did not.
    """
    n = max(1, min(12, int(n)))
    scene = scene_views()
    if not scene:
        return {"error": "no input.json camera_poses yet — the run is not prepared",
                "target": target}

    scored = score_target(target, scene)
    if scored.get("error"):
        return {"error": scored["error"], "target": target}

    if str(purpose or "verify").lower() == "source":
        kind, _, arg = target.partition(":")
        if kind.strip().lower() != "object":
            return {"error": f"purpose='source' applies only to an object target (object:<id>); got {target!r}",
                    "target": target}
        masks, others = instance_masks(arg.strip(), scene)
        ranked = source_views(target, masks, others, scene, k=n)
        if not ranked:
            return {"error": f"no view carries a mask of {arg.strip()!r}", "target": target}
        by_view = {int(r["view_idx"]): r for r in scored["frames"]}
        rows = [{**by_view.get(r["view_idx"], {"view_idx": r["view_idx"]}), **r} for r in ranked]
        rows = [{k: v for k, v in r.items() if k != "seen"} for r in rows]
        sheet = _contact_sheet([{**by_view[r["view_idx"]], "new_bins": 0, "sees": []}
                                for r in rows if r["view_idx"] in by_view], scene, target,
                               os.path.join(_views_dir(), f"sheet_source_{target.replace(':', '_')}.png"))
        data = {"target": target, "purpose": "source", "frames": rows,
                "view_idxs": [r["view_idx"] for r in rows], "contact_sheet": sheet}
        return data

    rows = cover(scored, n, scene)
    if not rows:
        return {"error": f"no posed view sees {scored['label']}", "target": target,
                "n_bins": scored["n_bins"]}

    union = set()
    for r in scored["frames"]:
        if any(rr["view_idx"] == r["view_idx"] for rr in rows):
            union.update(int(x) for x in r["seen"])
    sheet = _contact_sheet(rows, scene, target,
                           os.path.join(_views_dir(), f"sheet_{target.replace(':', '_')}.png"))

    data = {"target": target, "label": scored["label"], "n_bins": scored["n_bins"],
            "views_scored": len(scored["frames"]), "views_available": len(_posed(scene)),
            "union_coverage": round(len(union) / max(1, scored["n_bins"]), 3),
            "frames": rows, "view_idxs": [r["view_idx"] for r in rows],
            "contact_sheet": sheet}
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="The fewest input views that see a target.")
    ap.add_argument("--target", default="room",
                    help="room | wall:<part_id> | opening:<id> | object:<instance_id> | box:x0,y0,z0,x1,y1,z1")
    ap.add_argument("--n", type=int, default=4, help="at most this many views (1-12)")
    ap.add_argument("--purpose", default="verify", choices=["verify", "source"])
    print(json.dumps(select_views(**vars(ap.parse_args())), default=str))
