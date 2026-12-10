"""The cross-view geometry every stage shares: depth + poses in, world points and footprints out.

LIBRARY, not a script — import it. FORKABLE, and the one under `shared/` most worth forking, because
its CAMERA CONVENTION is an assumption about your data rather than a rule about the pipeline.

Used by object_3d (the reprojection check), transformation (pose estimation), texture (wall
rectification) and the verification renders — so a fork changes geometry for whoever imports it, and
nothing else. Keep the function names: several callers depend on them.

Pipeline:
  1. `unproject` a view's instance mask to a world point cloud (depth + intrinsics + c2w).
  2. `project` / `visible_footprint` reproject into another view; an OCCLUSION test (projected planar
     depth vs that view's depth, with a tolerance ADAPTIVE to depth magnitude) keeps only the pixels
     actually visible there.
  3. The caller decides what to do with the footprint — object_3d's `project_instance.py` checks a
     mask lands on the same object in another view, and the reason is written down there.

CAMERA CONVENTION — check this first if reprojection lands wrong: OpenGL / HyperSim. The camera looks
down −Z, +X right, +Y up, and the input depth is positive PLANAR depth (distance along the camera
forward axis), NOT ray length. If your data differs, `unproject` / `project` are the two functions to
change, and everything downstream inherits the fix.
"""

from __future__ import annotations

import os
import numpy as np


# ── IO loaders (shared by the Object-3D tools) ─────────────────────────────────

def load_depth(path: str) -> np.ndarray:
    """(H, W) float32 positive planar depth. .npy preferred; image formats fall back to cv2."""
    if path.endswith(".npy"):
        d = np.load(path)
    else:
        import cv2
        d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    d = np.asarray(d, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    return d


def load_mask(path: str) -> np.ndarray:
    """(H, W) bool mask."""
    if path.endswith(".npy"):
        m = np.load(path)
    else:
        import cv2
        m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(
            f"mask could not be read: {path} (file is missing or not a valid image)"
        )
    return np.asarray(m) > 127 if m.dtype == np.uint8 else np.asarray(m) > 0.5


def load_rgb(path: str) -> np.ndarray:
    """(H, W, 3) uint8 RGB."""
    import cv2
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(
            f"RGB image could not be read: {path} (file is missing or not a valid image)"
        )
    return bgr[..., ::-1].copy()


def intrinsics(pose: dict, H: int, W: int) -> np.ndarray:
    """3x3 K from a pose dict carrying either 'intrinsics' or 'fov' (+ width/height)."""
    if "intrinsics" in pose:
        return np.array(pose["intrinsics"], dtype=np.float64).reshape(3, 3)
    fov = float(pose["fov"])  # horizontal fov in radians
    w = float(pose.get("width", W))
    h = float(pose.get("height", H))
    fx = (w / 2.0) / np.tan(fov / 2.0)
    return np.array([[fx, 0, w / 2.0], [0, fx, h / 2.0], [0, 0, 1]], dtype=np.float64)


def c2w(pose: dict) -> np.ndarray:
    return np.array(pose["c2w_matrix"], dtype=np.float64).reshape(4, 4)


# ── geometry (OpenGL convention) ────────────────────────────────────────────────

def unproject(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, cam2world: np.ndarray) -> np.ndarray:
    """Mask + planar depth → (N, 3) world points (OpenGL camera: -Z forward, +Y up)."""
    valid = mask & np.isfinite(depth) & (depth > 0)
    vs, us = np.nonzero(valid)
    if len(vs) == 0:
        return np.zeros((0, 3))
    d = depth[vs, us].astype(np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x = (us - cx) / fx * d
    y = -(vs - cy) / fy * d          # image v-down → camera +Y up
    z = -d                            # camera looks down -Z
    cam = np.stack([x, y, z, np.ones_like(d)], axis=1)   # (N,4)
    return (cam2world @ cam.T).T[:, :3]


def project(points_world: np.ndarray, K: np.ndarray, cam2world: np.ndarray, H: int, W: int):
    """World points → (u, v, planar_depth) in a view; drops points behind the camera."""
    if len(points_world) == 0:
        return np.array([], int), np.array([], int), np.array([])
    w2c = np.linalg.inv(cam2world)
    hom = np.concatenate([points_world, np.ones((len(points_world), 1))], axis=1)
    cam = (w2c @ hom.T).T
    d = -cam[:, 2]                    # planar depth (in front ⇒ z<0 ⇒ d>0)
    front = d > 1e-6
    cam, d = cam[front], d[front]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = cx + fx * cam[:, 0] / d
    v = cy - fy * cam[:, 1] / d       # +Y up → decreasing v
    uu, vv = np.round(u).astype(int), np.round(v).astype(int)
    on = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
    return uu[on], vv[on], d[on]


def visible_footprint(points_world, K, cam2world, dst_depth, depth_tol_frac: float) -> np.ndarray:
    """Reproject + occlusion test → (H, W) bool footprint of points VISIBLE in dst."""
    H, W = dst_depth.shape
    uu, vv, dproj = project(points_world, K, cam2world, H, W)
    fp = np.zeros((H, W), dtype=bool)
    if len(uu) == 0:
        return fp
    zd = dst_depth[vv, uu]
    tol = depth_tol_frac * np.maximum(dproj, 1e-3)           # ADAPTIVE tolerance
    visible = np.isfinite(zd) & (zd > 0) & (np.abs(dproj - zd) <= tol)
    fp[vv[visible], uu[visible]] = True
    return fp

