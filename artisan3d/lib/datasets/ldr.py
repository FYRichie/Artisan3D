"""Load a scene from its images ALONE into the pipeline's input fields
(``frames`` + ``camera_poses``): camera pose, field of view and depth are estimated by VGGT-Omega,
normals are computed from that depth. No ground-truth channel is read. The scene is a folder of
images (jpg or png), ``<data_root>/<scene>/``; a frame index is an image's position in that folder,
sorted by file name, from 0.

Per view this reader:
  • copies the image to a PNG,
  • writes VGGT-Omega's planar depth, upsampled to the image size and scaled to metres (.npy),
  • writes world-space normals from that depth (.npy),
  • emits a camera_pose dict {c2w_matrix (GL, 16 floats), fov, width, height, depth_path,
    normal_path}.

VGGT-Omega reconstructs up to scale (the first camera at the origin, the scene normalized). The
metric scale is the median over the kept views of median(MoGe-2 metric depth / VGGT-Omega depth),
MoGe-2 given VGGT-Omega's field of view; the per-view ratios are written to ``scale.json`` beside
the frames.

VGGT-Omega's world is camera 0's own frame, which knows nothing of gravity; every later stage
assumes z up and the floor at z = 0 (the background setup's room box, the room parts it labels
floor and ceiling by z, physics). ``_gravity_frame`` levels it from the kept views: the up
direction is the axis the floor, ceiling and table-top normals share (seeded and signed by the
cameras' mean up vector), and the floor is the most-populated upward-facing level below the
cameras. The same rigid transform moves every pose and normal; depth is per camera and does not
change.

Every view — kept and held-out — goes through ONE VGGT-Omega pass, so the held-out poses are in
the same frame as the kept ones; the held-out rows are written straight to the held-out
scene.json. The levelling is measured on the kept views alone and applied to both.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class config:  # the settings this loader reads
    VGGT_OMEGA_ROOT = os.path.join(_REPO, "third_party", "vggt-omega")
    VGGT_OMEGA_CKPT = os.path.join(_REPO, "checkpoints", "VGGT-Omega", "vggt_omega_1b_512.pt")
    MOGE_ROOT = os.path.join(_REPO, "third_party", "MoGe")
    UTILS3D_MOGE_ROOT = os.path.join(_REPO, "third_party", "utils3d-moge")
    MOGE_MODEL = "Ruicheng/moge-2-vitl"

_GL_FROM_CV = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenCV camera (+Y down, +Z forward) → OpenGL
_UP_SEED_DEG = 35.0   # normals this close to the cameras' mean up (either sign) seed the up axis
_UP_REFINE_DEG = 15.0  # then the ones this close to that axis refine it
_FLOOR_BIN_M = 0.02   # height histogram bin for the floor level
_MIN_LEVEL_PX = 500   # fewer upward-facing samples than this: no level estimate, keep the cameras' up


def _images(data_root: str, scene: str) -> list[str]:
    d = os.path.join(data_root, scene)
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))


def discover_frame_indices(data_root: str, scene: str) -> list[int]:
    """Every frame index of the scene: the positions of its images, sorted by file name."""
    return list(range(len(_images(data_root, scene))))


def _resize(a: np.ndarray, H: int, W: int) -> np.ndarray:
    import cv2

    return cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR)


def _vggt_omega(paths: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(cam-from-world 3x4 OpenCV, fov_h, fov_w, planar depth (S, h, w)) for every image."""
    import torch

    if config.VGGT_OMEGA_ROOT not in sys.path:
        sys.path.insert(0, config.VGGT_OMEGA_ROOT)
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images

    model = VGGTOmega().to("cuda").eval()
    model.load_state_dict(torch.load(config.VGGT_OMEGA_CKPT, map_location="cpu"))
    images = load_and_preprocess_images(paths, image_resolution=512).to("cuda")
    with torch.inference_mode():
        pred = model(images)
    enc = pred["pose_enc"][0].float().cpu().numpy()
    depth = pred["depth"][0, ..., 0].float().cpu().numpy()
    del model, pred, images
    torch.cuda.empty_cache()

    from vggt_omega.utils.rotation import quat_to_mat

    R = quat_to_mat(torch.from_numpy(enc[:, 3:7])).numpy()
    ext = np.concatenate([R, enc[:, :3, None]], axis=-1)
    return ext, enc[:, 7], enc[:, 8], depth


def _metric_scale(rgbs: list[np.ndarray], depths: np.ndarray, fov_w: np.ndarray) -> dict:
    """Median over views of median(MoGe-2 metric depth / VGGT-Omega depth), each view's MoGe-2
    run given VGGT-Omega's horizontal field of view so both depths share one camera model."""
    import torch

    for root in (config.UTILS3D_MOGE_ROOT, config.MOGE_ROOT):   # MoGe-2 shadows any installed moge
        if root not in sys.path:
            sys.path.insert(0, root)
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(config.MOGE_MODEL).to("cuda").eval()
    ratios = []
    with torch.inference_mode():
        for rgb, depth, fov in zip(rgbs, depths, fov_w):
            img = torch.from_numpy(np.ascontiguousarray(rgb)).float().permute(2, 0, 1).cuda() / 255.0
            out = model.infer(img, fov_x=float(np.degrees(fov)))
            metric = out["depth"].float().cpu().numpy()
            ours = _resize(depth, *metric.shape)
            ok = (metric > 0) & (ours > 0) & np.isfinite(metric) & np.isfinite(ours)
            if out.get("mask") is not None:
                ok &= out["mask"].cpu().numpy().astype(bool)
            if ok.sum() > 0.1 * ok.size:
                ratios.append(float(np.median(metric[ok] / ours[ok])))
    del model
    torch.cuda.empty_cache()
    if not ratios:
        raise RuntimeError("MoGe-2 gave no valid depth on any view; cannot fix the metric scale")
    return {"scale": float(np.median(ratios)), "scale_model": config.MOGE_MODEL, "view_ratios": ratios}


def _normals_from_depth(depth: np.ndarray, fx: float, fy: float, R_c2w: np.ndarray) -> np.ndarray:
    """World-space unit normals from planar depth (GL camera: +X right, +Y up, -Z forward),
    oriented toward the camera."""
    H, W = depth.shape
    us, vs = np.meshgrid(np.arange(W) - W / 2.0, np.arange(H) - H / 2.0)
    P = np.stack([us / fx * depth, -vs / fy * depth, -depth], axis=-1)
    du = np.gradient(P, axis=1)
    dv = np.gradient(P, axis=0)
    n = np.cross(du, dv)
    n *= np.where((n * P).sum(-1, keepdims=True) > 0, -1.0, 1.0)  # face the camera
    n /= np.linalg.norm(n, axis=-1, keepdims=True).clip(1e-12)
    return (n.reshape(-1, 3) @ R_c2w.T).reshape(H, W, 3)


def _c2w(ext_k: np.ndarray, scale: float) -> np.ndarray:
    """Metric camera-to-world (OpenGL) from VGGT-Omega's cam-from-world (OpenCV) extrinsic."""
    E = np.eye(4)
    E[:3, :4] = ext_k
    E[:3, 3] *= scale
    return np.linalg.inv(E) @ _GL_FROM_CV


def _axis_from_normals(n: np.ndarray, seed: np.ndarray, max_deg: float) -> tuple[np.ndarray, int]:
    """The dominant axis of the normals within `max_deg` of ±seed (sign-free), signed like seed."""
    near = np.abs(n @ seed) > np.cos(np.radians(max_deg))
    if near.sum() < _MIN_LEVEL_PX:
        return seed, int(near.sum())
    m = n[near]
    w, v = np.linalg.eigh(m.T @ m)
    axis = v[:, -1]
    return (axis if axis @ seed >= 0 else -axis), int(near.sum())


def _rotation_to_z(up: np.ndarray) -> np.ndarray:
    """The smallest rotation taking unit vector `up` to +z."""
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(up, z), float(up @ z)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


def _gravity_frame(ext, fov_w, depths, scale) -> tuple[np.ndarray, dict]:
    """(4x4 world transform, record) that puts the scene z-up with the floor at z = 0, from the
    given (kept) views: their depth at VGGT-Omega's own resolution, back-projected to metric world
    points with normals."""
    pts, nrm, eyes, ups = [], [], [], []
    for k in range(len(ext)):
        c2w = _c2w(ext[k], scale)
        d = depths[k].astype(np.float64) * scale
        h, w = d.shape
        fx = (w / 2.0) / np.tan(fov_w[k] / 2.0)
        n = _normals_from_depth(d, fx, fx, c2w[:3, :3])
        us, vs = np.meshgrid(np.arange(w) - w / 2.0, np.arange(h) - h / 2.0)
        P = np.stack([us / fx * d, -vs / fx * d, -d], axis=-1).reshape(-1, 3)
        ok = (d.reshape(-1) > 0) & np.isfinite(d.reshape(-1))
        ok &= np.isfinite(n.reshape(-1, 3)).all(1)
        pts.append(P[ok] @ c2w[:3, :3].T + c2w[:3, 3])
        nrm.append(n.reshape(-1, 3)[ok])
        eyes.append(c2w[:3, 3])
        ups.append(c2w[:3, 1])                        # the GL camera's +Y (image up), in the world
    pts, nrm, eyes = np.concatenate(pts), np.concatenate(nrm), np.array(eyes)
    seed = np.mean(ups, axis=0)
    seed /= np.linalg.norm(seed)
    up, n_seed = _axis_from_normals(nrm, seed, _UP_SEED_DEG)
    up, n_ref = _axis_from_normals(nrm, up, _UP_REFINE_DEG)
    R = _rotation_to_z(up)
    z = pts @ R.T[:, 2]
    eye_z = eyes @ R.T[:, 2]
    facing_up = (nrm @ up) > np.cos(np.radians(_UP_REFINE_DEG))
    below = facing_up & (z < eye_z.min())
    if below.sum() >= _MIN_LEVEL_PX:
        lo, hi = np.percentile(z[below], [0.5, 99.5])
        hist, edges = np.histogram(z[below], bins=max(1, int((hi - lo) / _FLOOR_BIN_M)), range=(lo, hi))
        i = int(np.argmax(hist))
        floor, how = float((edges[i] + edges[i + 1]) / 2), "most-populated upward-facing level below the cameras"
    else:
        floor, how = float(np.percentile(z, 1.0)), "1st percentile of all geometry (too little upward-facing surface below the cameras)"
    M = np.eye(4)
    M[:3, :3] = R
    M[2, 3] = -floor
    rec = {"up_in_vggt_world": [round(float(x), 5) for x in up],
           "tilt_from_camera_up_deg": round(float(np.degrees(np.arccos(np.clip(up @ seed, -1, 1)))), 2),
           "normals_used": {"seed": n_seed, "refine": n_ref},
           "floor": how, "camera_heights_m": [round(float(x - floor), 3) for x in eye_z]}
    return M, rec


def _write_views(rgbs, ext, fov_w, depths, scale, H, W, output_dir,
                 world=np.eye(4)) -> tuple[list[str], list[dict]]:
    import cv2

    os.makedirs(output_dir, exist_ok=True)
    frames, poses = [], []
    for k, rgb in enumerate(rgbs):
        tag = f"frame.{k:04d}"                            # named by POSITION
        png = os.path.join(output_dir, f"{tag}.png")
        cv2.imwrite(png, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        frames.append(png)

        fx = (W / 2.0) / np.tan(fov_w[k] / 2.0)
        depth = _resize(depths[k], H, W).astype(np.float32) * scale
        c2w = world @ _c2w(ext[k], scale)
        normal = _normals_from_depth(depth, fx, fx, c2w[:3, :3])

        depth_path = os.path.join(output_dir, f"{tag}.depth.npy")
        normal_path = os.path.join(output_dir, f"{tag}.normal.npy")
        np.save(depth_path, depth)
        np.save(normal_path, normal.astype(np.float32))
        poses.append({
            "c2w_matrix": c2w.flatten().tolist(),
            "fov": float(fov_w[k]),
            "width": W,
            "height": H,
            "depth_path": os.path.abspath(depth_path),
            "normal_path": os.path.abspath(normal_path),
        })
    return frames, poses


def load_ldr_scene(
    data_root: str,
    scene: str,
    kept: list[int],
    heldout: list[int],
    output_dir: str,
    heldout_dir: str,
) -> tuple[list[str], list[dict]]:
    """Return ``(frames, camera_poses)`` of the KEPT views; the held-out views are written to
    ``heldout_dir`` with their scene.json. One VGGT-Omega pass covers both."""
    from PIL import Image

    order = list(kept) + list(heldout)
    if not kept:
        raise FileNotFoundError(f"No frames found for {scene} under {data_root}")
    images = _images(data_root, scene)
    missing = [i for i in order if not 0 <= i < len(images)]
    if missing:
        raise FileNotFoundError(f"{scene} has {len(images)} images; no frame(s) {missing}")
    paths = [images[i] for i in order]
    rgbs = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    H, W = rgbs[0].shape[:2]

    ext, _fov_h, fov_w, depths = _vggt_omega(paths)
    nk = len(kept)
    rec = _metric_scale(rgbs[:nk], depths[:nk], fov_w[:nk])
    # scale.json sits in the run's prep dir, which the run's agents read: it names the kept views
    # alone (the held-out ones are the harness's).
    world, rec["gravity"] = _gravity_frame(ext[:nk], fov_w[:nk], depths[:nk], rec["scale"])
    rec.update(model="VGGT-Omega-1B-512", checkpoint=config.VGGT_OMEGA_CKPT,
               source_indices=[int(i) for i in kept])
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "scale.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(f"[ldr] {scene}: {nk} views posed by VGGT-Omega, metric scale "
          f"{rec['scale']:.4f} (MoGe-2 per-view ratios {min(rec['view_ratios']):.4f}–"
          f"{max(rec['view_ratios']):.4f}); levelled z-up, camera heights "
          f"{min(rec['gravity']['camera_heights_m']):.2f}–{max(rec['gravity']['camera_heights_m']):.2f} m "
          f"above the floor", flush=True)

    frames, poses = _write_views(rgbs[:nk], ext[:nk], fov_w[:nk], depths[:nk], rec["scale"],
                                 H, W, output_dir, world)
    if heldout:
        h_frames, h_poses = _write_views(rgbs[nk:], ext[nk:], fov_w[nk:], depths[nk:], rec["scale"],
                                         H, W, heldout_dir, world)
        rows = [dict(p, rgb_path=f) for f, p in zip(h_frames, h_poses)]
        with open(os.path.join(heldout_dir, "scene.json"), "w") as f:
            json.dump(rows, f, indent=1)
    return frames, poses
