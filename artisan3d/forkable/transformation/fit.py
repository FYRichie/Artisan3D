"""Fit one object's pose to the depth the cameras observed: descend the RMS from the observed points
to the posed mesh (cloud -> mesh, so observed surface the mesh fails to cover is penalised) over a
translation and, where asked, a turn about the object's centre. An example — fork it to change
the cloud, the turn, or the loss. Prints the new 4x4; nothing is written to the row
(`record_pose` does that).

args (--json): {instance_id: str,
                cloud: "mask" | "near" (optional; default "mask" when the row has masks, else
                       "near": the input points within near_m of the posed mesh — needs a start
                       pose already close),
                near_m: float (optional, default 0.05),
                rotate: "none" | "axis" | "free" (optional, default "none": translation only;
                        "axis" = one turn about `axis`; "free" = Euler X, Y, Z),
                axis: [x, y, z] (optional; default the frame axis contacts measured for it in
                      scene_graph.json, else +Z),
                iters: int (optional, default 300), lr: float (optional, default 0.005)}
returns:       {instance_id, transform (4x4, canonical -> world), delta: {translate, rotate_deg},
                before: {align_rms_m}, after: {align_rms_m}, cloud: {source, n_points},
                iters_run}

Scale is not a parameter: cloud -> mesh cannot bound it (a body scaled up and pushed back keeps
its front surface on the cloud for nothing — measured x4.6). The rigid motion below (`posed_verts`,
`to_transform`) is shared with `physics.py`.
"""
import json
import os

import numpy as np
import torch

from artisan3d.forkable._io import main

#: Cloud points per evaluation: a deterministic subsample, so before and after read the same set.
ALIGN_CLOUD_POINTS = 4000


# ── the rigid motion: a turn about the body's centroid, then a translation ─────────────────────

def _rodrigues(axis: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    K = torch.zeros(3, 3, dtype=a.dtype, device=a.device)
    K[0, 1], K[0, 2], K[1, 0] = -axis[2], axis[1], axis[2]
    K[1, 2], K[2, 0], K[2, 1] = -axis[0], -axis[1], axis[0]
    return torch.eye(3, dtype=a.dtype, device=a.device) + torch.sin(a) * K + (1 - torch.cos(a)) * (K @ K)


def rotation(theta: torch.Tensor, axis: torch.Tensor | None = None) -> torch.Tensor:
    """theta (3,) = Euler X, Y, Z (radians), or theta[0] about `axis` when one is given."""
    if axis is not None:
        return _rodrigues(axis, theta[0])
    ex = torch.eye(3, dtype=theta.dtype, device=theta.device)
    R = torch.eye(3, dtype=theta.dtype, device=theta.device)
    for i in range(3):
        R = _rodrigues(ex[i], theta[i]) @ R
    return R


def posed_verts(verts: torch.Tensor, translation: torch.Tensor, theta: torch.Tensor,
                axis: torch.Tensor | None = None) -> torch.Tensor:
    """Turn verts about their centroid, then translate."""
    mean = verts.mean(dim=0, keepdim=True)
    return (verts - mean) @ rotation(theta, axis).T + mean + translation[None]


def to_transform(T0: np.ndarray, verts_world: np.ndarray, translation, theta, axis=None) -> np.ndarray:
    """The new canonical->world 4x4: the motion `posed_verts` applies to the world verts, composed
    onto the old pose T0."""
    m = verts_world.mean(0)
    R = rotation(torch.as_tensor(np.asarray(theta), dtype=torch.float64),
                 None if axis is None else torch.as_tensor(np.asarray(axis), dtype=torch.float64)).numpy()
    A = np.eye(4)
    A[:3, :3] = R
    A[:3, 3] = m + np.asarray(translation, float) - R @ m
    return A @ T0


# ── the loss ─────────────────────────────────────────────────────────────────────────────────

def align_cloud(cloud: torch.Tensor, n: int = ALIGN_CLOUD_POINTS) -> torch.Tensor:
    if len(cloud) <= n:
        return cloud
    g = torch.Generator(device="cpu").manual_seed(0)
    return cloud[torch.randperm(len(cloud), generator=g)[:n].to(cloud.device)]


def align_loss(cloud: torch.Tensor, verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """RMS metres from every observed point to the posed mesh's triangles."""
    from artisan3d.lib import distance as D
    c, _ = D.nearest(cloud, verts, faces)
    return torch.sqrt(((cloud - c) ** 2).sum(dim=1).mean().clamp_min(1e-9))


def observed_cloud(row: dict, source: str, Vw: np.ndarray, F: np.ndarray, near_m: float) -> np.ndarray:
    from artisan3d.lib import distance as D
    from artisan3d.lib import scene
    if source == "mask":
        return scene.mask_cloud(row)
    pts = scene.input_cloud(stride=4)
    lo, hi = Vw.min(0) - near_m, Vw.max(0) + near_m
    pts = pts[((pts >= lo) & (pts <= hi)).all(1)]
    if not len(pts):
        return pts
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = D.unsigned_m(torch.tensor(pts, dtype=torch.float32, device=dev),
                     torch.tensor(Vw, dtype=torch.float32, device=dev), D.faces_tensor(F, dev))
    return pts[(d <= near_m).cpu().numpy()]


def frame_axis(instance_id: str):
    p = os.path.join(os.environ["OUTPUT_DIR"], "transformation", "scene_graph.json")
    try:
        with open(p) as f:
            return ((json.load(f).get("measured") or {}).get(instance_id) or {}).get("frame", {}).get("axis")
    except (OSError, ValueError):
        return None


def run(args: dict) -> dict:
    from artisan3d.lib import distance as D
    from artisan3d.lib import run as R
    from artisan3d.lib import scene

    iid = args["instance_id"]
    row = next((r for r in R.instances() if r.get("instance_id") == iid), None)
    if row is None or scene.pose(row) is None:
        return {"error": f"no posed row {iid!r}"}
    Vw, F = scene.world(row)
    source = args.get("cloud") or ("mask" if row.get("masks") else "near")
    cloud = observed_cloud(row, source, Vw, F, float(args.get("near_m", 0.05)))
    if len(cloud) < 50:
        return {"error": f"{iid}: {len(cloud)} observed points from '{source}' — too few to fit"}
    rotate = args.get("rotate", "none")
    axis = None
    if rotate == "axis":
        axis = np.asarray(args.get("axis") or frame_axis(iid) or [0.0, 0.0, 1.0], float)
        axis = axis / np.linalg.norm(axis)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    V = torch.tensor(Vw, dtype=torch.float32, device=dev)
    Ft = D.faces_tensor(F, dev)
    C = align_cloud(torch.tensor(cloud, dtype=torch.float32, device=dev))
    ax = None if axis is None else torch.tensor(axis, dtype=torch.float32, device=dev)
    t = torch.zeros(3, device=dev, requires_grad=True)
    th = torch.zeros(3, device=dev, requires_grad=rotate != "none")
    opt = torch.optim.Adam([t, th] if rotate != "none" else [t], lr=float(args.get("lr", 0.005)))

    def loss():
        return align_loss(C, posed_verts(V, t, th, ax), Ft)

    with torch.no_grad():
        before = float(loss())
    best, state, since, ran = float("inf"), None, 0, 0
    for step in range(int(args.get("iters", 300))):
        opt.zero_grad()
        val = loss()
        if float(val) < best - 1e-5:
            best, since, state = float(val), 0, (t.detach().clone(), th.detach().clone())
        else:
            since += 1
        val.backward()
        opt.step()
        ran = step + 1
        if since >= 40:
            break
    with torch.no_grad():
        if state is not None:
            t.copy_(state[0])
            th.copy_(state[1])
        after = float(loss())
    tr, theta = t.detach().cpu().numpy().astype(float), th.detach().cpu().numpy().astype(float)
    T = to_transform(scene.pose(row), Vw, tr, theta, axis)
    rot = [round(float(np.degrees(theta[0])), 3)] if axis is not None else \
        [round(float(x), 3) for x in np.degrees(theta)]
    return {"instance_id": iid, "transform": T.tolist(),
            "delta": {"translate": [round(float(x), 4) for x in tr], "rotate_deg": rot,
                      "axis": None if axis is None else axis.round(4).tolist()},
            "before": {"align_rms_m": round(before, 4)}, "after": {"align_rms_m": round(after, 4)},
            "cloud": {"source": source, "n_points": int(len(cloud))}, "iters_run": ran}


if __name__ == "__main__":
    main(run)
