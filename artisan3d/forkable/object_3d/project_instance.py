"""Carry one object's mask from one input view into another, through the depth: where should the
same object be in the other view, and how much of it is hidden there? The cross-view matching
example — fork it when it mislands (noisy depth, thin or reflective objects: `tol` is the knob).

args (--json): {src_view: int, mask_path: str (the object's mask in src_view),
                dst_view: int, tol: float (optional, default 0.02: a projected point is visible
                where its depth is within this fraction of dst_view's depth),
                out_dir: str (optional, default $OUTPUT_DIR/object_3d/projections)}
returns:       {predicted_bbox: [x1, y1, x2, y2] | None, footprint_path: str (the visible part,
                a mask in dst_view), occluded_fraction: float, overlay_path: str}
                # overlay_path → open it; pair the footprint with a sam3 mask in dst_view by
                # their overlap, or pass predicted_bbox to sam3 --box

How: the mask's pixels are back-projected at src_view's depth to world points, projected into
dst_view, and kept where dst_view's own depth agrees (otherwise something stands in front).
The math is in `forkable/shared/cross_view_ref.py`.
"""
import os

import numpy as np

from artisan3d.forkable._io import main
from artisan3d.forkable.shared import cross_view_ref as cvr

TOL = 0.02


def _views() -> list:
    import json
    with open(os.path.join(os.environ["OUTPUT_DIR"], "input.json")) as f:
        inp = json.load(f)
    return [{**p, "rgb_path": inp["frames"][i]} for i, p in enumerate(inp["camera_poses"])]


def run(args: dict) -> dict:
    import cv2

    views = _views()
    s, d = views[int(args["src_view"])], views[int(args["dst_view"])]
    tol = float(args.get("tol", TOL))
    out_dir = args.get("out_dir") or os.path.join(os.environ["OUTPUT_DIR"], "object_3d", "projections")
    os.makedirs(out_dir, exist_ok=True)

    sd = cvr.load_depth(s["depth_path"])
    H, W = sd.shape
    pts = cvr.unproject(cvr.load_mask(args["mask_path"]), sd, cvr.intrinsics(s, H, W), cvr.c2w(s))
    dd = cvr.load_depth(d["depth_path"])
    Hd, Wd = dd.shape
    Kd, c2wd = cvr.intrinsics(d, Hd, Wd), cvr.c2w(d)
    fp = cvr.visible_footprint(pts, Kd, c2wd, dd, tol)
    uu, _, _ = cvr.project(pts, Kd, c2wd, Hd, Wd)
    occluded = 1.0 - fp.sum() / len(uu) if len(uu) else 1.0

    stem = f"{os.path.splitext(os.path.basename(args['mask_path']))[0]}_v{int(args['src_view']):03d}" \
           f"_to_v{int(args['dst_view']):03d}"
    fpath = os.path.join(out_dir, f"footprint_{stem}.png")
    cv2.imwrite(fpath, fp.astype(np.uint8) * 255)
    bbox = None
    if fp.any():
        ys, xs = np.nonzero(fp)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    img = cvr.load_rgb(d["rgb_path"]).astype(np.float32)
    img[fp] = 0.5 * img[fp] + 0.5 * np.array([255.0, 60.0, 60.0])
    overlay = os.path.join(out_dir, f"overlay_{stem}.png")
    cv2.imwrite(overlay, img.astype(np.uint8)[..., ::-1])
    return {"predicted_bbox": bbox, "footprint_path": fpath,
            "occluded_fraction": round(float(occluded), 3), "overlay_path": overlay}


if __name__ == "__main__":
    main(run)
