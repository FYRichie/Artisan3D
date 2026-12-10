"""Where on one unit's atlas the renders disagree with the photographs: |render - photo| of every
input view that sees the unit, carried onto the atlas and averaged over the views that see each
texel. Only images and counts, no number to judge by — open the heat map and look. An example:
fork it to weigh views, to use one channel, or to carry another image (a depth error) instead.

args (--json): {unit: str,
                renders: str (a directory of Blender renders of the input cameras:
                         <dir>/view_NNN/rgb.png as render_views.py / render_passes.py write, or
                         <dir>/view_NNN.png), or
                diffs: str (a directory of compare.py difference images, diff_rgb_viewNNN.png,
                       directly or under view_NNN/; compare.py writes |render - frame| x 3),
                views: [int] (optional; default every view with an image),
                max_error: float (optional, default 0.25: the |render - photo| on 0..1 shown as the
                           top of the heat scale),
                overlay: bool (optional, default true: also the albedo with the heat over it),
                out_dir: str (optional; default texture/<unit>/error),
                tol_m: float (optional, default 0.02: how far a texel may be from the surface its
                       pixel shows and still count as seen)}
returns:       {unit, views_used: [views whose image was read and that see the unit],
                views_not_seeing: [...], texels_seen, texels_on_atlas,
                views_per_texel: {"1": texels seen by one view, "2": ..., ...},
                error_uv, views_uv, overlay?, error_npy, heat_scale}

error_uv.png: the mean |render - photo| (mean over RGB) per texel, inferno from 0 to max_error,
black where no view sees the texel. views_uv.png: grey = how many views saw the texel (white =
all used views). error_uv.npy: (H, W) float32, NaN where unseen, to threshold into a region.
A texel is carried from the pixel its world point projects onto in each view where the unit is
frontmost there (`select_region.texels_in_view`, from `texture.uv_raster` and `view_raster`).
"""
import os

import numpy as np

from artisan3d.forkable._io import main


def _image(args: dict, v: int):
    """|render - photo| (H, W) on 0..1 for view v, at the photo's size; None without an image."""
    import cv2

    from artisan3d.lib import run
    photo_path = run.views()[v]["rgb_path"]
    if args.get("renders"):
        d = args["renders"]
        for p in (os.path.join(d, f"view_{v:03d}", "rgb.png"), os.path.join(d, f"view_{v:03d}.png")):
            if os.path.exists(p):
                f = cv2.cvtColor(cv2.imread(photo_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
                r = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
                if r.shape[:2] != f.shape[:2]:
                    r = cv2.resize(r, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_AREA)
                return np.abs(r.astype(np.float32) / 255 - f).mean(-1)
        return None
    d = args["diffs"]
    for p in (os.path.join(d, f"diff_rgb_view{v:03d}.png"),
              os.path.join(d, f"view_{v:03d}", f"diff_rgb_view{v:03d}.png")):
        if os.path.exists(p):
            e = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 / 3.0
            pose = run.views()[v]
            H, W = int(pose["height"]), int(pose["width"])
            if e.shape[:2] != (H, W):
                e = cv2.resize(e, (W, H), interpolation=cv2.INTER_AREA)
            return e.mean(-1)
    return None


def run(args: dict) -> dict:
    import cv2
    from PIL import Image

    from artisan3d.lib import run as runlib
    from artisan3d.lib import texture
    from artisan3d.tools.texture import select_region as sr

    uid = args["unit"]
    if not (args.get("renders") or args.get("diffs")):
        return {"error": "give renders (a directory of renders) or diffs (compare.py's images)"}
    views = args.get("views")
    views = list(range(len(runlib.views()))) if views is None else [int(v) for v in views]
    tol = float(args.get("tol_m", 0.02))
    top = float(args.get("max_error", 0.25))
    cover = sr.texels(uid)["mask"]
    H, W = cover.shape
    total = np.zeros((H, W), np.float64)
    count = np.zeros((H, W), np.int32)
    used, unseen, missing = [], [], []
    for v in views:
        e = _image(args, v)
        if e is None:
            missing.append(v)
            continue
        seen, row, col = sr.texels_in_view(uid, v, tol)
        if not seen.any():
            unseen.append(v)
            continue
        total[seen] += e[row[seen], col[seen]]
        count[seen] += 1
        used.append(v)
    if not used:
        return {"error": f"no view both has an image and sees {uid}", "views_without_image": missing,
                "views_not_seeing": unseen}
    seen_any = count > 0
    err = np.where(seen_any, total / np.maximum(count, 1), np.nan).astype(np.float32)
    out_dir = args.get("out_dir") or os.path.join(texture.unit_dir(uid), "error")
    os.makedirs(out_dir, exist_ok=True)
    npy = os.path.join(out_dir, "error_uv.npy")
    np.save(npy, err)
    lvl = (np.clip(np.nan_to_num(err) / max(top, 1e-6), 0, 1) * 255).astype(np.uint8)
    heat = cv2.cvtColor(cv2.applyColorMap(lvl, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    heat[~seen_any] = 0
    paths = {"error_uv": os.path.join(out_dir, "error_uv.png"), "views_uv": os.path.join(out_dir, "views_uv.png")}
    Image.fromarray(heat).save(paths["error_uv"])
    Image.fromarray((count * (255.0 / len(used))).clip(0, 255).astype(np.uint8)).save(paths["views_uv"])
    if args.get("overlay", True):
        alb = texture.read_maps(uid, ["albedo"]).get("albedo")
        if alb is not None:
            o = (alb * 255).astype(np.float32)
            o[seen_any] = 0.35 * o[seen_any] + 0.65 * heat[seen_any]
            paths["overlay"] = os.path.join(out_dir, "albedo_error.png")
            Image.fromarray(o.astype(np.uint8)).save(paths["overlay"])
    hist = np.bincount(count[cover], minlength=len(used) + 1)
    return {"unit": uid, "views_used": used, "views_not_seeing": unseen, "views_without_image": missing,
            "texels_seen": int(seen_any.sum()), "texels_on_atlas": int(cover.sum()),
            "views_per_texel": {str(k): int(n) for k, n in enumerate(hist) if k > 0 and n},
            **paths, "error_npy": npy, "heat_scale": [0.0, top]}


if __name__ == "__main__":
    main(run)
