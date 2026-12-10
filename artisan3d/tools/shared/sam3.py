"""`sam3`: SAM 3 masks in one input view — by name, by box, or by click. Any stage may use it.

    python artisan3d/tools/shared/sam3.py --view 3 --text "wooden chair"
    python artisan3d/tools/shared/sam3.py --view 3 --box 410 220 690 610
    python artisan3d/tools/shared/sam3.py --view 3 --point 552 431 [--point ...]

--text and --box go into one grounding pass (a box with text refines it; a box alone segments
what is inside it) and return every instance at a score >= --conf (default 0.3); --keep best keeps
only the top one. Each --point returns SAM 3's best mask around that click.

Writes object_3d/masks/view_NNN/<name>_<k>.png (a mask: white = the object) and one overlay of all
of them over the frame, overlay_<name>.png — open it to see what you got.
Prints JSON: {view, masks: [{mask_path, bbox [x1, y1, x2, y2], score, area_px}], overlay_path}.
A mask is what `sam3d` meshes from; nothing is recorded until `record_object`.

--for <instance_id> (with --keep best, or a single mask) adds {view_idx, mask_path} to that
object's row in object_3d/instances.json — its `masks`, which init_pose and the cloud fit read; a
mask of that row in the same view is replaced. Nothing else in the row changes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import run  # noqa: E402


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")[:40] or "mask"


def _color(i: int) -> np.ndarray:
    return np.random.default_rng(i + 1).integers(60, 255, size=3).astype(np.float32)


def attach(instance_id: str, view: int, mask_path: str) -> str:
    """Add the mask to the row's `masks` (replacing that view's), or say why not."""
    rows = run.read_json(run.path("instances"), []) or []
    row = next((r for r in rows if r.get("instance_id") == instance_id), None)
    if row is None:
        return f"no row {instance_id!r}: the mask was written but not attached"
    row["masks"] = [m for m in row.get("masks") or [] if int(m.get("view_idx", -1)) != view] \
        + [{"view_idx": view, "mask_path": os.path.abspath(mask_path)}]
    run.write_json(run.path("instances"), rows)
    return ""


def sam3(view: int, text: str = "", box: list | None = None, point: list | None = None,
         conf: float = 0.3, keep: str = "all", name: str = "", for_id: str = "") -> dict:
    import cv2

    from artisan3d.lib import models

    views = run.views()
    if not 0 <= view < len(views):
        return {"error": f"no view {view}: the run has views 0..{len(views) - 1}"}
    rgb_path = views[view]["rgb_path"]
    found = models.sam3_masks(rgb_path, text=text or None, boxes=box or None, points=point or None,
                              conf=conf)
    if keep == "best" and found:
        found = [max(found, key=lambda c: c[2])]
    stem = _slug(name or text or ("box" if box else "point"))
    out_dir = os.path.join(os.path.dirname(run.path("instances")), "masks", f"view_{view:03d}")
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.cvtColor(cv2.imread(rgb_path), cv2.COLOR_BGR2RGB).astype(np.float32)
    masks = []
    for k, (m, bb, sc) in enumerate(found):
        p = os.path.join(out_dir, f"{stem}_{k}.png")
        cv2.imwrite(p, m.astype(np.uint8) * 255)
        img[m] = 0.5 * img[m] + 0.5 * _color(k)
        masks.append({"mask_path": p, "bbox": [round(v, 1) for v in bb] if bb else None,
                      "score": round(sc, 3), "area_px": int(m.sum())})
    overlay = os.path.join(out_dir, f"overlay_{stem}.png")
    cv2.imwrite(overlay, img.astype(np.uint8)[..., ::-1])
    out = {"view": view, "masks": masks, "overlay_path": overlay}
    if for_id:
        if len(masks) != 1:
            out["attached"] = f"not attached: --for needs exactly one mask, got {len(masks)} (use --keep best)"
        else:
            err = attach(for_id, view, masks[0]["mask_path"])
            out["attached"] = err or f"added to {for_id}'s masks (view {view})"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--view", type=int, required=True)
    ap.add_argument("--text", default="")
    ap.add_argument("--box", type=float, nargs=4, action="append", metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--point", type=float, nargs=2, action="append", metavar=("X", "Y"))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--keep", choices=["all", "best"], default="all")
    ap.add_argument("--name", default="", help="file stem of the masks (default: the text)")
    ap.add_argument("--for", default="", dest="for_id", help="attach the one mask to this object's row")
    a = ap.parse_args()
    if not (a.text or a.box or a.point):
        ap.error("give --text, --box or --point")
    print(json.dumps(sam3(a.view, a.text, a.box, a.point, a.conf, a.keep, a.name, a.for_id)))


if __name__ == "__main__":
    main()
