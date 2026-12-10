"""`sam3d`: a mesh from one mask in one input view (SAM 3D), with its starting pose in the room.

    python artisan3d/tools/object_3d/sam3d.py --view 3 --mask <mask_path> --name armchair

SAM 3D sees one image: give it the view where the object is largest and least hidden. A minute or
two per call (the model loads each time, ~40 s).

Writes object_3d/sam3d/<name>/mesh.obj — in SAM 3D's CANONICAL space (centred, largest side 1,
+Y up) — and result.json beside it. The mesh is cleaned and simplified (CuMesh, then MeshFix where
a piece opened) and checked for validity.
Prints JSON: {name, mesh_path, canonical_to_world (4x4: the mesh's pose in the room, as SAM 3D read
it from this view), view, mask_path, simplified, stats: {faces_before, faces_after, kept, problems}}.
Import it into Blender at canonical_to_world to look at it; `record_object --sam3d <dir>` records it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from artisan3d.lib import run  # noqa: E402


def sam3d(view: int, mask: str, name: str) -> dict:
    from artisan3d.forkable.shared import cross_view_ref as cvr
    from artisan3d.lib import models

    views = run.views()
    if not 0 <= view < len(views):
        return {"error": f"no view {view}: the run has views 0..{len(views) - 1}"}
    if not os.path.isfile(mask):
        return {"error": f"no mask at {mask}"}
    pose = views[view]
    depth = cvr.load_depth(pose["depth_path"])
    H, W = depth.shape
    m = cvr.load_mask(mask)
    if m.shape != (H, W):
        return {"error": f"mask is {m.shape[::-1]}, view {view} is {W}x{H}"}
    if not m.any():
        return {"error": "the mask is empty"}
    out_dir = os.path.join(os.path.dirname(run.path("instances")), "sam3d", name)
    res = models.sam3d_mesh(cvr.load_rgb(pose["rgb_path"]), m, depth, cvr.intrinsics(pose, H, W),
                            cvr.c2w(pose), os.path.join(out_dir, "mesh.obj"))
    res = {"name": name, **res, "view": view, "mask_path": os.path.abspath(mask)}
    run.write_json(os.path.join(out_dir, "result.json"), res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--view", type=int, required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--name", required=True, help="the folder under object_3d/sam3d/ (e.g. the object id)")
    a = ap.parse_args()
    print(json.dumps(sam3d(a.view, a.mask, a.name)))


if __name__ == "__main__":
    main()
