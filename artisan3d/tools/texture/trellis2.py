"""`trellis2`: one object's first maps from one input view (Trellis2), on the object's own mesh.

    python artisan3d/tools/texture/trellis2.py --id armchair --view 3
    python artisan3d/tools/texture/trellis2.py --id armchair --view 3 --mask <mask_path>

Trellis2 sees one image: give it the view where the object is largest and least hidden. The mask
defaults to the object's own mask in that view (its instances.json row). About two minutes per call
(the model loads each time, ~60 s), one GPU.

The maps are baked on the object's mesh as it is recorded now, in PREPARED coordinates
(`lib/texture.py`): its atlas is the unit's current UV mesh when that was made on this mesh, else
the mesh file's own UVs, else a new xatlas unwrap. Writes texture/<id>/: albedo, roughness, metallic,
transparency (Trellis2's opacity estimate, as transmission), a flat normal map, textured.glb,
built_on.json, and trellis_input.png (the cut-out it was given — look at it).
Prints JSON: {unit, view, mask_path, input_path, maps {name: path}, mesh_path, atlas, n_faces,
texture_size, seconds}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import run, texture  # noqa: E402


def _atlas(uid: str, mesh_path: str, V: np.ndarray, F: np.ndarray):
    """(Vp, F, UV, how) in prepared coordinates: the unit's current UV mesh when it was built on
    this mesh file, else the file's own UVs, else xatlas."""
    built = run.read_json(os.path.join(texture.unit_dir(uid), texture.BUILT_ON), {}) or {}
    got = texture.read_mesh(uid)
    if got is not None and built.get("mesh_path") == os.path.abspath(mesh_path) \
            and built.get("mesh_sig") == run.file_sig(mesh_path):
        return (*got, "kept")
    import trimesh
    _, centre, extent = texture.prepare(V)
    m = trimesh.load(mesh_path, force="mesh", process=False)
    uv = getattr(m.visual, "uv", None)
    if uv is not None and len(uv) == len(m.vertices):
        Vm, Fm, UV, how = np.asarray(m.vertices, float), np.asarray(m.faces, np.int64), np.asarray(uv, float), "mesh"
    else:
        import xatlas
        vmap, Fm, UV = xatlas.parametrize(V.astype(np.float32), F.astype(np.uint32))
        Vm, Fm, UV, how = V[vmap], Fm.astype(np.int64), UV.astype(float), "xatlas"
    return (Vm - centre) * (texture.SCALE / max(extent, 1e-12)), Fm, UV, how


def trellis2(instance_id: str, view: int, mask: str = "", texture_size: int = 2048) -> dict:
    from artisan3d.forkable.shared import cross_view_ref as cvr
    from artisan3d.lib import trellis2 as model

    t0 = time.time()
    row = next((r for r in run.instances() if r.get("instance_id") == instance_id), None)
    if row is None or not row.get("mesh_path") or not os.path.isfile(row["mesh_path"]):
        return {"error": f"no recorded object {instance_id!r} with a mesh"}
    views = run.views()
    if not 0 <= view < len(views):
        return {"error": f"no view {view}: the run has views 0..{len(views) - 1}"}
    if not mask:
        mask = next((m.get("mask_path", "") for m in row.get("masks") or []
                     if m.get("view_idx") == view), "")
        if not mask:
            seen = sorted(m.get("view_idx") for m in row.get("masks") or [])
            return {"error": f"{instance_id} has no mask in view {view} (its masks: views {seen}); "
                             "pass --mask"}
    if not os.path.isfile(mask):
        return {"error": f"no mask at {mask}"}
    rgb = cvr.load_rgb(views[view]["rgb_path"])
    m = cvr.load_mask(mask)
    if m.shape != rgb.shape[:2]:
        return {"error": f"mask is {m.shape[::-1]}, view {view} is {rgb.shape[1]}x{rgb.shape[0]}"}
    if not m.any():
        return {"error": "the mask is empty"}

    V, F, _ = texture.source_mesh(instance_id)
    Vp, Fp, UV, how = _atlas(instance_id, row["mesh_path"], V, F)
    rgba = model.cutout(rgb, m)
    d = texture.unit_dir(instance_id)
    os.makedirs(d, exist_ok=True)
    from PIL import Image
    input_path = os.path.join(d, "trellis_input.png")
    Image.fromarray(rgba, "RGBA").save(input_path)

    maps = model.texture_maps(rgba, Vp, Fp, UV, texture_size=texture_size)
    H, W = maps["albedo"].shape[:2]
    maps["normal"] = np.broadcast_to(np.array(texture.FLAT_NORMAL, np.uint8), (H, W, 3)).copy()
    paths = texture.write_maps(instance_id, maps)
    mesh_path = texture.write_mesh(instance_id, Vp, Fp, UV)
    return {"unit": instance_id, "view": view, "mask_path": os.path.abspath(mask), "input_path": input_path,
            "maps": paths, "mesh_path": mesh_path, "atlas": how, "n_faces": int(len(Fp)),
            "texture_size": int(W), "seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--id", required=True, dest="instance_id")
    ap.add_argument("--view", type=int, required=True)
    ap.add_argument("--mask", default="", help="default: the object's mask in that view")
    ap.add_argument("--texture-size", type=int, default=2048, dest="texture_size")
    a = ap.parse_args()
    print(json.dumps(trellis2(a.instance_id, a.view, a.mask, a.texture_size)))


if __name__ == "__main__":
    main()
