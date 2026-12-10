"""`record_object`: write (or change) one object's row in object_3d/instances.json.

    record_object.py --id armchair --label "armchair" --sam3d object_3d/sam3d/armchair
    record_object.py --id table --label "table" --blender object_3d/blender/table
    record_object.py --id chair_2 --copy-of chair_1 --blender object_3d/blender/chair_2
    record_object.py --id mirror --label "framed painting" --recessed-in false

The mesh comes from ONE of
  --sam3d DIR     a `sam3d` result: its mesh (already canonical) and canonical_to_world
  --blender DIR   an `export_object` result: the mesh in the object's local coordinates and its
                  matrix_world. It is put into SAM 3D's canonical space — local +Z becomes +Y,
                  centred on its box, largest side 1 — and the row's transform is matrix_world
                  times the inverse of that, so the object stands where you built it.
  --copy-of ID    the same mesh as object ID, at the pose of --blender DIR's matrix_world (the
                  copy is a duplicate of ID's Blender object). The row joins ID's group.
or none, to change only the given fields of an existing row (label, recessed_in, notes).

The mesh is copied to object_3d/meshes/<id>.obj and must be valid (closed, no non-manifold
edges, no degenerate or duplicate faces, consistent winding): an invalid mesh is refused with
what is wrong. A new mesh or pose leaves the row unplaced (transformation places it again); the
copies of an object whose mesh changes follow it. Changing the id itself is remove + record.
Prints JSON: {instance_id, row, copies_updated} or {error}.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import mesh_check, run  # noqa: E402

#: Blender local axes -> SAM 3D canonical axes: x stays, +Z (up) becomes +Y, +Y becomes -Z.
BLENDER_TO_CANONICAL = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(run.run_dir(), p)


def _bool(s):
    return None if s is None else str(s).lower() in ("1", "true", "yes")


def _to_canonical(V: np.ndarray) -> np.ndarray:
    """local -> canonical 4x4: rotate to +Y up, centre on the box, scale the largest side to 1."""
    R = BLENDER_TO_CANONICAL
    W = V @ R.T
    lo, hi = W.min(0), W.max(0)
    s = 1.0 / max(float((hi - lo).max()), 1e-9)
    N = np.eye(4)
    N[:3, :3] = s * R
    N[:3, 3] = -s * (lo + hi) / 2.0
    return N


def record_object(instance_id: str, label: str | None = None, sam3d: str = "", blender: str = "",
                  copy_of: str = "", recessed_in=None, notes: str | None = None) -> dict:
    import trimesh

    rows = run.read_json(run.path("instances"), []) or []
    by_id = {r.get("instance_id"): r for r in rows}
    row = dict(by_id.get(instance_id) or {"instance_id": instance_id})
    copies_updated = []
    mesh_dst = os.path.join(os.path.dirname(run.path("instances")), "meshes", f"{instance_id}.obj")

    if copy_of:
        src = by_id.get(copy_of)
        if not (src and src.get("mesh_path")):
            return {"error": f"no recorded object {copy_of!r} with a mesh to copy"}
        if src.get("copy_of"):
            return {"error": f"{copy_of} is itself a copy of {src['copy_of']}: copy that one"}
        if not blender:
            return {"error": "--copy-of needs --blender <export of the copy> for its pose"}
        exp = run.read_json(os.path.join(_abs(blender), "export.json"), None)
        if not exp:
            return {"error": f"no export.json in {blender}"}
        N = np.asarray(src.get("local_to_canonical", np.eye(4).tolist()), float)
        row.update(mesh_path=src["mesh_path"], copy_of=copy_of, source=src.get("source"),
                   transform=(np.asarray(exp["matrix_world"], float) @ np.linalg.inv(N)).tolist(),
                   local_to_canonical=N.tolist(), group_id=src.get("group_id") or f"g_{copy_of}",
                   is_canonical=False, placed=False)
        row.setdefault("label", src.get("label"))
        by_id[copy_of] = {**src, "group_id": row["group_id"], "is_canonical": True}
    elif sam3d or blender:
        if sam3d:
            res = run.read_json(os.path.join(_abs(sam3d), "result.json"), None)
            if not res or not os.path.isfile(res.get("mesh_path", "")):
                return {"error": f"no sam3d result with a mesh in {sam3d}"}
            mesh = trimesh.load(res["mesh_path"], force="mesh", process=False)
            T, N = np.asarray(res["canonical_to_world"], float), np.eye(4)
            extra = {"source": "generated:sam3d",
                     "masks": [{"view_idx": res["view"], "mask_path": res["mask_path"]}]}
        else:
            exp = run.read_json(os.path.join(_abs(blender), "export.json"), None)
            if not exp or not os.path.isfile(exp.get("mesh_path", "")):
                return {"error": f"no export.json with a mesh in {blender}"}
            mesh = trimesh.load(exp["mesh_path"], force="mesh", process=False)
            N = _to_canonical(np.asarray(mesh.vertices, float))
            mesh.apply_transform(N)
            T = np.asarray(exp["matrix_world"], float) @ np.linalg.inv(N)
            extra = {"source": "built:blender"}
        bad = mesh_check.problems(mesh)
        if bad:
            return {"error": "mesh not valid: " + "; ".join(bad)}
        os.makedirs(os.path.dirname(mesh_dst), exist_ok=True)
        if sam3d:
            shutil.copy2(res["mesh_path"], mesh_dst)
        else:
            mesh.export(mesh_dst)
        N_old = np.asarray(row.get("local_to_canonical", np.eye(4).tolist()), float)
        row.update(mesh_path=mesh_dst, transform=T.tolist(), local_to_canonical=N.tolist(),
                   placed=False, **extra)
        row.pop("copy_of", None)
        for r in by_id.values():                       # the copies follow the new canonical frame
            if r.get("copy_of") == instance_id:
                r["transform"] = (np.asarray(r["transform"], float) @ N_old @ np.linalg.inv(N)).tolist()
                r["local_to_canonical"], r["placed"] = N.tolist(), False
                copies_updated.append(r["instance_id"])
    elif instance_id not in by_id:
        return {"error": f"no row {instance_id!r}: a new object needs --sam3d, --blender or --copy-of"}

    if label is not None:
        row["label"] = row["object_type"] = label
    row.setdefault("object_type", row.get("label"))
    if recessed_in is not None:
        row["recessed_in"] = bool(recessed_in)
    row.setdefault("recessed_in", False)
    if notes is not None:
        row["notes"] = notes
    by_id[instance_id] = row
    order = [r.get("instance_id") for r in rows]
    out = [by_id[i] for i in order if i in by_id] + [by_id[instance_id]] * (instance_id not in order)
    run.write_json(run.path("instances"), out)
    return {"instance_id": instance_id, "row": row, "copies_updated": copies_updated}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--id", required=True, dest="instance_id")
    ap.add_argument("--label")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--sam3d", default="")
    src.add_argument("--copy-of", default="", dest="copy_of")
    ap.add_argument("--blender", default="")
    ap.add_argument("--recessed-in", dest="recessed_in", help="true | false")
    ap.add_argument("--notes")
    a = vars(ap.parse_args())
    if a["sam3d"] and a["blender"]:
        ap.error("--sam3d and --blender are two different meshes: give one")
    a["recessed_in"] = _bool(a["recessed_in"])
    print(json.dumps(record_object(**a), default=str))


if __name__ == "__main__":
    main()
