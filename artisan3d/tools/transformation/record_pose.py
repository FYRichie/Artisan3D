"""`record_pose`: write one object's placed pose into its row in object_3d/instances.json.

    record_pose.py --id armchair --transform '[[...4x4...]]'
    record_pose.py --id armchair --transform transformation/init/armchair.json   (a file with "transform")
    record_pose.py --id armchair --blender object_3d/blender/armchair            (an export_object result)

--transform is a canonical->world 4x4 (what init_pose, fit and physics print); --blender takes the
object's matrix_world and turns it into one with the row's local_to_canonical. The pose must be a
proper rigid motion with scale: finite, last row [0, 0, 0, 1], a rotation with det > 0 (a mirror
turns every face inside out in a renderer and cannot be held by a simulator's pose).
Writes transform, placed: true and placed_on_mesh (the mesh file's signature: a later change of the
mesh leaves the object owed again). Nothing else in the row changes.
Prints JSON: {instance_id, transform, placed_on_mesh} or {error}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import run  # noqa: E402


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(run.run_dir(), p)


def _problem(T: np.ndarray) -> str:
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return "not a finite 4x4"
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
        return f"last row is {T[3].tolist()}, not [0, 0, 0, 1]"
    if np.linalg.det(T[:3, :3]) <= 0:
        return "the rotation has det <= 0 (a mirror or a collapse)"
    return ""


def record_pose(instance_id: str, transform: str = "", blender: str = "") -> dict:
    rows = run.read_json(run.path("instances"), []) or []
    row = next((r for r in rows if r.get("instance_id") == instance_id), None)
    if row is None:
        return {"error": f"no row {instance_id!r}"}
    if not (row.get("mesh_path") and os.path.exists(row["mesh_path"])):
        return {"error": f"{instance_id} has no mesh on disk"}
    if blender:
        exp = run.read_json(os.path.join(_abs(blender), "export.json"), None)
        if not exp:
            return {"error": f"no export.json in {blender}"}
        N = np.asarray(row.get("local_to_canonical", np.eye(4).tolist()), float)
        T = np.asarray(exp["matrix_world"], float) @ np.linalg.inv(N)
    else:
        src = transform.strip()
        if src.startswith("["):
            T = np.asarray(json.loads(src), float)
        else:
            got = run.read_json(_abs(src), None)
            if not (isinstance(got, dict) and "transform" in got):
                return {"error": f"{src} is neither a 4x4 nor a JSON file with a 'transform'"}
            T = np.asarray(got["transform"], float)
    bad = _problem(T.reshape(4, 4) if T.size == 16 else T)
    if bad:
        return {"error": f"pose refused: {bad}"}
    row.update(transform=T.reshape(4, 4).tolist(), placed=True,
               placed_on_mesh=run.file_sig(row["mesh_path"]))
    run.write_json(run.path("instances"), rows)
    return {"instance_id": instance_id, "transform": row["transform"],
            "placed_on_mesh": row["placed_on_mesh"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--id", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--transform", default="")
    src.add_argument("--blender", default="")
    a = ap.parse_args()
    print(json.dumps(record_pose(a.id, a.transform, a.blender)))


if __name__ == "__main__":
    main()
