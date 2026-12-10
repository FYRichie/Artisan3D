"""Write the room built in Blender to the run's files. Runs INSIDE Blender, through
`execute_blender_code`:

    from artisan3d.tools.background import export_room
    print(export_room.export())

export(parts="room", openings="openings") -> {room_path, parts_path, openings_path, n_parts,
                                              n_faces, n_openings, invalid: {part_id: [problem]}}

  every mesh object in collection `parts` is one PART: its id is the object's name (or its
  `part_id` property), its kind the `kind` property, else the name's prefix (wall_3 -> wall;
  floor, ceiling, wall, reveal, else other). Its faces, modifiers applied, at its world pose,
  triangulated, go into background/room.obj, one part after another; background/parts.json lists
  each part's face indices there.
  every mesh object in collection `openings` is one OPENING (a window or door you can see
  through): its vertices, in order, are the outline of the hole (an `outline_region` result is
  one); its kind the `kind` property (default window). background/openings.json gets
  {id, kind, wall, plane_axis, plane_value, contour_world}; `wall` is the side of the room it
  is on (+X, -X, +Y, -Y, floor, ceiling), which is where the environment light is let in.

`load_run` reads these files back the same way, so build, export, load is a round trip.
Every part must be a VALID closed mesh (closed, no non-manifold edges, no degenerate or
duplicate faces, consistent winding) with real thickness; `invalid` names each that is not and
why (the files are still written; completeness owes the part until it is fixed).
"""
import json
import os

import numpy as np

import bpy

KINDS = ("floor", "ceiling", "wall", "reveal")


def _write_json(path, data):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def _world_tris(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        V = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", V)
        T = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", T)
    finally:
        ev.to_mesh_clear()
    M = np.asarray(obj.matrix_world, float)
    V = V.reshape(-1, 3)
    return V @ M[:3, :3].T + M[:3, 3], T.reshape(-1, 3)


def problems(V, F) -> list:
    """The fixed properties of a valid closed mesh (the same as lib/mesh_check.py)."""
    out = []
    if not len(F):
        return ["no faces"]
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    if (counts == 1).any():
        out.append(f"not closed: {int((counts == 1).sum())} open edges")
    if (counts > 2).any():
        out.append(f"non-manifold: {int((counts > 2).sum())} edges shared by 3+ faces")
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    if (area <= 1e-12).any():
        out.append(f"{int((area <= 1e-12).sum())} degenerate faces")
    dup = len(F) - len(np.unique(np.sort(F, axis=1), axis=0))
    if dup:
        out.append(f"{dup} duplicate faces")
    if not (counts > 2).any():
        directed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        _, dc = np.unique(directed, axis=0, return_counts=True)
        if (dc > 1).any():
            out.append("inconsistent winding")
    return out


def _weld(V, F, tol=1e-6):
    """Vertices at one position become one (a part exported from separate pieces shares its seams)."""
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return V[first], inv.reshape(-1)[F]


def _kind(obj) -> str:
    k = str(obj.get("kind") or "")
    if k:
        return k
    head = obj.name.split("_")[0].lower()
    return head if head in KINDS else "other"


def export(parts: str = "room", openings: str = "openings") -> dict:
    run_dir = os.environ.get("OUTPUT_DIR", "")
    bg = os.path.join(run_dir, "background")
    os.makedirs(bg, exist_ok=True)
    col = bpy.data.collections.get(parts)
    objs = sorted([o for o in (col.objects if col else []) if o.type == "MESH"], key=lambda o: o.name)
    if not objs:
        return {"error": f"no mesh object in collection {parts!r}"}
    Vs, Fs, rows, invalid, base, nf = [], [], [], {}, 0, 0
    allV = []
    for o in objs:
        V, F = _weld(*_world_tris(o))
        allV.append(V)
        pid = str(o.get("part_id") or o.name)
        bad = problems(V, F)
        if bad:
            invalid[pid] = bad
        area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        rows.append({"part_id": pid, "kind": _kind(o), "faces": list(range(nf, nf + len(F))),
                     "n_faces": int(len(F)), "area_m2": round(float(area.sum()), 4),
                     "centroid": V.mean(0).round(4).tolist(), "aabb_min": V.min(0).round(4).tolist(),
                     "aabb_max": V.max(0).round(4).tolist(),
                     "extent_m": (V.max(0) - V.min(0)).round(4).tolist(), "opening_ids": []})
        Vs.append(V)
        Fs.append(F + base)
        base += len(V)
        nf += len(F)
    V, F = np.concatenate(Vs), np.concatenate(Fs)
    room_path = os.path.join(bg, "room.obj")
    tmp = f"{room_path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in V))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))
    os.replace(tmp, room_path)

    centre = (V.min(0) + V.max(0)) / 2.0
    ops = []
    ocol = bpy.data.collections.get(openings)
    for o in sorted([o for o in (ocol.objects if ocol else []) if o.type == "MESH"], key=lambda o: o.name):
        M = np.asarray(o.matrix_world, float)
        P = np.array([tuple(v.co) for v in o.data.vertices], float)
        if len(P) < 3:
            continue
        P = P @ M[:3, :3].T + M[:3, 3]
        ax = int(np.argmin(P.max(0) - P.min(0)))
        side = float(P[:, ax].mean() - centre[ax])
        wall = ("ceiling" if side > 0 else "floor") if ax == 2 else f"{'+' if side > 0 else '-'}{'XYZ'[ax]}"
        ops.append({"id": o.name, "kind": str(o.get("kind") or "window"), "wall": wall,
                    "plane_axis": ax, "plane_value": round(float(P[:, ax].mean()), 5),
                    "contour_world": P.round(5).tolist()})
    parts_path, openings_path = os.path.join(bg, "parts.json"), os.path.join(bg, "openings.json")
    _write_json(parts_path, {"parts": rows})
    _write_json(openings_path, ops)
    return {"room_path": room_path, "parts_path": parts_path, "openings_path": openings_path,
            "n_parts": len(rows), "n_faces": int(len(F)), "n_openings": len(ops), "invalid": invalid}
