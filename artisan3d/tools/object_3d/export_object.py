"""Write one Blender object's mesh, in its OWN (local) coordinates, and its pose, so `record_object`
can record it. Runs INSIDE Blender, through `execute_blender_code`:

    from artisan3d.tools.object_3d import export_object
    print(export_object.export("wooden_chair"))

export(name, out_dir="") -> {object, mesh_path, matrix_world, export_path}
  mesh.obj      the evaluated mesh (modifiers applied), triangulated, in the object's local
                coordinates (Blender axes, +Z up) — no axis conversion, no transform applied
  export.json   {object, mesh_path, matrix_world (4x4, local -> world)}
Default out_dir: $OUTPUT_DIR/object_3d/blender/<name>/. Then, in Bash:
    python artisan3d/tools/object_3d/record_object.py --id <id> --blender <out_dir>
A copy of a recorded object (a duplicate of its Blender object, same mesh) is exported the same
way and recorded with --copy-of: only its pose is used.
"""
import json
import os

import numpy as np

import bpy


def export(name: str, out_dir: str = "") -> dict:
    ob = bpy.data.objects[name]
    bpy.context.view_layer.update()
    out_dir = out_dir or os.path.join(os.environ.get("OUTPUT_DIR", ""), "object_3d", "blender", name)
    os.makedirs(out_dir, exist_ok=True)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        V = np.empty(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get("co", V)
        T = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", T)
    finally:
        ev.to_mesh_clear()
    V, T = V.reshape(-1, 3), T.reshape(-1, 3)
    mesh_path = os.path.join(out_dir, "mesh.obj")
    with open(mesh_path, "w") as f:
        f.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in V))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in T))
    out = {"object": name, "mesh_path": mesh_path,
           "matrix_world": [list(r) for r in ob.matrix_world]}
    path = os.path.join(out_dir, "export.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return {**out, "export_path": path, "n_faces": int(len(T))}
