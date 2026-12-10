"""`load_run`: build the Blender scene from the run's files, replacing what the scene held. Runs
INSIDE Blender, through `execute_blender_code`:

    from artisan3d.tools.shared import load_run
    print(load_run.load())                 # the session's run (OUTPUT_DIR); load(run_dir=...) for another

What the scene holds after it, one collection each:
  cameras       view_000 ...: posed and FOV-matched to the input views. Custom properties: view,
                frame, depth_path, normal_path, width, height.
  input_points  the input depth back-projected (every `point_stride`-th pixel), coloured by the
                frames. Hidden from renders (`hide_render`) until you turn it on.
  room          one object per room part (background/parts.json), named by its part id (custom
                properties part_id, kind); faces of room.obj in no part go to `room_rest`.
  openings      one outline per opening (background/openings.json): a flat face over the hole,
                named by its id (custom property kind). Hidden from renders.
  objects       one object per meshed object (object_3d/instances.json): the mesh in its own frame,
                the pose (`transform`) on matrix_world. Custom properties: instance_id, mesh_path,
                placed, recessed_in.
  lights        the sun and the light portals over the openings (lighting/lighting.json)
Every vertex is read exactly as the file holds it (no axis conversion). Texture and lighting are
always loaded:
  texture/<unit>/            albedo.png, roughness.png, metallic.png, normal.png (+ transparency.png
                             for an object) and the mesh the maps were baked on, with its UVs:
                             an object's textured.glb, a room part's prepared.npz {vertices, faces,
                             uv} — both the unit-cube "prepared" mesh: prepared = (mesh - centre) *
                             0.99999 / extent, on the object's canonical box or the part's world box
  lighting/lighting.json     hdri_path, env {rotation_deg, intensity_scale, sun {direction (the way
                             the light travels), irradiance, angular_diameter_deg}}, light_sources
                             [{object_id (a unit: an instance_id or a part_id), emission_map
                             (lighting/<unit>/emission.png, on the unit's atlas), emission_color,
                             emission_scale}]
A baked unit's mesh is REPLACED by the one its maps were baked on (an object stays in its canonical
frame on matrix_world, vertices merged so it stays closed; Blender keeps UVs per face corner); a
bake that no longer matches its part is left grey and named in a note. The material is the one the
run was scored with: Principled BSDF, single-scatter GGX, transparency as Transmission Weight
(never Alpha), emission at the solved radiance: emission_map (sRGB, read as linear) x
emission_color x emission_scale on the unit's UVs (a light source with no texture does not glow). The world is the solved environment map with light
portals over the openings, and the sun; anything not made yet is grey, the world a dim neutral one.

Blender's own Python runs this: bpy and numpy only.
"""
import json
import math
import os
import struct

import numpy as np

import bpy
from mathutils import Matrix, Vector

COLLECTIONS = ("cameras", "input_points", "room", "openings", "objects", "lights")


def _read_json(path: str, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read_obj(path: str) -> tuple:
    """(vertices (N,3) float64, triangles (M,3) int64) of an OBJ, polygons fanned into triangles."""
    verts, faces = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append(line.split()[1:4])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                faces += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    return np.asarray(verts, np.float64).reshape(-1, 3), np.asarray(faces, np.int64).reshape(-1, 3)


def _mesh_object(name: str, verts, faces, collection):
    verts = np.asarray(verts, np.float32).reshape(-1, 3)
    faces = np.asarray(faces, np.int32).reshape(-1, 3)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.reshape(-1))
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.reshape(-1))
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    # flat: every face shows its own normal, as from_pydata builds it (low-level polygons default
    # to smooth, which interpolates vertex normals across every edge)
    mesh.polygons.foreach_set("use_smooth", np.zeros(len(faces), bool))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def _grey(name: str):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.6, 0.6, 0.6, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.9
    return mat


def _camera(i: int, pose: dict, frame: str, collection):
    name = f"view_{i:03d}"
    data = bpy.data.cameras.new(name)
    data.lens_unit, data.sensor_fit = "FOV", "HORIZONTAL"
    data.angle = float(pose.get("fov") or np.radians(60.0))
    data.clip_start, data.clip_end = 0.01, 1000.0
    obj = bpy.data.objects.new(name, data)
    m = [float(x) for x in np.asarray(pose["c2w_matrix"], float).reshape(-1)]
    obj.matrix_world = Matrix((m[0:4], m[4:8], m[8:12], m[12:16]))
    obj["view"], obj["frame"] = i, frame
    obj["depth_path"], obj["normal_path"] = pose.get("depth_path", ""), pose.get("normal_path", "")
    obj["width"], obj["height"] = int(pose.get("width") or 1024), int(pose.get("height") or 768)
    collection.objects.link(obj)
    return obj


def _frame_rgb(path: str, H: int, W: int):
    if not (path and os.path.exists(path)):
        return None
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        rgb = px.reshape(h, w, 4)[::-1, :, :3]
    finally:
        bpy.data.images.remove(img)
    if (h, w) != (H, W):
        ys = (np.arange(H) * h / H).astype(int)
        xs = (np.arange(W) * w / W).astype(int)
        rgb = rgb[ys][:, xs]
    return rgb


def _points(views: list, frames: list, stride: int):
    pos, col = [], []
    for i, pose in enumerate(views):
        dp = pose.get("depth_path", "")
        if not (dp and os.path.exists(dp)):
            continue
        d = np.load(dp).astype(np.float64)
        d = d[..., 0] if d.ndim == 3 else d
        H, W = d.shape
        fx = (W / 2.0) / np.tan(float(pose.get("fov") or np.radians(60.0)) / 2.0)
        vs, us = np.mgrid[0:H:stride, 0:W:stride]
        z = d[vs, us]
        ok = np.isfinite(z) & (z > 0)
        vs, us, z = vs[ok], us[ok], z[ok]
        cam = np.stack([(us - W / 2.0) / fx * z, -(vs - H / 2.0) / fx * z, -z, np.ones_like(z)], 1)
        c2w = np.asarray(pose["c2w_matrix"], float).reshape(4, 4)
        pos.append((c2w @ cam.T).T[:, :3])
        rgb = _frame_rgb(frames[i] if i < len(frames) else "", H, W)
        col.append(rgb[vs, us] if rgb is not None else np.full((len(z), 3), 0.7))
    if not pos:
        return None, None
    return np.concatenate(pos), np.concatenate(col)


def _point_object(pos, col, collection, radius: float = 0.01):
    mesh = bpy.data.meshes.new("input_points")
    mesh.vertices.add(len(pos))
    mesh.vertices.foreach_set("co", np.asarray(pos, np.float32).reshape(-1))
    attr = mesh.color_attributes.new("color", "FLOAT_COLOR", "POINT")
    rgba = np.concatenate([np.asarray(col, np.float32), np.ones((len(col), 1), np.float32)], 1)
    attr.data.foreach_set("color", rgba.reshape(-1))
    mesh.update()
    obj = bpy.data.objects.new("input_points", mesh)
    collection.objects.link(obj)

    mat = bpy.data.materials.new("input_points_mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    a, e, o = (nt.nodes.new(t) for t in ("ShaderNodeAttribute", "ShaderNodeEmission",
                                          "ShaderNodeOutputMaterial"))
    a.attribute_name = "color"
    nt.links.new(a.outputs["Color"], e.inputs["Color"])
    nt.links.new(e.outputs["Emission"], o.inputs["Surface"])

    gn = bpy.data.node_groups.new("input_points_gn", "GeometryNodeTree")
    gn.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    gn.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi, go = gn.nodes.new("NodeGroupInput"), gn.nodes.new("NodeGroupOutput")
    m2p, sm = gn.nodes.new("GeometryNodeMeshToPoints"), gn.nodes.new("GeometryNodeSetMaterial")
    m2p.inputs["Radius"].default_value = radius
    sm.inputs["Material"].default_value = mat
    gn.links.new(gi.outputs["Geometry"], m2p.inputs["Mesh"])
    gn.links.new(m2p.outputs["Points"], sm.inputs["Geometry"])
    gn.links.new(sm.outputs["Geometry"], go.inputs["Geometry"])
    obj.modifiers.new("points", "NODES").node_group = gn
    obj.hide_render = True
    return obj


#: The environment map's azimuth against Blender's equirect lookup.
ENV_AZIMUTH_OFFSET_DEG = 90.0
_WALL_OUTWARD = {"+X": (1.0, 0.0, 0.0), "-X": (-1.0, 0.0, 0.0), "+Y": (0.0, 1.0, 0.0),
                 "-Y": (0.0, -1.0, 0.0), "floor": (0.0, 0.0, -1.0), "ceiling": (0.0, 0.0, 1.0)}


# ── meshes with UVs ───────────────────────────────────────────────────────────────────────────

def read_glb(path):
    """(V, F, UV) of every triangle primitive in a GLB, node transforms applied, UV in Blender's
    convention (v up)."""
    b = open(path, "rb").read()
    jlen = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + jlen])
    o = 20 + jlen
    buf = b[o + 8:o + 8 + struct.unpack("<I", b[o:o + 4])[0]]
    comp = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt, n, count = np.dtype(comp[a["componentType"]]), width[a["type"]], a["count"]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or dt.itemsize * n
        if stride == dt.itemsize * n:
            return np.frombuffer(buf, dt, count * n, start).reshape(count, n).copy()
        return np.stack([np.frombuffer(buf, dt, n, start + k * stride) for k in range(count)])

    def local(node):
        if "matrix" in node:
            return np.asarray(node["matrix"], float).reshape(4, 4).T
        M = np.eye(4)
        if "scale" in node:
            M = np.diag([*node["scale"], 1.0]) @ M
        if "rotation" in node:
            x, y, z, w = node["rotation"]
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            Rm = np.eye(4)
            Rm[:3, :3] = R
            M = Rm @ M
        if "translation" in node:
            Tm = np.eye(4)
            Tm[:3, 3] = node["translation"]
            M = Tm @ M
        return M

    Vs, Fs, UVs, base = [], [], [], 0

    def walk(i, parent):
        nonlocal base
        node = j["nodes"][i]
        M = parent @ local(node)
        for prim in (j["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []):
            if prim.get("mode", 4) != 4:
                continue
            V = acc(prim["attributes"]["POSITION"]).astype(np.float64)
            V = V @ M[:3, :3].T + M[:3, 3]
            UV = acc(prim["attributes"]["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in prim["attributes"] \
                else np.zeros((len(V), 2))
            F = acc(prim["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in prim \
                else np.arange(len(V)).reshape(-1, 3)
            Vs.append(V)
            UVs.append(np.stack([UV[:, 0], 1.0 - UV[:, 1]], 1))
            Fs.append(F + base)
            base += len(V)
        for c in node.get("children", []):
            walk(c, M)

    for root in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(root, np.eye(4))
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(UVs)


def set_mesh(obj, V, F, UV, merge_m: float = 0.0):
    """Replace obj's mesh with (V, F) and a per-corner UV map from per-vertex UV; vertices closer
    than merge_m are merged (their corners keep their own UVs)."""
    import bmesh
    me = bpy.data.meshes.new(obj.name)
    me.from_pydata(np.asarray(V, float).tolist(), [], np.asarray(F, int).tolist())
    uv = me.uv_layers.new(name="UVMap")
    corner_v = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get("vertex_index", corner_v)
    uv.data.foreach_set("uv", np.asarray(UV, np.float32)[corner_v].reshape(-1))
    if merge_m > 0:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_m)
        bm.to_mesh(me)
        bm.free()
    me.update()
    old = obj.data
    obj.data = me
    if old.users == 0:
        bpy.data.meshes.remove(old)


# ── materials ─────────────────────────────────────────────────────────────────────────────────

def _image(nt, path, colorspace):
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(path, check_existing=True)
    node.image.colorspace_settings.name = colorspace
    return node


def material(name: str, unit_dir: str, transmission: bool, emit: dict | None = None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    # single-scatter GGX: the microfacet model the run was scored with (Mitsuba's principled)
    bsdf.distribution = "GGX"

    def path(m):
        p = os.path.join(unit_dir, f"{m}.png")
        return p if os.path.exists(p) else ""

    if path("albedo"):
        nt.links.new(_image(nt, path("albedo"), "sRGB").outputs["Color"], bsdf.inputs["Base Color"])
    for m, inp in (("roughness", "Roughness"), ("metallic", "Metallic")):
        if path(m):
            nt.links.new(_image(nt, path(m), "Non-Color").outputs["Color"], bsdf.inputs[inp])
    if path("normal"):
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(_image(nt, path("normal"), "Non-Color").outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if transmission and path("transparency"):
        # transparency is TRANSMISSION, never Alpha (Alpha also scales a surface's emission)
        nt.links.new(_image(nt, path("transparency"), "Non-Color").outputs["Color"],
                     bsdf.inputs["Transmission Weight"])
    scale = float((emit or {}).get("emission_scale") or 0.0)
    if scale > 0:
        # radiance = emission_map (sRGB -> linear) x emission_color x emission_scale, as mitsuba_scene
        bsdf.inputs["Emission Strength"].default_value = scale
        c = [float(x) for x in (emit.get("emission_color") or [1.0, 1.0, 1.0])][:3]
        emap = str(emit.get("emission_map") or "")
        if emap and os.path.exists(emap):
            mul = nt.nodes.new("ShaderNodeMix")
            mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
            mul.inputs[0].default_value = 1.0                     # the factor (float)
            a, b = [i for i in mul.inputs if i.type == "RGBA"]     # Mix has A/B per data type
            nt.links.new(_image(nt, emap, "sRGB").outputs["Color"], a)
            b.default_value = (*c, 1.0)
            nt.links.new(next(o for o in mul.outputs if o.type == "RGBA"), bsdf.inputs["Emission Color"])
        else:
            bsdf.inputs["Emission Color"].default_value = (*c, 1.0)
    return mat


def _unit_of(object_id: str) -> str:
    oid = str(object_id or "")
    if oid.startswith("part:"):
        return oid[len("part:"):]
    if oid.startswith("region:"):
        return oid[len("region:"):].partition("/")[0]
    return oid


def _textured(unit_dir: str) -> bool:
    return os.path.exists(os.path.join(unit_dir, "albedo.png"))


def _use(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def texture_objects(run_dir: str, collection, emit: dict) -> tuple:
    n, notes = 0, []
    for obj in collection.objects:
        iid = obj.get("instance_id", obj.name)
        d = os.path.join(run_dir, "texture", iid)
        glb = os.path.join(d, "textured.glb")
        if not (_textured(d) and os.path.exists(glb)):
            if iid in emit:
                notes.append(f"{iid} is a light source with no texture: it does not glow")
            continue
        V = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        lo, hi = V.min(0), V.max(0)
        extent = float((hi - lo).max())
        Vp, F, UV = read_glb(glb)
        Vc = Vp * (extent / 0.99999) + (lo + hi) / 2.0          # prepared -> canonical
        set_mesh(obj, Vc, F, UV, merge_m=1e-6 * max(extent, 1e-3))
        _use(obj, material(f"{iid}_mat", d, True, emit.get(iid)))
        n += 1
    return n, notes


def texture_room(run_dir: str, collection, emit: dict) -> tuple:
    n, notes = 0, []
    for obj in collection.objects:
        pid = obj.get("part_id", obj.name)
        d = os.path.join(run_dir, "texture", pid)
        npz = os.path.join(d, "prepared.npz")
        if not (_textured(d) and os.path.exists(npz)):
            if pid in emit:
                notes.append(f"{pid} is a light source with no texture: it does not glow")
            continue
        V = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        lo, hi = V.min(0), V.max(0)
        extent = float((hi - lo).max())
        p = np.load(npz)
        W = np.asarray(p["vertices"], float) * (extent / 0.99999) + (lo + hi) / 2.0
        tol = 1e-4 * max(extent, 1.0)
        far = max(_farthest(W, V), _farthest(V, W))
        if far > tol:
            notes.append(f"{pid}: its bake is of another shape ({far:.3f} m off): left grey")
            continue
        set_mesh(obj, W, p["faces"], p["uv"], merge_m=1e-6 * max(extent, 1e-3))   # seams split vertices
        _use(obj, material(f"{pid}_mat", d, False, emit.get(pid)))
        n += 1
    return n, notes


def _farthest(A, B, chunk=4096) -> float:
    """max over A of the distance to the nearest point of B (brute force, chunked)."""
    out = 0.0
    for i in range(0, len(A), chunk):
        d = ((A[i:i + chunk, None, :] - B[None, :, :]) ** 2).sum(-1).min(1)
        out = max(out, float(np.sqrt(d.max())))
    return out


# ── the world: environment, sun, portals ─────────────────────────────────────────────────────

def world(scene, lighting: dict, openings: list, collection) -> list:
    env = lighting.get("env") or {}
    hdri = str(lighting.get("hdri_path") or "")
    w = bpy.data.worlds.new("World")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    for node in list(nt.nodes):
        nt.nodes.remove(node)
    out, bg = nt.nodes.new("ShaderNodeOutputWorld"), nt.nodes.new("ShaderNodeBackground")
    scale = env.get("intensity_scale")
    bg.inputs["Strength"].default_value = 1.0 if scale is None else float(scale)
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    said = []
    if hdri and os.path.exists(hdri):
        tex, mapping, co = (nt.nodes.new(t) for t in ("ShaderNodeTexEnvironment", "ShaderNodeMapping",
                                                      "ShaderNodeTexCoord"))
        tex.image = bpy.data.images.load(hdri, check_existing=True)
        mapping.inputs["Rotation"].default_value = (
            0.0, 0.0, math.radians(ENV_AZIMUTH_OFFSET_DEG + float(env.get("rotation_deg") or 0.0)))
        nt.links.new(co.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        nt.links.new(tex.outputs["Color"], bg.inputs["Color"])
        said.append(f"environment {os.path.basename(hdri)}")
        n_portals = _portals(openings, collection)
        said.append(f"{n_portals} portals")
    else:
        bg.inputs["Color"].default_value = (0.05, 0.05, 0.06, 1.0)
        said.append("no environment map: a dim neutral world")
    sun = env.get("sun")
    if isinstance(sun, dict) and sun.get("direction") is not None and sun.get("irradiance") is not None:
        d = Vector([float(v) for v in sun["direction"]][:3])
        irr = [max(0.0, float(v)) for v in sun["irradiance"]][:3]
        peak = max(irr) if irr else 0.0
        if d.length > 1e-6 and peak > 0:
            light = bpy.data.lights.new("sun", "SUN")
            light.energy = peak
            light.color = tuple(v / peak for v in irr)
            light.angle = math.radians(float(sun.get("angular_diameter_deg") or 0.53))
            obj = bpy.data.objects.new("sun", light)
            obj.rotation_euler = d.normalized().to_track_quat("-Z", "Y").to_euler()
            collection.objects.link(obj)
            said.append(f"sun {peak:.1f} W/m2")
    return said


def _portals(openings: list, collection) -> int:
    """A Cycles light portal over each opening (a sampling hint for the environment, not a light)."""
    n = 0
    for o in openings if isinstance(openings, list) else []:
        try:
            c = np.asarray(o.get("contour_world"), float)
            out = _WALL_OUTWARD.get(str(o.get("wall", "")))
            if c.ndim != 2 or len(c) < 3 or out is None:
                continue
            nrm = np.asarray(out)
            spans = c.max(0) - c.min(0)
            ax = int(np.argmin(spans))
            if ax != int(np.argmax(np.abs(nrm))):
                continue
            ins = [a for a in range(3) if a != ax]
            if min(spans[ins[0]], spans[ins[1]]) < 1e-3:
                continue
            centre = (c.min(0) + c.max(0)) / 2.0
            u = np.zeros(3)
            u[ins[0]] = 1.0
            v = np.cross(nrm, u)
            light = bpy.data.lights.new(f"portal_{o.get('id', n)}", "AREA")
            light.shape, light.size, light.size_y = "RECTANGLE", float(spans[ins[0]]), float(spans[ins[1]])
            light.cycles.is_portal = True
            obj = bpy.data.objects.new(light.name, light)
            obj.matrix_world = Matrix([[u[0], v[0], nrm[0], centre[0]], [u[1], v[1], nrm[1], centre[1]],
                                       [u[2], v[2], nrm[2], centre[2]], [0, 0, 0, 1]])
            collection.objects.link(obj)
            n += 1
        except Exception:  # noqa: BLE001 — one bad opening never costs the scene
            continue
    return n


def _apply_looks(run_dir: str, scene, cols: dict) -> list:
    """Texture the room parts and objects, light the scene. Returns summary lines."""
    lighting = _read_json(os.path.join(run_dir, "lighting", "lighting.json"), {}) or {}
    emit = {_unit_of(r.get("object_id")): r for r in lighting.get("light_sources") or [] if isinstance(r, dict)}
    n_room, notes_r = texture_room(run_dir, cols["room"], emit)
    n_obj, notes_o = texture_objects(run_dir, cols["objects"], emit)
    lit = [u for u in emit if float(emit[u].get("emission_scale") or 0) > 0]
    said = world(scene, lighting, _read_json(os.path.join(run_dir, "background", "openings.json"), []),
                 cols["lights"])
    return ([f"textured: {n_room} of {len(cols['room'].objects)} room parts, "
             f"{n_obj} of {len(cols['objects'].objects)} objects",
             f"lighting: {', '.join(said)}; {len(lit)} light sources"]
            + [f"note: {x}" for x in notes_r + notes_o])


def load(run_dir: str = "", point_stride: int = 8) -> str:
    run_dir = os.path.abspath(run_dir or os.environ.get("OUTPUT_DIR", ""))
    if not os.path.isdir(run_dir):
        return f"no run at {run_dir!r} (pass run_dir, or set OUTPUT_DIR)"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    cols = {}
    for name in COLLECTIONS:
        cols[name] = bpy.data.collections.new(name)
        scene.collection.children.link(cols[name])
    notes = []

    inp = _read_json(os.path.join(run_dir, "input.json"), {}) or {}
    views, frames = inp.get("camera_poses") or [], inp.get("frames") or []
    cams = [_camera(i, p, frames[i] if i < len(frames) else "", cols["cameras"])
            for i, p in enumerate(views)]
    if cams:
        scene.camera = cams[0]
        scene.render.resolution_x, scene.render.resolution_y = cams[0]["width"], cams[0]["height"]
    pos, col = _points(views, frames, max(1, int(point_stride)))
    if pos is not None:
        _point_object(pos, col, cols["input_points"])

    room_parts = 0
    room = os.path.join(run_dir, "background", "room.obj")
    if os.path.exists(room):
        V, F = read_obj(room)
        parts = (_read_json(os.path.join(run_dir, "background", "parts.json"), {}) or {}).get("parts") or []
        used = np.zeros(len(F), bool)
        groups = []
        for p in parts:
            idx = np.asarray([i for i in p.get("faces") or [] if 0 <= i < len(F)], np.int64)
            if len(idx):
                used[idx] = True
                groups.append((p["part_id"], idx))
        if (~used).any():
            groups.append(("room_rest" if groups else "room", np.nonzero(~used)[0]))
        kinds = {p["part_id"]: p.get("kind", "") for p in parts}
        for name, idx in groups:
            vid, inv = np.unique(F[idx].reshape(-1), return_inverse=True)
            obj = _mesh_object(name, V[vid], inv.reshape(-1, 3), cols["room"])
            obj["part_id"], obj["kind"] = name, kinds.get(name, "other")
            obj.data.materials.append(_grey("room_grey"))
            room_parts += 1
    else:
        notes.append("no room yet")
    n_open = 0
    for o in _read_json(os.path.join(run_dir, "background", "openings.json"), []) or []:
        c = o.get("contour_world") if isinstance(o, dict) else None
        if not c or len(c) < 3:
            continue
        me = bpy.data.meshes.new(str(o.get("id", n_open)))
        me.from_pydata([tuple(map(float, q)) for q in c], [], [list(range(len(c)))])
        ob = bpy.data.objects.new(me.name, me)
        ob["kind"] = str(o.get("kind") or "window")
        ob.hide_render = True
        cols["openings"].objects.link(ob)
        n_open += 1

    n_obj = 0
    rows = _read_json(os.path.join(run_dir, "object_3d", "instances.json"), []) or []
    for r in rows:
        mp = r.get("mesh_path") if isinstance(r, dict) else None
        if not mp or r.get("deleted") or not os.path.exists(mp):
            continue
        V, F = read_obj(mp)
        obj = _mesh_object(r["instance_id"], V, F, cols["objects"])
        T = np.asarray(r.get("transform") if r.get("transform") is not None else np.eye(4), float)
        obj.matrix_world = Matrix(T.reshape(4, 4).tolist())
        obj["instance_id"], obj["mesh_path"] = r["instance_id"], mp
        obj["placed"], obj["recessed_in"] = bool(r.get("placed")), bool(r.get("recessed_in"))
        obj.data.materials.append(_grey("object_grey"))
        n_obj += 1
    if not rows:
        notes.append("no objects yet")

    looks = _apply_looks(run_dir, scene, cols)
    return "\n".join([f"loaded {run_dir}",
                      f"cameras: {len(cams)}",
                      f"input points: {0 if pos is None else len(pos)} (hidden from renders)",
                      f"room parts: {room_parts}, openings: {n_open}",
                      f"objects: {n_obj}"] + looks + [f"note: {n}" for n in notes])
