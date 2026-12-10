"""Bake one texture unit's Blender material to the unit's maps, on its own UVs. Runs INSIDE Blender,
through `execute_blender_code`:

    from artisan3d.tools.texture import export_material
    print(export_material.export("wooden_chair"))

export(unit, res=1024, out_dir="") -> {unit, kind, object, maps {name: path}, mesh_path, frame, uv,
                                      n_faces, notes, seconds}

out_dir: write the maps there ONLY, baked on the object's current UVs (a textured unit wears its own
after load_run), leaving the unit's maps, UV mesh and built_on.json untouched — a material for one
region: `fill_region --source maps --params '{"dir": <out_dir>}'`. When the material emits, out_dir
also gets emission.png: the emitted radiance (Emission Color x Emission Strength of a Principled
BSDF, Color x Strength of an Emission shader), divided by its brightest texel, sRGB — a glow pattern
for `fill_region --channel glow --source maps` (the level is the intensity solve's).

  the unit    an object: the object in collection `objects` whose `instance_id` (else name) is the
              id; a room part: the object in collection `room` whose `part_id` (else name) is it.
  the maps    baked with Cycles at res x res on the object's active UV map (a Smart UV Project
              first when the mesh has none — that adds UVs, it never moves a vertex):
                albedo        the surface's Base Color (DIFFUSE colour would be dark wherever the
                              surface is metallic or transmissive)
                metallic      Metallic
                transparency  Transmission Weight (objects only; never Alpha)
                roughness     Cycles' Roughness pass
                normal        Cycles' Normal pass, tangent space
              albedo, metallic and transparency are each routed to an Emission shader for the bake
              and put back after. A constant input bakes a constant map. Surfaces read: Principled
              BSDF, Diffuse BSDF, Mix and Add Shader; another surface node bakes the defaults
              (albedo 0.8 grey, metallic 0, transparency 0) and is named in `notes`.
  the mesh    the evaluated mesh (modifiers applied), in the unit's PREPARED coordinates
              (`lib/texture.py`), on the box of the mesh the unit is made on, with built_on.json.
              An object's Blender mesh is matched to its recorded canonical mesh: `frame` says how
              ("pose": transform^-1 x matrix_world, "local_to_canonical": as exported by
              export_object, "canonical": as loaded by load_run); a mesh that matches none of them
              is refused (record it again first). A room part is matched in world coordinates.

`load_run` loads what this writes. Blender's own Python runs this: bpy and numpy only.
"""
import contextlib
import json
import os
import struct
import time
import zlib

import numpy as np

import bpy

from artisan3d.lib import run, texture

#: The Principled BSDF input each emission-routed map reads, and its value with no shader to read.
INPUT = {"albedo": "Base Color", "metallic": "Metallic", "transparency": "Transmission Weight"}
DEFAULT = {"albedo": (0.8, 0.8, 0.8), "metallic": 0.0, "transparency": 0.0, "emission": (0.0, 0.0, 0.0)}
#: (colour, strength) inputs of the surfaces that emit; the `emission` bake is their product.
EMITS = {"ShaderNodeBsdfPrincipled": ("Emission Color", "Emission Strength"),
         "ShaderNodeEmission": ("Color", "Strength")}
SAMPLES = 4
MARGIN_PX = 16


# ── the unit's object and the mesh it is made on ─────────────────────────────────────────────────

def _find(unit: str, kind: str):
    name, key = ("objects", "instance_id") if kind == "object" else ("room", "part_id")
    col = bpy.data.collections.get(name)
    for ob in (col.all_objects if col else []):
        if ob.type == "MESH" and str(ob.get(key) or ob.name) == unit:
            return ob
    return None


def _source(unit: str, kind: str) -> np.ndarray:
    """The vertices of the mesh the unit is made on: an object's canonical mesh, a part's faces of
    room.obj (world)."""
    from artisan3d.tools.shared.load_run import read_obj
    V, F = read_obj(texture.source_path(unit))
    if kind == "object":
        return V
    p = next(p for p in run.parts() if p.get("part_id") == unit)
    idx = np.asarray([i for i in p.get("faces") or [] if 0 <= i < len(F)], np.int64)
    return V[np.unique(F[idx])]


def _matches(W: np.ndarray, S: np.ndarray, n: int = 256) -> bool:
    """W lies on S: the same box, and a sample of W's vertices each on a vertex of S."""
    tol = 1e-3 * max(float((S.max(0) - S.min(0)).max()), 1e-6)
    if np.abs(W.min(0) - S.min(0)).max() > tol or np.abs(W.max(0) - S.max(0)).max() > tol:
        return False
    A = W[np.linspace(0, len(W) - 1, min(n, len(W))).astype(int)]
    for i in range(0, len(A), 16):
        d = ((A[i:i + 16, None, :] - S[None, :, :]) ** 2).sum(-1).min(1)
        if np.sqrt(d.max()) > tol:
            return False
    return True


def _frame(ob, V: np.ndarray, unit: str, kind: str, S: np.ndarray):
    """(name, 4x4 local -> the unit's own frame) under which the mesh lies on the source, or None."""
    M = np.asarray(ob.matrix_world, float)
    cands = [("world", M)]
    if kind == "object":
        row = next(r for r in run.instances() if r.get("instance_id") == unit)
        cands = [("canonical", np.eye(4))]
        if row.get("local_to_canonical") is not None:
            cands.insert(0, ("local_to_canonical", np.asarray(row["local_to_canonical"], float)))
        if row.get("transform") is not None:
            cands.insert(0, ("pose", np.linalg.inv(np.asarray(row["transform"], float).reshape(4, 4)) @ M))
    for name, L in cands:
        if _matches(V @ L[:3, :3].T + L[:3, 3], S):
            return name, L
    return None


def _mesh(ob):
    """(V local, F (n, 3), per-corner UV (n, 3, 2)) of the evaluated mesh, by loop triangle."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        V = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", V)
        F = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", F)
        L = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("loops", L)
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uv)
    finally:
        ev.to_mesh_clear()
    return V.reshape(-1, 3), F.reshape(-1, 3), uv.reshape(-1, 2)[L].reshape(-1, 3, 2)


def _split(V, F, UVc):
    """Per-corner UVs -> per-vertex UVs: a vertex on a seam becomes one vertex per UV it has."""
    key = np.concatenate([F.reshape(-1, 1).astype(np.float64), UVc.reshape(-1, 2).astype(np.float64)], 1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    return V[uniq[:, 0].astype(np.int64)], inv.reshape(-1, 3).astype(np.int64), uniq[:, 1:]


@contextlib.contextmanager
def _only_selected(ob):
    """`ob` the one selected and active object while the operators run; the selection put back."""
    vl = bpy.context.view_layer
    active, selected = vl.objects.active, [o for o in vl.objects if o.select_get()]
    for o in selected:
        o.select_set(False)
    ob.select_set(True)
    vl.objects.active = ob
    try:
        yield
    finally:
        ob.select_set(False)
        for o in selected:
            o.select_set(True)
        vl.objects.active = active


def _unwrap(ob) -> None:
    with _only_selected(ob):
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(island_margin=0.003)
        bpy.ops.object.mode_set(mode="OBJECT")


# ── the bake ─────────────────────────────────────────────────────────────────────────────────────

def _const(nt, value, made):
    n = nt.nodes.new("ShaderNodeRGB")
    made.append(n)
    v = [float(x) for x in value][:3] if hasattr(value, "__len__") else [float(value)] * 3
    n.outputs[0].default_value = (*v, 1.0)
    return n.outputs[0]


def _input(nt, sock, made):
    return sock.links[0].from_socket if sock.is_linked else _const(nt, sock.default_value, made)


def _channel(nt, node, name, made, notes):
    """A socket that carries map `name` of the surface `node` outputs (temporary nodes in `made`)."""
    while node is not None and node.bl_idname == "NodeReroute":
        node = node.inputs[0].links[0].from_node if node.inputs[0].is_linked else None
    t = node.bl_idname if node is not None else ""
    if name == "emission" and t in EMITS:
        mul = nt.nodes.new("ShaderNodeMix")
        made.append(mul)
        mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
        mul.inputs[0].default_value = 1.0
        ins = [s for s in mul.inputs if s.type == "RGBA"]
        for sock, i in zip((node.inputs[EMITS[t][0]], node.inputs[EMITS[t][1]]), ins):
            nt.links.new(_input(nt, sock, made), i)
        return next(o for o in mul.outputs if o.type == "RGBA")
    if t == "ShaderNodeBsdfPrincipled":
        return _input(nt, node.inputs[INPUT[name]], made)
    if t == "ShaderNodeBsdfDiffuse" and name == "albedo":
        return _input(nt, node.inputs["Color"], made)
    if t in ("ShaderNodeMixShader", "ShaderNodeAddShader"):
        a, b = (_channel(nt, s.links[0].from_node if s.is_linked else None, name, made, notes)
                for s in node.inputs if s.type == "SHADER")
        mix = nt.nodes.new("ShaderNodeMix")
        made.append(mix)
        mix.data_type, mix.blend_type = "RGBA", ("MIX" if t == "ShaderNodeMixShader" else "ADD")
        if t == "ShaderNodeMixShader" and node.inputs[0].is_linked:
            nt.links.new(node.inputs[0].links[0].from_socket, mix.inputs[0])
        else:
            mix.inputs[0].default_value = node.inputs[0].default_value if t == "ShaderNodeMixShader" else 1.0
        ins = [s for s in mix.inputs if s.type == "RGBA"]
        nt.links.new(a, ins[0])
        nt.links.new(b, ins[1])
        return next(o for o in mix.outputs if o.type == "RGBA")
    if t and t != "ShaderNodeBsdfDiffuse" and name != "emission":
        notes.add(f"{t} read as the default {name}")
    return _const(nt, DEFAULT[name], made)


def _bake(ob, mats, img, kind_pass, name=None, notes=None) -> np.ndarray:
    """One Cycles bake into `img`; for an emission-routed map (`name`), each material's surface is
    replaced by an Emission of that channel for the bake and put back. -> (H, W, 4), row 0 = v 1."""
    routed = []
    try:
        if name:
            for m in mats:
                nt = m.node_tree
                out = nt.get_output_node("CYCLES")
                made = []
                if out is None:
                    out = nt.nodes.new("ShaderNodeOutputMaterial")
                    made.append(out)
                surf = out.inputs["Surface"]
                was = surf.links[0].from_socket if surf.is_linked else None
                src = _channel(nt, was.node if was else None, name, made, notes)
                em = nt.nodes.new("ShaderNodeEmission")
                made.append(em)
                em.inputs["Strength"].default_value = 1.0
                nt.links.new(src, em.inputs["Color"])
                nt.links.new(em.outputs[0], surf)
                routed.append((nt, out, was, made))
        with _only_selected(ob):
            if kind_pass == "NORMAL":
                bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", margin=MARGIN_PX,
                                    margin_type="EXTEND")
            else:
                bpy.ops.object.bake(type=kind_pass, margin=MARGIN_PX, margin_type="EXTEND")
    finally:
        for nt, out, was, made in routed:
            for n in made:
                if n is not out:
                    nt.nodes.remove(n)
            if was is not None:
                nt.links.new(was, out.inputs["Surface"])
            if out in made:
                nt.nodes.remove(out)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(h, w, 4)[::-1]


def _srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


# ── the files (the formats lib/texture.py writes; Blender's Python has no PIL or trimesh) ────────

def _png(path: str, a: np.ndarray) -> None:
    """8-bit PNG: L for (H, W), RGB for (H, W, 3)."""
    a = np.ascontiguousarray(np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8) if a.dtype != np.uint8 else a)
    H, W = a.shape[:2]
    raw = np.concatenate([np.zeros((H, 1), np.uint8), a.reshape(H, -1)], 1).tobytes()

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", W, H, 8, 0 if a.ndim == 2 else 2, 0, 0, 0)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6))
                + chunk(b"IEND", b""))
    os.replace(tmp, path)


def _glb(path: str, V, F, UV) -> None:
    """One triangle primitive: POSITION, TEXCOORD_0 (glTF's v points down: stored as 1 - v), indices,
    and a plain material."""
    pos = np.ascontiguousarray(V, "<f4")
    uv = np.ascontiguousarray(np.stack([UV[:, 0], 1.0 - UV[:, 1]], 1), "<f4")
    idx = np.ascontiguousarray(F, "<u4").reshape(-1)
    blobs, views, off = [pos.tobytes(), uv.tobytes(), idx.tobytes()], [], 0
    for b, target in zip(blobs[:3], (34962, 34962, 34963)):
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b), "target": target})
        off += len(b)
    j = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "mode": 4,
                                     "material": 0}]}],
         "materials": [{"pbrMetallicRoughness": {}}],     # trimesh reads TEXCOORD_0 only under a material
         "buffers": [{"byteLength": off}], "bufferViews": views,
         "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
                        "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
                       {"bufferView": 1, "componentType": 5126, "count": len(uv), "type": "VEC2"},
                       {"bufferView": 2, "componentType": 5125, "count": len(idx), "type": "SCALAR"}]}
    js = json.dumps(j).encode()
    js += b" " * (-len(js) % 4)
    bin_ = b"".join(blobs)
    bin_ += b"\0" * (-len(bin_) % 4)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(bin_))
                + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(bin_), 0x004E4942) + bin_)
    os.replace(tmp, path)


# ── export ───────────────────────────────────────────────────────────────────────────────────────

def export(unit: str, res: int = 1024, out_dir: str = "") -> dict:
    t0 = time.time()
    try:
        kind = texture.kind(unit)
    except KeyError as e:
        return {"error": str(e)}
    ob = _find(unit, kind)
    if ob is None:
        return {"error": f"no mesh object for {unit!r} in collection "
                         f"{'objects' if kind == 'object' else 'room'} (by {'instance_id' if kind == 'object' else 'part_id'} or name)"}
    uv_made = not ob.data.uv_layers
    if uv_made and out_dir:
        return {"error": f"{ob.name} has no UV map, so maps baked into {out_dir!r} would lie on no atlas "
                         f"of {unit}: load_run gives a textured unit its UVs; export without out_dir first"}
    if uv_made:
        _unwrap(ob)
    V, F, UVc = _mesh(ob)
    S = _source(unit, kind)
    fr = _frame(ob, V, unit, kind, S)
    if fr is None:
        return {"error": f"{ob.name}'s mesh does not lie on the mesh {unit} is recorded with "
                         f"({os.path.basename(texture.source_path(unit))}): record it again first, "
                         "then export its material"}
    _, centre, extent = texture.prepare(S)
    Vs, Fs, UV = _split(V @ fr[1][:3, :3].T + fr[1][:3, 3], F, UVc)
    Vp = (Vs - centre) * (texture.SCALE / max(extent, 1e-12))

    sc = bpy.context.scene
    saved = {"engine": sc.render.engine, "device": sc.cycles.device, "samples": sc.cycles.samples,
             "hide_render": ob.hide_render, "hide_viewport": ob.hide_viewport}
    img = bpy.data.images.new(f"_bake_{unit}", res, res, alpha=False, float_buffer=True)
    img.colorspace_settings.is_data = True
    temp_mat = None
    if not any(s.material for s in ob.material_slots):
        temp_mat = bpy.data.materials.new(f"_bake_default_{unit}")
        ob.data.materials.append(temp_mat)
    empty = [i for i, s in enumerate(ob.material_slots) if s.material is None]
    for i in empty:
        ob.material_slots[i].material = temp_mat or next(s.material for s in ob.material_slots if s.material)
    mats = list(dict.fromkeys(s.material for s in ob.material_slots))
    targets, notes, out = [], set(), {}
    try:
        sc.render.engine, sc.cycles.device, sc.cycles.samples = "CYCLES", "GPU", SAMPLES
        ob.hide_render = ob.hide_viewport = False
        for m in mats:
            m.use_nodes = True
            n = m.node_tree.nodes.new("ShaderNodeTexImage")
            n.image = img
            targets.append((m.node_tree, n, m.node_tree.nodes.active))
            m.node_tree.nodes.active = n
        out["albedo"] = _srgb(_bake(ob, mats, img, "EMIT", "albedo", notes)[..., :3])
        out["metallic"] = _bake(ob, mats, img, "EMIT", "metallic", notes)[..., 0]
        if "transparency" in texture.MAPS[kind]:
            out["transparency"] = _bake(ob, mats, img, "EMIT", "transparency", notes)[..., 0]
        out["roughness"] = _bake(ob, mats, img, "ROUGHNESS")[..., 0]
        out["normal"] = _bake(ob, mats, img, "NORMAL")[..., :3]
        if out_dir:
            glow = np.maximum(_bake(ob, mats, img, "EMIT", "emission", notes)[..., :3], 0.0)
            peak = float(glow.max())
            if peak > 1e-4:
                out["emission"] = _srgb(glow / peak)
    finally:
        for nt, n, active in targets:
            nt.nodes.remove(n)
            if active is not None:
                nt.nodes.active = active
        for i in empty:
            ob.material_slots[i].material = None
        if temp_mat is not None:
            ob.data.materials.pop(index=len(ob.data.materials) - 1)
            bpy.data.materials.remove(temp_mat)
        bpy.data.images.remove(img)
        sc.render.engine, sc.cycles.device, sc.cycles.samples = saved["engine"], saved["device"], saved["samples"]
        ob.hide_render, ob.hide_viewport = saved["hide_render"], saved["hide_viewport"]

    d = out_dir or texture.unit_dir(unit)
    os.makedirs(d, exist_ok=True)
    maps = {}
    for name, a in out.items():
        maps[name] = os.path.join(d, f"{name}.png")
        _png(maps[name], a)
    if out_dir:     # maps only, on the unit's current UVs: for `fill_region --source maps` on a region
        return {"unit": unit, "kind": kind, "object": ob.name, "maps": maps, "out_dir": d,
                "frame": fr[0], "uv": "kept", "n_faces": int(len(Fs)), "notes": sorted(notes),
                "seconds": round(time.time() - t0, 1)}
    if kind == "object":
        mesh_path = os.path.join(d, texture.GLB)
        _glb(mesh_path, Vp, Fs, UV)
    else:
        mesh_path = os.path.join(d, texture.NPZ)
        np.savez(mesh_path, vertices=Vp, faces=Fs, uv=UV)
    src = texture.source_path(unit)
    run.write_json(os.path.join(d, texture.BUILT_ON), {"mesh_path": os.path.abspath(src),
                                                       "mesh_sig": run.file_sig(src)})
    return {"unit": unit, "kind": kind, "object": ob.name, "maps": maps, "mesh_path": mesh_path,
            "frame": fr[0], "uv": "smart_project" if uv_made else "kept", "n_faces": int(len(Fs)),
            "notes": sorted(notes), "seconds": round(time.time() - t0, 1)}
