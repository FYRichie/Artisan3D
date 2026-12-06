"""Export one Blender scene as a GLB for the page's 3D viewer, with its lighting baked.

Run with Blender, not with the repo's python:
    blender -b <scene.blend> --python website/export_scene.py -- <out.glb> [--check] [--albedo N] [--light N] [--source N]

A browser cannot path-trace the room, so the scene's lighting is baked in Cycles. Every surface gets two textures on one
new UV atlas: its albedo and its irradiance (direct + indirect diffuse light, emitters added). The viewer shows their
product, or either one alone. In the GLB, the albedo is the base color texture and the irradiance is the emissive texture.
The roughness is baked too (the G channel of the metallic-roughness texture; B marks metals), for the viewer's floor reflections.
The world is baked onto a sphere named "sky". Glass (transmission or alpha) is left out, and so are the faces that cannot be
seen from inside the room. Specular reflection is baked only on metals, as seen along the surface normal.

Writes <out.glb>, <out.json> (the irradiance scale, the sky scale, the scene's exposure and view transform, the cameras, the
suns) and one <out>_glow<N>.png per atlas that has an emitter (its radiance, for the viewer's path tracer).
With --check, also <out>_check.png: the baked scene rendered from the first camera, to compare with the scene's own render.
"""
import json
import math
import os
import random
import sys
import tempfile

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
OUT = os.path.abspath(argv[0])
CHECK = "--check" in argv


def option(name, default):
    return int(argv[argv.index(name) + 1]) if name in argv else default


# Sizes are small on purpose: the page must load and draw fast. --albedo 4096 --light 2048 is twice as sharp.
ALBEDO_RES, LIGHT_RES = option("--albedo", 2048), option("--light", 1024)
SOURCE_RES = option("--source", 2048)      # the scene's own textures are reduced to this before baking
AREA_PER_ATLAS = 82.0
LIGHT_SAMPLES = option("--samples", 128)
TMP = tempfile.mkdtemp(prefix="export_scene_")

scene, layer = bpy.context.scene, bpy.context.view_layer
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type != "CPU"
scene.cycles.device = "GPU"
scene.cycles.use_denoising = True
scene.render.bake.margin = 8


def select(objs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    layer.objects.active = objs[0]


def pixels(img):
    a = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(img.size[1], img.size[0], 4)[..., :3]


def srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def save_png(name, rgb, folder=TMP):
    """rgb: display-encoded values in [0, 1]. Returns an image datablock backed by a PNG file."""
    h, w = rgb.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.pixels.foreach_set(np.concatenate([rgb, np.ones((h, w, 1), np.float32)], -1).astype(np.float32).ravel())
    img.filepath_raw = os.path.join(folder, name + ".png")
    img.file_format = "PNG"
    img.save()
    return img


def denoise(rgb, tag):
    """OpenImageDenoise through the compositor: Cycles does not denoise a bake, and the grain shows on every wall."""
    h, w = rgb.shape[:2]
    noisy = bpy.data.images.new("__noisy", w, h, alpha=False, float_buffer=True)
    noisy.pixels.foreach_set(np.concatenate([rgb, np.ones((h, w, 1), np.float32)], -1).ravel())
    noisy.filepath_raw = os.path.join(TMP, f"noisy_{tag}.exr")
    noisy.file_format = "OPEN_EXR"
    noisy.save()
    comp = bpy.data.scenes.new("__denoise")
    comp.use_nodes = True
    nt = comp.node_tree
    nt.nodes.clear()
    src, dn, out = (nt.nodes.new(k) for k in ("CompositorNodeImage", "CompositorNodeDenoise", "CompositorNodeComposite"))
    src.image = noisy
    dn.use_hdr = True
    nt.links.new(src.outputs["Image"], dn.inputs["Image"])
    nt.links.new(dn.outputs["Image"], out.inputs["Image"])
    comp.render.resolution_x, comp.render.resolution_y, comp.render.resolution_percentage = w, h, 100
    comp.render.image_settings.file_format = "OPEN_EXR"
    comp.render.image_settings.color_depth = "32"
    comp.render.filepath = os.path.join(TMP, f"clean_{tag}.exr")
    bpy.ops.render.render(scene=comp.name, write_still=True)
    clean = bpy.data.images.load(comp.render.filepath)
    result = pixels(clean).copy()
    assert result.shape == rgb.shape and np.isfinite(result).all() and result.max() > 0, "the denoised bake is empty"
    for block, store in ((clean, bpy.data.images), (noisy, bpy.data.images), (comp, bpy.data.scenes)):
        store.remove(block)
    return np.maximum(result, 0.0)


def is_glass(mat):
    if not (mat and mat.node_tree):
        return False
    for n in mat.node_tree.nodes:
        if n.bl_idname == "ShaderNodeBsdfPrincipled":
            for key, clear in (("Transmission Weight", lambda v: v > 0.5), ("Alpha", lambda v: v < 0.5)):
                s = n.inputs.get(key)
                if s is not None and not s.is_linked and clear(s.default_value):
                    return True
    return False


def bake_node(mat):
    nodes = mat.node_tree.nodes
    node = nodes.get("__bake") or nodes.new("ShaderNodeTexImage")
    node.name = "__bake"
    for n in nodes:
        n.select = False
    node.select = True
    nodes.active = node
    return node


def bake(objs, mats, img, kind, passes, samples):
    for m in mats:
        bake_node(m).image = img
    scene.cycles.samples = samples
    select(objs)
    bpy.ops.object.bake(type=kind, pass_filter=passes, use_clear=True)
    return pixels(img)


# ---------- the meshes, as plain world-space meshes ----------
for o in layer.objects:
    o.hide_set(False)
    o.hide_viewport = False
    o.hide_select = False
meshes = [o for o in layer.objects if o.type == "MESH" and not o.hide_render and len(o.data.polygons)]
select(meshes)
bpy.ops.object.make_single_user(object=True, obdata=True)
bpy.ops.object.convert(target="MESH")
bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

fallback = bpy.data.materials.new("__plain")
fallback.use_nodes = True
kept = []
for o in meshes:
    me = o.data
    if not me.materials:
        me.materials.append(fallback)
    for i, m in enumerate(me.materials):
        if m is None:
            me.materials[i] = fallback
        elif not m.use_nodes:
            m.use_nodes = True
    glass = {i for i, m in enumerate(me.materials) if is_glass(m)}
    if glass:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index in glass], context="FACES")
        bm.to_mesh(me)
        bm.free()
    if len(me.polygons):
        kept.append(o)
    else:
        bpy.data.objects.remove(o)
meshes = kept

# ---------- leave out the surfaces nobody inside the room can see ----------
# The outer faces of the walls are most of the area and would take most of every atlas. A face larger than MIN_CULL m^2 is
# dropped when no sample on it has a free line to any viewpoint. The viewpoints are the cameras and points in the free
# space they see.
MIN_CULL, SPACING = 0.02, 0.35
random.seed(0)
verts, polys = [], []
for o in meshes:
    base = len(verts)
    verts.extend(v.co.copy() for v in o.data.vertices)
    polys.extend(tuple(base + i for i in p.vertices) for p in o.data.polygons)
tree = BVHTree.FromPolygons(verts, polys)
views = []
for c in (o for o in layer.objects if o.type == "CAMERA"):
    origin, rot = c.matrix_world.translation.copy(), c.matrix_world.to_3x3()
    views.append(origin)
    for _ in range(14):
        d = (rot @ Vector((random.uniform(-0.7, 0.7), random.uniform(-0.5, 0.5), -1.0))).normalized()
        hit = tree.ray_cast(origin, d)
        views.append(origin + d * (hit[3] if hit[0] is not None else 4.0) * random.uniform(0.1, 0.85))


def seen(p):
    for i, v in enumerate(views):
        d = v - p
        dist = d.length
        if dist < 1e-3:
            return True
        d /= dist
        if tree.ray_cast(p + d * 2e-3, d, dist - 4e-3)[0] is None:
            views.insert(0, views.pop(i))          # the next sample is most likely seen from the same place
            return True
    return False


dropped = 0.0
for o in meshes if views else []:
    me = o.data
    me.calc_loop_triangles()
    big = {p.index for p in me.polygons if p.area > MIN_CULL}
    visible = set()
    for t in me.loop_triangles:
        if t.polygon_index not in big or t.polygon_index in visible:
            continue
        a, b, c = (me.vertices[i].co for i in t.vertices)
        n = max(1, math.ceil(max((b - a).length, (c - a).length, (c - b).length) / SPACING))
        if any(seen(a + (b - a) * ((i + 0.33) / n) + (c - a) * ((j + 0.33) / n)) for i in range(n) for j in range(n - i)):
            visible.add(t.polygon_index)
    hidden = big - visible
    if hidden:
        dropped += sum(me.polygons[i].area for i in hidden)
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in hidden], context="FACES")
        bm.to_mesh(me)
        bm.free()
kept = [o for o in meshes if len(o.data.polygons)]
for o in set(meshes) - set(kept):
    bpy.data.objects.remove(o)
meshes = kept
print(f"EXPORT left out {dropped:.1f} m^2 that no viewpoint sees", flush=True)

area = {o: sum(p.area for p in o.data.polygons) for o in meshes}
count = int(min(6, max(1, math.ceil(sum(area.values()) / AREA_PER_ATLAS))))
groups = [[] for _ in range(count)]
filled = [0.0] * count
for o in sorted(meshes, key=area.get, reverse=True):
    g = filled.index(min(filled))
    groups[g].append(o)
    filled[g] += area[o]
print(f"EXPORT {len(meshes)} meshes, {sum(area.values()):.1f} m^2, {count} atlases", flush=True)

# ---------- the sky: the world, baked onto a sphere ----------
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0, location=(0, 0, 0))
sky = bpy.context.active_object
sky.name = "sky"
sky_mat = bpy.data.materials.new("__sky")
sky_mat.use_nodes = True
sky.data.materials.append(sky_mat)
env = bake([sky], [sky_mat], bpy.data.images.new("env", 2048, 1024, alpha=False, float_buffer=True), "ENVIRONMENT", set(), 16)
sky_scale = float(max(1.0, np.percentile(env, 99.5)))
sky_img = save_png("sky", srgb(env / sky_scale))
sky.hide_render = True          # the sphere must not shadow the room while the room is baked

# ---------- per atlas: unwrap, bake albedo and irradiance ----------
# Blender loads the whole scene again for every object it bakes, so each atlas is joined into one mesh first (UV layers
# merge by name, and a scene names its render layer the same on every mesh). Large source textures only slow that load.
for img in bpy.data.images:
    if img.source == "FILE" and max(img.size) > SOURCE_RES:
        k = SOURCE_RES / max(img.size)
        img.scale(max(1, round(img.size[0] * k)), max(1, round(img.size[1] * k)))
baked, glows = [], []
for g, objs in enumerate(groups):
    render_uv = {l.name for o in objs for l in o.data.uv_layers if l.active_render}
    assert len(render_uv) <= 1, f"meshes name their render UV layer differently: {render_uv}"
    select(objs)
    if len(objs) > 1:
        bpy.ops.object.join()
    objs = [layer.objects.active]
    me = objs[0].data
    me.uv_layers.active = me.uv_layers.new(name="bake", do_init=False)     # the bake target
    for l in me.uv_layers:                                                # the materials keep reading the render layer
        l.active_render = l.name in render_uv if render_uv else l.name == "bake"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.003, area_weight=0.0, correct_aspect=True,
                             scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    mats = list({m for o in objs for m in o.data.materials})

    big = bpy.data.images.new(f"big{g}", ALBEDO_RES, ALBEDO_RES, alpha=False, float_buffer=True)
    small = bpy.data.images.new(f"small{g}", LIGHT_RES, LIGHT_RES, alpha=False, float_buffer=True)
    # many samples per texel: a pattern finer than the atlas must average out, not turn into speckle
    albedo = bake(objs, mats, big, "DIFFUSE", {"COLOR"}, 48).copy()
    gloss = bake(objs, mats, big, "GLOSSY", {"COLOR"}, 8).copy()
    light = denoise(bake(objs, mats, small, "DIFFUSE", {"DIRECT", "INDIRECT"}, LIGHT_SAMPLES), f"light{g}")
    shine = denoise(bake(objs, mats, small, "GLOSSY", {"DIRECT", "INDIRECT"}, LIGHT_SAMPLES // 2), f"shine{g}")
    emit = bake(objs, mats, small, "EMIT", set(), 4).copy()
    rough = bake(objs, mats, small, "ROUGHNESS", set(), 4).copy()
    bpy.data.images.remove(big)
    bpy.data.images.remove(small)

    # a metal has no diffuse color and no diffuse light: show its specular color under the light it reflects
    k = ALBEDO_RES // LIGHT_RES
    metal = (albedo.max(-1) < 0.02) & (gloss.max(-1) > 0.1)
    albedo[metal] = gloss[metal]
    metal_small = metal.reshape(LIGHT_RES, k, LIGHT_RES, k).mean((1, 3)) > 0.5
    light[metal_small] = shine[metal_small]
    # an emitter: its color is the albedo, its strength is the light
    strength = emit.max(-1)
    glow = strength > 0.01
    hue = emit / np.maximum(strength, 1e-6)[..., None]
    glows.append(np.where(glow[..., None], emit, 0.0) if glow.any() else None)
    light[glow] = strength[glow][:, None]
    glow_big = np.repeat(np.repeat(glow, k, 0), k, 1)
    albedo[glow_big] = np.repeat(np.repeat(hue, k, 0), k, 1)[glow_big]
    surface = np.stack([np.zeros_like(rough[..., 0]), rough[..., 0], metal_small.astype(np.float32)], -1)
    baked.append((objs, albedo, light, surface))
    print(f"EXPORT atlas {g}: {filled[g]:.1f} m^2", flush=True)

lit = np.concatenate([l[l.max(-1) > 0].ravel() for _, _, l, _ in baked])
light_scale = float(min(32.0, max(1.0, np.percentile(lit, 99.9) * 1.1)))

# ---------- the exported scene: one mesh and one material per atlas ----------
def export_material(name, albedo_img, light_img, surface_img):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 1.0
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = albedo_img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if light_img is not None:
        lt = nt.nodes.new("ShaderNodeTexImage")
        lt.image = light_img
        nt.links.new(lt.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 1.0
    if surface_img is not None:
        surface_img.colorspace_settings.name = "Non-Color"
        st = nt.nodes.new("ShaderNodeTexImage")
        st.image = surface_img
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(st.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    return mat


parts = []
for g, (objs, albedo, light, surface) in enumerate(baked):
    mat = export_material(f"part{g}", save_png(f"albedo{g}", srgb(albedo)), save_png(f"light{g}", srgb(light / light_scale)),
                          save_png(f"surface{g}", surface))
    for o in objs:
        me = o.data
        for layer_ in [l for l in me.uv_layers if l.name != "bake"]:
            me.uv_layers.remove(me.uv_layers[layer_.name])
        for attr in list(me.color_attributes):
            me.color_attributes.remove(attr)
        me.materials.clear()
        me.materials.append(mat)
        me.polygons.foreach_set("material_index", np.zeros(len(me.polygons), np.int32))
    part = objs[0]
    part.name = f"part{g}"
    parts.append(part)

lo = np.min([np.min([part.matrix_world @ v.co for v in part.data.vertices], 0) for part in parts], 0)
hi = np.max([np.max([part.matrix_world @ v.co for v in part.data.vertices], 0) for part in parts], 0)
sky.data.materials.clear()
sky.data.materials.append(export_material("sky", sky_img, None, None))
sky.location = (lo + hi) / 2
sky.scale = (150.0,) * 3
sky.hide_render = False

cameras = sorted((o for o in layer.objects if o.type == "CAMERA"), key=lambda o: o.name)
select(parts + [sky] + cameras)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_cameras=True, export_lights=False,
                          export_apply=True, export_yup=True, export_image_format="WEBP", export_image_quality=88,
                          export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=6)

# for the viewer's path tracer: the suns (directions in the GLB's Y-up frame) and the emitters' radiance, per atlas
suns = []
for o in layer.objects:
    if o.type == "LIGHT" and o.data.type == "SUN" and not o.hide_render:
        d = (o.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        suns.append({"direction": [d.x, d.z, -d.y], "color": list(o.data.color), "strength": o.data.energy, "angle": o.data.angle})
stem = os.path.splitext(OUT)[0]
glow_scale = float(max([1.0] + [e.max() for e in glows if e is not None]))
glow_files = []
for g, e in enumerate(glows):
    if e is not None:
        save_png(f"{os.path.basename(stem)}_glow{g}", srgb(e / glow_scale), os.path.dirname(OUT))
        glow_files.append({"part": f"part{g}", "file": f"{os.path.basename(stem)}_glow{g}.png"})

view = scene.view_settings
with open(stem + ".json", "w") as f:
    json.dump({"light_scale": light_scale, "sky_scale": sky_scale, "exposure": view.exposure,
               "view_transform": view.view_transform, "cameras": [c.name for c in cameras],
               "bounds": [lo.tolist(), hi.tolist()], "suns": suns, "glow_scale": glow_scale, "glow": glow_files}, f, indent=1)
print(f"EXPORT wrote {OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB, light scale {light_scale:.2f}, sky scale {sky_scale:.2f}")

# ---------- check: what the viewer shows, rendered from the first camera ----------
if CHECK and cameras:
    for obj, scale in [(p, light_scale) for p in parts] + [(sky, sky_scale)]:
        nt = obj.data.materials[0].node_tree
        bsdf = nt.nodes["Principled BSDF"]
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = scale
        color = bsdf.inputs["Base Color"].links[0].from_socket
        if bsdf.inputs["Emission Color"].is_linked:
            mul = nt.nodes.new("ShaderNodeMix")
            mul.data_type, mul.blend_type = "RGBA", "MULTIPLY"
            mul.inputs["Factor"].default_value = 1.0
            nt.links.new(color, mul.inputs["A"])
            nt.links.new(bsdf.inputs["Emission Color"].links[0].from_socket, mul.inputs["B"])
            color = mul.outputs["Result"]
        nt.links.new(color, em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], nt.nodes["Material Output"].inputs["Surface"])
    for o in layer.objects:
        if o.type == "LIGHT":
            o.hide_render = True
    scene.world = None
    scene.camera = cameras[0]
    scene.cycles.samples = 8
    scene.render.resolution_percentage = 100
    scene.render.filepath = os.path.splitext(OUT)[0] + "_check.png"
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
