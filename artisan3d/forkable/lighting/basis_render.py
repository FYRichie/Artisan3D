"""The basis renders of `solve_program.py`: one LINEAR image per light column per view, each column
alone at unit strength and everything else dark. Runs in a Blender of its own (not the agent's MCP
one), started by the program:

    blender -b --factory-startup --python basis_render.py -- <spec.json>

spec.json: {run_dir, out_dir, views: [int], scale, samples, denoise: bool,
            columns: [{id, dir (optional folder name), kind: "emit", units: {unit: emission_map}}
                      | {id, kind: "env"}
                      | {id, kind: "sun", direction: [x, y, z], angular_diameter_deg}]}
Writes <out_dir>/<dir or id>/view_NNN.exr (float32 RGB, scene-linear: an EXR is written before any
view transform) and prints one line `RENDERED <json {columns: {id: {view_NNN: path}}, seconds:
{id: [s per view]}, notes: [str]}>`.

A column at unit strength, the way `load_run` lights the scene, so its coefficient is the value
lighting.json stores:
  emit  every unit of the column glows with its emission map (sRGB, read as linear) x 1: the
        coefficient is emission_color x emission_scale
  env   the world at Background strength 1: the coefficient is env.intensity_scale
  sun   a sun light of strength 1 W/m^2 along `direction` (the way the light travels): the
        coefficient is env.sun.irradiance
Every other emission (each Principled BSDF's Emission Strength, each Emission node), the world and
every light that is not a portal are off. Portals stay: they only guide the sampling of the world.

Linear in the source by construction: no clamping (Cycles clamps a sample's value, which is not
linear in the source's strength), no adaptive sampling (its stopping threshold is absolute, so a
unit-strength image, dim, stops early and comes out darker: measured on a synthetic room, the dark
pixels ~10% under the frames rendered at full strength and every lamp coefficient 2-4% high) and a
fixed seed. Denoised with OIDN (albedo + normal guided) when
`denoise`: OIDN takes and returns linear HDR radiance, and a basis image's noise is otherwise summed
K times into the reconstruction and, as noise in the design matrix, pulls every coefficient toward
zero. Denoising is not exactly linear (denoise(a + b) != denoise(a) + denoise(b)), so at very low
samples turn it off and raise the samples instead.
"""
import json
import os
import sys
import time

argv = sys.argv[sys.argv.index("--") + 1:]
spec = json.load(open(argv[0]))
# Blender's Python ignores PYTHONPATH, which carries the import root under the read allow-list.
sys.path[:0] = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p not in sys.path]

import bpy  # noqa: E402

from artisan3d.tools.shared import load_run  # noqa: E402

print(load_run.load(run_dir=spec["run_dir"]), file=sys.stderr)    # resets to factory settings
scene = bpy.context.scene
notes: list = []

prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            break
    except TypeError:
        continue

scene.render.engine = "CYCLES"
c = scene.cycles
c.device, c.samples, c.seed = "GPU", int(spec.get("samples", 128)), 0
c.sample_clamp_direct = c.sample_clamp_indirect = 0.0
c.use_adaptive_sampling = False
c.use_denoising = bool(spec.get("denoise", True))
if c.use_denoising:
    c.denoiser, c.denoising_input_passes, c.denoising_prefilter = "OPENIMAGEDENOISE", "RGB_ALBEDO_NORMAL", "ACCURATE"
scene.render.use_persistent_data = True
scene.render.film_transparent = False
scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
scene.view_settings.exposure, scene.view_settings.gamma = 0.0, 1.0
ims = scene.render.image_settings
ims.media_type, ims.file_format, ims.color_depth, ims.color_mode = "IMAGE", "OPEN_EXR", "32", "RGB"

# ── the scene's own light, so each column can switch it ──────────────────────────────────────

units = {}
for col_name, key in (("room", "part_id"), ("objects", "instance_id")):
    if col_name in bpy.data.collections:
        for o in bpy.data.collections[col_name].objects:
            units[str(o.get(key, o.name))] = o


def _bsdf(mat):
    return next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) \
        if mat and mat.use_nodes else None


def _all_emission_off() -> None:
    for mat in bpy.data.materials:
        if not (mat.use_nodes and mat.node_tree):
            continue
        for n in mat.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                n.inputs["Emission Strength"].default_value = 0.0
            elif n.type == "EMISSION":
                n.inputs["Strength"].default_value = 0.0


_glow_nodes: dict = {}


def _glow(unit: str, emission_map: str) -> bool:
    """The unit's material glows with its map at strength 1 (map linked straight into Emission
    Color, so no colour or scale from lighting.json rides along)."""
    obj = units.get(unit)
    if obj is None:
        notes.append(f"{unit} is not in the scene: its column has no light from it")
        return False
    if obj.type != "MESH" or not obj.data.uv_layers:
        notes.append(f"{unit} has no UVs (not textured): its glow cannot render")
        return False
    if not os.path.exists(emission_map):
        notes.append(f"{unit}: no emission map at {emission_map}")
        return False
    mat = obj.data.materials[0] if obj.data.materials else None
    bsdf = _bsdf(mat)
    if bsdf is None:
        notes.append(f"{unit}: its material has no Principled BSDF")
        return False
    nt = mat.node_tree
    key = (mat.name, emission_map)
    if key not in _glow_nodes:
        img = nt.nodes.new("ShaderNodeTexImage")
        img.image = bpy.data.images.load(emission_map, check_existing=True)
        img.image.colorspace_settings.name = "sRGB"
        _glow_nodes[key] = img
    for link in list(bsdf.inputs["Emission Color"].links):
        nt.links.remove(link)
    nt.links.new(_glow_nodes[key].outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.0
    return True


def _world(strength: float) -> bool:
    w = scene.world
    bgs = [n for n in w.node_tree.nodes if n.type == "BACKGROUND"] if w and w.use_nodes else []
    for n in bgs:
        n.inputs["Strength"].default_value = float(strength)
    return bool(bgs)


def _is_portal(o) -> bool:
    return o.type == "LIGHT" and o.data.type == "AREA" and bool(o.data.cycles.is_portal)


lights = [o for o in scene.objects if o.type == "LIGHT" and not _is_portal(o)]
_sun = {}


def _unit_sun(col: dict):
    from mathutils import Vector
    if "obj" not in _sun:
        light = bpy.data.lights.new("basis_sun", "SUN")
        obj = bpy.data.objects.new("basis_sun", light)
        scene.collection.objects.link(obj)
        _sun["obj"] = obj
    obj = _sun["obj"]
    obj.data.energy, obj.data.color = 1.0, (1.0, 1.0, 1.0)
    obj.data.angle = __import__("math").radians(float(col.get("angular_diameter_deg") or 0.53))
    d = Vector([float(v) for v in col["direction"]][:3]).normalized()
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()     # as load_run.world
    return obj


def _dark() -> None:
    _all_emission_off()
    _world(0.0)
    for o in lights:
        o.hide_render = True
    if "obj" in _sun:
        _sun["obj"].hide_render = True


# ── render ───────────────────────────────────────────────────────────────────────────────────

cams = {int(o.get("view", -1)): o for o in bpy.data.collections["cameras"].objects}
scale = float(spec.get("scale", 1.0))
out = {"columns": {}, "seconds": {}, "notes": notes}
for col in spec["columns"]:
    _dark()
    lit = False
    if col["kind"] == "emit":
        lit = any([_glow(u, p) for u, p in col["units"].items()])
    elif col["kind"] == "env":
        lit = _world(1.0)
        if not lit:
            notes.append("env: the scene has no world to light")
    elif col["kind"] == "sun":
        _unit_sun(col).hide_render = False
        lit = True
    if not lit:
        notes.append(f"column {col['id']}: nothing in it can render: left out")
        continue
    d = os.path.join(spec["out_dir"], col.get("dir") or col["id"])
    os.makedirs(d, exist_ok=True)
    paths, secs = {}, []
    for v in spec["views"]:
        cam = cams.get(int(v))
        if cam is None:
            notes.append(f"view {v}: no camera")
            continue
        scene.camera = cam
        scene.render.resolution_x = max(1, int(round(int(cam.get("width", 1024)) * scale)))
        scene.render.resolution_y = max(1, int(round(int(cam.get("height", 768)) * scale)))
        scene.render.resolution_percentage = 100
        scene.render.filepath = os.path.join(d, f"view_{int(v):03d}.exr")
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        secs.append(round(time.time() - t0, 2))
        paths[f"view_{int(v):03d}"] = scene.render.filepath
    out["columns"][col["id"]] = paths
    out["seconds"][col["id"]] = secs
print("RENDERED " + json.dumps(out))
