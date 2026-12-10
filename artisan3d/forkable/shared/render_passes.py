"""Render one camera of the Blender scene in the INPUT's conventions, so it compares directly with
that view (`compare.py`). Runs INSIDE Blender, through `execute_blender_code`:

    from artisan3d.forkable.shared import render_passes
    print(render_passes.render("view_003", "<run>/blender/renders/view_003"))

A fork (a copy in the run, edited) runs the same way with `exec(open("<fork>.py").read())`
and then `print(render(...))`.

render(camera, out_dir, passes=("rgb", "depth", "normal"), samples=64, scale=1.0) -> dict of paths
  rgb.png     Cycles on the GPU, denoised (OIDN, albedo + normal guided), Standard view transform
              (plain sRGB, as the frames are), 8-bit
  depth.npy   (H, W) float32, PLANAR metres along the camera's view axis (Cycles' depth pass is
              planar in Blender 5.1, measured); NaN where nothing is hit
  normal.npy  (H, W, 3) float32, WORLD-space normals of the mesh itself (a plain material
              override: no normal map) — not flipped toward the camera, so a face wound the wrong way reads ~180 deg off the input; NaN where nothing
              is hit
Resolution = the camera's `width`/`height` custom properties (set by load_run) x `scale`. Objects
hidden from render (`hide_render`, e.g. input_points) are in no pass. The geometry passes come
from a separate 1-sample render with no pixel filter, so an edge pixel is one surface, not a blend.
"""
import os
import tempfile

import numpy as np

import bpy


def _resolution(scene, cam, scale: float) -> None:
    scene.camera = cam
    scene.render.resolution_x = max(1, int(round(int(cam.get("width", 1024)) * scale)))
    scene.render.resolution_y = max(1, int(round(int(cam.get("height", 768)) * scale)))
    scene.render.resolution_percentage = 100


def _read_parts(path: str) -> dict:
    """{pass name: (H, W, C) float32} from a multilayer EXR, one part per pass."""
    import OpenImageIO as oiio
    inp = oiio.ImageInput.open(path)
    out, i = {}, 0
    try:
        while inp.seek_subimage(i, 0):
            names = list(inp.spec().channelnames)
            px = np.asarray(inp.read_image(format="float"), np.float32)
            out[names[0].split(".")[-2]] = px
            i += 1
    finally:
        inp.close()
    return out


def _geometry(scene, out_dir: str, passes) -> dict:
    vl = scene.view_layers[0]
    ims = scene.render.image_settings
    saved = dict(samples=scene.cycles.samples, filter_width=scene.cycles.filter_width,
                 use_denoising=scene.cycles.use_denoising, z=vl.use_pass_z,
                 normal=vl.use_pass_normal, media=ims.media_type, fmt=ims.file_format,
                 depth=ims.color_depth, path=scene.render.filepath, override=vl.material_override)
    scene.cycles.samples, scene.cycles.filter_width, scene.cycles.use_denoising = 1, 0.01, False
    # the mesh's own normals: a plain material, so no normal map (or transmission) reaches the pass
    plain = bpy.data.materials.get("_geometry_pass") or bpy.data.materials.new("_geometry_pass")
    vl.material_override = plain
    vl.use_pass_z = vl.use_pass_normal = True
    ims.media_type, ims.file_format, ims.color_depth = "MULTI_LAYER_IMAGE", "OPEN_EXR_MULTILAYER", "32"
    tmp = tempfile.mkdtemp(prefix="passes_")
    try:
        scene.render.filepath = os.path.join(tmp, "passes.exr")
        bpy.ops.render.render(write_still=True)
        parts = _read_parts(scene.render.filepath)
    finally:
        scene.cycles.samples, scene.cycles.filter_width = saved["samples"], saved["filter_width"]
        scene.cycles.use_denoising = saved["use_denoising"]
        vl.use_pass_z, vl.use_pass_normal = saved["z"], saved["normal"]
        ims.media_type, ims.file_format, ims.color_depth = saved["media"], saved["fmt"], saved["depth"]
        scene.render.filepath = saved["path"]
        vl.material_override = saved["override"]
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)
    z = parts["Depth"][..., 0]
    hit = np.isfinite(z) & (z > 0) & (z < 1e9)
    out = {}
    if "depth" in passes:
        out["depth"] = os.path.join(out_dir, "depth.npy")
        np.save(out["depth"], np.where(hit, z, np.nan).astype(np.float32))
    if "normal" in passes:
        n = parts["Normal"][..., :3].copy()
        n[~hit] = np.nan
        out["normal"] = os.path.join(out_dir, "normal.npy")
        np.save(out["normal"], n.astype(np.float32))
    return out


def render(camera: str, out_dir: str, passes=("rgb", "depth", "normal"), samples: int = 64,
           scale: float = 1.0) -> dict:
    scene = bpy.context.scene
    cam = bpy.data.objects[camera]
    os.makedirs(out_dir, exist_ok=True)
    _resolution(scene, cam, scale)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    out = {}
    if "rgb" in passes:
        ims = scene.render.image_settings
        ims.media_type, ims.file_format, ims.color_depth = "IMAGE", "PNG", "8"
        scene.cycles.samples = int(samples)
        # the frames are plain sRGB: the Standard view transform, not Blender's default AgX
        scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
        scene.view_settings.exposure, scene.view_settings.gamma = 0.0, 1.0
        c = scene.cycles
        c.use_denoising, c.denoiser = True, "OPENIMAGEDENOISE"
        c.denoising_input_passes, c.denoising_prefilter = "RGB_ALBEDO_NORMAL", "ACCURATE"
        scene.render.filepath = os.path.join(out_dir, "rgb.png")
        bpy.ops.render.render(write_still=True)
        out["rgb"] = scene.render.filepath
    if "depth" in passes or "normal" in passes:
        out.update(_geometry(scene, out_dir, passes))
    return out
