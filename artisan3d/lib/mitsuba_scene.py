"""The run as a Mitsuba scene: what `tools/shared/load_run.py` builds in Blender, built for Mitsuba
(the renderer the texture fit differentiates through).

    shapes(mesh_dir)                 -> [shape]: every surface load_run draws, one OBJ each
    lighting()                       -> lighting/lighting.json ({} before the lighting stage)
    scene_dict(mi, shapes, lighting, integrator="path", max_depth=MAX_DEPTH, hide_emitters=False,
               float_maps=())        -> the dict for mi.load_dict
    sensor(mi, pose, spp)            -> a perspective sensor at one input view (box-filtered film)
    denoise(mi, img, scene, sensor)  -> (image, denoised?): OptiX, guided by albedo and normal
    render(views, out_dir, spp=SPP)  -> {view_NNN: png}: the views rendered, in a spawned process

What matches load_run, shape by shape:
  room parts   room_<part_id>: the unit's prepared.npz in world space when its bake still fits
               the part (else the part's own faces, grey); the faces of room.obj in no part are
               `room_rest`, grey. Two-sided.
  objects      object_<instance_id>: textured.glb at prepared -> canonical -> transform (the unit
               without a bake: its mesh at the transform, grey). Two-sided unless it transmits.
  material     Mitsuba's `principled` (single-scatter GGX, as load_run sets Blender's Principled):
               albedo.png (sRGB), roughness / metallic (raw), normal.png as a tangent-space
               `normalmap`, and for an object transparency.png as `spec_trans` — TRANSMISSION,
               never alpha. A transmissive bsdf cannot sit in `twosided`; it shades both faces.
               Untextured: base colour 0.6, roughness 0.9 (load_run's grey).
  emission     a light_sources row on a textured unit: an area emitter of radiance emission_map
               (sRGB -> linear) x emission_color x emission_scale on the unit's UVs, or
               emission_color x emission_scale where the map file is missing; a light source with
               no texture does not glow (as load_run). Mitsuba's area emitter lights the front
               face only; Blender's emission lights both.
  world        the environment map at intensity_scale, turned by rotation_deg (its sky on +Z);
               a constant dim neutral world without one; the sun as a directional emitter (a delta:
               Blender's disc of angular_diameter_deg is not modelled). Light portals are a Cycles
               sampling hint and have no Mitsuba counterpart.
  normals      flat per face (`face_normals`), as load_run's meshes.
Mitsuba runs in a spawned process: its cuda variant owns an OptiX context and the parent may hold
nvdiffrast's.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from artisan3d.lib import run, scene, texture

#: Bounce depth: light through a curtain and a window pane crosses four dielectric surfaces before
#: the sky; at 4 those paths end black and the room renders several times darker.
MAX_DEPTH = 8
SPP = 64                     # the forward render (the photometric reading's 64)
GUIDE_SPP = 16               # albedo / normal guides of the denoiser
SEED = 0                     # every view one seed: re-reading an unchanged run gives one number
NEUTRAL_WORLD = (0.05, 0.05, 0.06)
GREY = {"base_color": 0.6, "roughness": 0.9}
#: Mitsuba's envmap puts the equirect's top row on +Y; the run is Z-up.
ENV_UP_DEG = 90.0
#: The bitmap property each texture map feeds.
PROP = {"albedo": "base_color", "roughness": "roughness", "metallic": "metallic",
        "transparency": "spec_trans"}


def srgb_to_linear(x):
    x = np.asarray(x, np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1.0 / 2.4) - 0.055)


def lighting() -> dict:
    d = run.read_json(run.path("lighting"), {})
    return d if isinstance(d, dict) else {}


def _unit_of(object_id) -> str:
    oid = str(object_id or "")
    if oid.startswith("part:"):
        return oid[len("part:"):]
    if oid.startswith("region:"):
        return oid[len("region:"):].partition("/")[0]
    return oid


def _write_obj(path: str, V, F, UV=None) -> None:
    """A bare OBJ (v / vt / f), UV in Blender's convention (v up): Mitsuba reads `vt` that way."""
    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64) + 1
    with open(path, "w") as f:
        np.savetxt(f, V, fmt="v %.7f %.7f %.7f")
        if UV is not None:
            np.savetxt(f, np.asarray(UV, np.float64), fmt="vt %.7f %.7f")
            np.savetxt(f, np.repeat(F, 2, axis=1), fmt="f %d/%d %d/%d %d/%d")
        else:
            np.savetxt(f, F, fmt="f %d %d %d")


def _maps(uid: str, transmits: bool) -> dict:
    d = texture.unit_dir(uid)
    out = {}
    for name in ("albedo", "roughness", "metallic", "normal") + (("transparency",) if transmits else ()):
        p = os.path.join(d, f"{name}.png")
        if os.path.exists(p):
            out[name] = p
    if "transparency" in out and not _any_above(out["transparency"], 2):
        del out["transparency"]          # an all-opaque map: keep the bsdf nestable in twosided
    if "normal" in out and not _any_off_flat(out["normal"]):
        del out["normal"]                # a flat normal map changes nothing
    return out


def _any_above(path: str, v: int) -> bool:
    from PIL import Image
    return int(np.asarray(Image.open(path).convert("L")).max()) > v


def _any_off_flat(path: str) -> bool:
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB"), np.int16)
    return bool((np.abs(a - np.asarray(texture.FLAT_NORMAL, np.int16)) > 2).any())


def _farthest(A, B) -> float:
    from scipy.spatial import cKDTree
    return float(cKDTree(B).query(A)[0].max()) if len(A) and len(B) else np.inf


def shapes(mesh_dir: str) -> list[dict]:
    """Every surface load_run draws, as {id, unit, kind, obj, to_world (4x4), maps {name: png},
    emit (light_sources row or None), note}. Writes one OBJ per shape under mesh_dir."""
    os.makedirs(mesh_dir, exist_ok=True)
    emit = {_unit_of(r.get("object_id")): r for r in lighting().get("light_sources") or []
            if isinstance(r, dict)}
    out = []

    def add(sid, unit, kind, V, F, UV, to_world, maps, note=""):
        sid = sid.replace(".", "_").replace("/", "_")
        path = os.path.join(mesh_dir, f"{sid}.obj")
        _write_obj(path, V, F, UV if maps else None)
        e = emit.get(unit) if unit else None
        if e is not None and not maps:
            note, e = f"{unit} is a light source with no texture: it does not glow", None
        out.append({"id": sid, "unit": unit, "kind": kind, "obj": path,
                    "to_world": np.asarray(to_world, float).tolist(), "maps": maps, "emit": e,
                    "note": note})

    room = run.path("room")
    if os.path.exists(room):
        Vr, Fr = scene.load_mesh(room)
        used = np.zeros(len(Fr), bool)
        for p in run.parts():
            idx = np.asarray([i for i in p.get("faces") or [] if 0 <= i < len(Fr)], np.int64)
            if not len(idx):
                continue
            used[idx] = True
            pid = p["part_id"]
            vid, inv = np.unique(Fr[idx].reshape(-1), return_inverse=True)
            V, F = Vr[vid], inv.reshape(-1, 3)
            got = texture.world_mesh(pid) if os.path.exists(os.path.join(texture.unit_dir(pid), "albedo.png")) else None
            note = ""
            if got is not None:
                W, Fw, UV = got
                extent = float((V.max(0) - V.min(0)).max())
                far = max(_farthest(W, V), _farthest(V, W))
                if far <= 1e-4 * max(extent, 1.0):
                    add(f"room_{pid}", pid, "surface", W, Fw, UV, np.eye(4), _maps(pid, False))
                    continue
                note = f"{pid}: its bake is of another shape ({far:.3f} m off): left grey"
            add(f"room_{pid}", pid, "surface", V, F, None, np.eye(4), {}, note)
        if (~used).any():
            idx = np.nonzero(~used)[0]
            vid, inv = np.unique(Fr[idx].reshape(-1), return_inverse=True)
            add("room_rest", "", "rest", Vr[vid], inv.reshape(-1, 3), None, np.eye(4), {})

    for r in run.instances():
        mp_ = r.get("mesh_path")
        if not (mp_ and os.path.exists(mp_)):
            continue
        iid = r["instance_id"]
        T = scene.pose(r)
        T = np.eye(4) if T is None else T
        got = texture.read_mesh(iid) if os.path.exists(os.path.join(texture.unit_dir(iid), "albedo.png")) else None
        if got is not None:
            Vp, F, UV = got
            add(f"object_{iid}", iid, "object", Vp, F, UV, texture.prepared_to_world(iid), _maps(iid, True))
        else:
            V, F = scene.load_mesh(mp_)
            add(f"object_{iid}", iid, "object", V, F, None, T, {})
    return out


def _bitmap(mi, path: str, name: str, as_float: bool) -> dict:
    """A bitmap texture of one map. Mitsuba keeps an 8-bit png as uint8 (no gradient flows into
    it); `as_float` loads it as linear float32 instead (the albedo decoded from sRGB), which is the
    same lookup and can be differentiated."""
    if not as_float:
        return {"type": "bitmap", "filename": path, "raw": name != "albedo"}
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB" if name == "albedo" else "L"), np.float32) / 255.0
    a = srgb_to_linear(a) if name == "albedo" else a[..., None]
    return {"type": "bitmap", "bitmap": mi.Bitmap(np.ascontiguousarray(a, np.float32)), "raw": True}


def _bsdf(mi, shape: dict, as_float: bool = False) -> dict:
    m = shape["maps"]
    if not m:
        inner = {"type": "principled", "base_color": {"type": "rgb", "value": [GREY["base_color"]] * 3},
                 "roughness": GREY["roughness"], "metallic": 0.0}
        return {"type": "twosided", "brdf_0": inner}
    inner = {"type": "principled"}
    for name in ("albedo", "roughness", "metallic", "transparency"):
        if name in m:
            inner[PROP[name]] = _bitmap(mi, m[name], name, as_float)
    bsdf = inner
    if "normal" in m:
        bsdf = {"type": "normalmap", "normalmap": {"type": "bitmap", "filename": m["normal"], "raw": True},
                "nested_bsdf": inner}
    return bsdf if "transparency" in m else {"type": "twosided", "brdf_0": bsdf}


def _emitter(mi, row: dict, has_uv: bool):
    scale = float(row.get("emission_scale") or 0.0)
    if scale <= 0:
        return None
    c = np.maximum(np.asarray([float(x) for x in (row.get("emission_color") or [1.0, 1.0, 1.0])][:3]), 0.0)
    emap = str(row.get("emission_map") or "")
    if emap and os.path.exists(emap) and has_uv:
        from PIL import Image
        lin = srgb_to_linear(np.asarray(Image.open(emap).convert("RGB"), np.float32) / 255.0)
        rad = mi.Bitmap(np.ascontiguousarray((lin * c * scale).astype(np.float32)))
        return {"type": "area", "radiance": {"type": "bitmap", "bitmap": rad, "raw": True}}
    return {"type": "area", "radiance": {"type": "rgb", "value": (c * scale).tolist()}}


def scene_dict(mi, shapes_: list, light: dict, integrator: str = "path", max_depth: int = MAX_DEPTH,
               hide_emitters: bool = False, float_maps=()) -> dict:
    """`float_maps`: shape ids whose maps load as float (the ones a fit differentiates)."""
    T = mi.ScalarTransform4f
    d = {"type": "scene",
         "integrator": {"type": integrator, "max_depth": int(max_depth), "hide_emitters": bool(hide_emitters)}}
    env = light.get("env") or {}
    hdri = str(light.get("hdri_path") or "")
    scale = env.get("intensity_scale")
    scale = 1.0 if scale is None else float(scale)
    if scale > 0:
        if hdri and os.path.exists(hdri):
            # Blender turns the lookup vector, Mitsuba the emitter: rotation_deg is negated.
            d["sky"] = {"type": "envmap", "filename": hdri, "scale": scale,
                        "to_world": T().rotate([1, 0, 0], ENV_UP_DEG).rotate(
                            [0, 1, 0], -float(env.get("rotation_deg") or 0.0))}
        else:
            d["sky"] = {"type": "constant", "radiance": {"type": "rgb", "value": [c * scale for c in NEUTRAL_WORLD]}}
    sun = env.get("sun")
    if isinstance(sun, dict) and sun.get("direction") is not None and sun.get("irradiance") is not None:
        irr = [max(0.0, float(v)) for v in sun["irradiance"]][:3]
        if max(irr) > 0:
            d["sun"] = {"type": "directional", "direction": [float(v) for v in sun["direction"]][:3],
                        "irradiance": {"type": "rgb", "value": irr}}
    for s in shapes_:
        sh = {"type": "obj", "filename": s["obj"], "face_normals": True,
              "to_world": T(np.asarray(s["to_world"], float)), "bsdf": _bsdf(mi, s, s["id"] in float_maps)}
        if s.get("emit"):
            e = _emitter(mi, s["emit"], bool(s["maps"]))
            if e is not None:
                sh["emitter"] = e
        d[s["id"]] = sh
    return d


def sensor(mi, pose: dict, spp: int = SPP):
    """A perspective sensor at one input view: OpenGL c2w (looks -Z, +Y up), horizontal fov. The
    film's reconstruction filter is a BOX: the OptiX denoiser needs pixels whose noise is
    independent, and the default Gaussian spreads each sample over its neighbours."""
    M = np.asarray(pose["c2w_matrix"], float).reshape(4, 4)
    o = M[:3, 3]
    return mi.load_dict({
        "type": "perspective", "fov_axis": "x", "fov": float(np.degrees(float(pose.get("fov") or np.radians(60.0)))),
        "near_clip": 0.01, "far_clip": 1000.0,
        "to_world": mi.ScalarTransform4f().look_at(origin=o.tolist(), target=(o - M[:3, 2]).tolist(),
                                                   up=M[:3, 1].tolist()),
        "sampler": {"type": "independent", "sample_count": int(spp)},
        "film": {"type": "hdrfilm", "width": int(pose.get("width") or 1024), "height": int(pose.get("height") or 768),
                 "rfilter": {"type": "box"}, "pixel_format": "rgb"}})


def denoise(mi, img: np.ndarray, scene_, sensor_, _cache: dict = {}):  # noqa: B006 — one denoiser per size
    """(image, denoised?): OptiX over one linear render, guided by the first-hit albedo and shading
    normal (unguided it cannot tell a texture edge from noise and smears both)."""
    size = img.shape[1::-1]
    noisy = mi.TensorXf(np.ascontiguousarray(img, np.float32))
    try:
        g = np.nan_to_num(np.asarray(mi.render(scene_, sensor=sensor_, spp=GUIDE_SPP, seed=SEED,
                                               integrator=mi.load_dict({"type": "aov", "aovs": "albedo:albedo,nn:sh_normal"})),
                                     np.float32))
        if size not in _cache:
            _cache[size] = mi.OptixDenoiser(input_size=size, albedo=True, normals=True, temporal=False)
        out = _cache[size](noisy, albedo=mi.TensorXf(np.ascontiguousarray(g[..., 0:3])),
                           normals=mi.TensorXf(np.ascontiguousarray(g[..., 3:6])),
                           to_sensor=sensor_.world_transform().inverse())
        return np.asarray(out, np.float32), True
    except Exception:  # noqa: BLE001 — no OptiX: the render stays as sampled
        return img, False


def _render_worker(run_dir: str, views: list, out_dir: str, spp: int, mesh_dir: str) -> dict:
    os.environ["OUTPUT_DIR"] = run_dir
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    from PIL import Image
    sh = shapes(mesh_dir)
    sc = mi.load_dict(scene_dict(mi, sh, lighting()))
    poses = run.views()
    out, denoised = {}, True
    for i in views:
        s = sensor(mi, poses[i], spp)
        img = np.nan_to_num(np.asarray(mi.render(sc, sensor=s, spp=spp, seed=SEED), np.float32))[..., :3]
        img, ok = denoise(mi, img, sc, s)
        denoised &= ok
        p = os.path.join(out_dir, f"view_{i:03d}.png")
        Image.fromarray(np.rint(linear_to_srgb(img) * 255).astype(np.uint8)).save(p)
        out[f"view_{i:03d}"] = p
    return {"renders": out, "denoised": denoised, "notes": [s["note"] for s in sh if s["note"]]}


def render(views=None, out_dir: str = "", spp: int = SPP, timeout_s: float = 3600.0) -> dict:
    """Render input views (default all) of the run as it is on disk: path tracing, MAX_DEPTH
    bounces, emitters and sky visible, denoised. Writes out_dir/view_NNN.png (clipped, sRGB)."""
    import tempfile
    views = list(range(len(run.views()))) if views is None else [int(v) for v in views]
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mitsuba_meshes_") as tmp:
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
            return ex.submit(_render_worker, run.run_dir(), views, out_dir, int(spp), tmp).result(timeout=timeout_s)
