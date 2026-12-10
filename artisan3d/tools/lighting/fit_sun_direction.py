"""`fit_sun_direction`: the recorded sun's direction fitted to the frames by differentiable rendering
in Mitsuba (the scorer's renderer). Writes nothing unless --record.

    fit_sun_direction.py [--views 3,7,12] [--record] [--out <dir>]

Every other source stays as lighting/lighting.json holds it, and so does the sun's irradiance and
angular diameter: the fit only turns the sun, so its patches and shadow edges land where the frames
have them. The run is built as `lib/mitsuba_scene.py` builds it (what load_run builds in Blender),
each view at 1/4 of the frame's size. The rest of the lighting is rendered once and held fixed (the
full render less the sun's direct light); the error is the frames' own: rest + the sun's direct
light, clipped and sRGB-encoded, against the png. Mitsuba's directional sun has no derivative in its
direction, so Adam turns a far disk light of the same irradiance while the disk shrinks (4 then 2
deg; at the real 0.53 deg the shadow-edge derivative is noise), then a 3x3 grid around the answer
(0.2 then 0.1 deg steps) is checked with the scorer's directional sun. Only views that show a sun
patch, in the render or in the frame, are fitted. Runs in a spawned process (Mitsuba's OptiX);
a minute or a few.

The fit's own error is a cheap stand-in (a fixed rest, the sun's direct light, a shrunk frame), so
it is not reported: whether the fitted sun is better is read by recording it, solving again and
re-rendering the views beside the frames. A fitted direction absorbs what the openings get wrong
too (a window placed off moves the patch as a turned sun does).

--record: record the fitted direction (`record_sun`, method "fit_sun_direction"), keeping the
recorded diameter and irradiance; the new direction re-opens the solved intensities. Without it,
`record` is the `record_sun` call for the answer.

Prints JSON: {recorded: {elevation_deg, azimuth_deg}, fitted: {elevation_deg, azimuth_deg},
moved_deg, views, stages, seconds, note, record | recorded_sun} or {error}.
Refuses: no sun recorded (`record_sun` first; `sun_direction_from_patch` gives a start); a sun
without irradiance (the fit holds it at its solved strength: solve first).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import lighting, mitsuba_scene as ms, run, sun as S  # noqa: E402

#: The fit renders at frame / FIT_SHRINK: a sun patch is large.
FIT_SHRINK = 4
#: Samples per pixel of one gradient render (Adam averages the noise over its steps), of the fixed
#: rest, and of a forward check.
FIT_SPP, REST_SPP, CHECK_SPP = 16, 64, 32
#: Adam runs while the disk shrinks through these sizes (a wide disk gives a usable descent
#: direction).
DISK_STAGES_DEG = (4.0, 2.0)
ADAM_STEPS, ADAM_LR_DEG, VIEWS_PER_STEP = 15, 0.3, 3
CHECK_STEPS_DEG = (0.2, 0.1)
#: The disk stands this far away, so it subtends its size from anywhere in the room.
DISK_DISTANCE_M = 1.0e4
#: A view enters the fit when this share of its pixels is lit by the recorded sun, or the frame is
#: this much brighter than the rest of the lighting there (a patch the render has lost).
SUN_VIEW_SHARE, SUN_LIT_LINEAR = 0.005, 0.15


def disk_radiance(irradiance, diam_deg: float) -> list:
    """Radiance of a disk of this angular diameter that gives `irradiance` on a surface facing it."""
    omega = math.pi * math.tan(math.radians(diam_deg) / 2) ** 2
    return [float(c) / omega for c in irradiance]


def _srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def _sun_only(d: dict, depth: int = 2) -> dict:
    """The scene under the sun alone (sky and glowing units dropped), direct light only."""
    out = {k: ({kk: vv for kk, vv in v.items() if kk != "emitter"} if isinstance(v, dict) else v)
           for k, v in d.items() if k != "sky"}
    out["integrator"] = {"type": "path", "max_depth": depth}
    return out


def _worker(kw: dict) -> dict:
    """Spawned: Mitsuba owns an OptiX context. One scene is alive at a time."""
    import gc
    import traceback
    try:
        os.environ["OUTPUT_DIR"] = kw["run_dir"]
        import drjit as dr
        import mitsuba as mi
        mi.set_variant("cuda_ad_rgb")
        mi.set_log_level(mi.LogLevel.Error)      # the JSON on stdout stays the only output
        from PIL import Image

        def drop():
            gc.collect()
            dr.sync_thread()
            dr.flush_malloc_cache()

        poses, views = run.views(), list(kw["views"])
        small = [{**poses[v], "width": max(1, int(poses[v].get("width") or 1024) // FIT_SHRINK),
                  "height": max(1, int(poses[v].get("height") or 768) // FIT_SHRINK)} for v in views]
        sensors = [ms.sensor(mi, p, FIT_SPP) for p in small]
        photos = [np.asarray(Image.open(poses[v]["rgb_path"]).convert("RGB").resize(
            (p["width"], p["height"]), Image.BOX), np.float32) / 255.0 for v, p in zip(views, small)]
        light, shapes = kw["lighting"], kw["shapes"]
        E, n = list(kw["irradiance"]), len(views)
        el0, az0 = float(kw["elevation_deg"]), float(kw["azimuth_deg"])

        def render_all(sc, spp, params=None):
            return [np.nan_to_num(np.asarray(mi.render(sc, params, sensor=s, spp=spp, seed=0), np.float32))[..., :3]
                    for s in sensors]

        # The rest of the lighting, fixed: the full render less the sun's direct light.
        sc = mi.load_dict(ms.scene_dict(mi, shapes, light))
        full = render_all(sc, REST_SPP)
        del sc
        drop()
        sc = mi.load_dict(_sun_only(ms.scene_dict(mi, shapes, light)))
        sun0 = render_all(sc, REST_SPP)
        del sc
        drop()
        rest = [np.maximum(f - s, 0).astype(np.float32) for f, s in zip(full, sun0)]
        lin = ms.srgb_to_linear
        fit_k = [k for k in range(n)
                 if (S.luminance(sun0[k]) > SUN_LIT_LINEAR).mean() > SUN_VIEW_SHARE
                 or (S.luminance(lin(photos[k]) - rest[k]) > SUN_LIT_LINEAR).mean() > SUN_VIEW_SHARE]
        del full, sun0
        if not fit_k:
            return {"error": "no view shows a sun patch, in the render or in the frame"}

        def travel(el, az):
            el, az = el * (math.pi / 180), az * (math.pi / 180)
            return -mi.Vector3f(dr.cos(el) * dr.cos(az), dr.cos(el) * dr.sin(az), dr.sin(el))

        # Adam on (elevation, azimuth) with a disk sun shrinking; the strength stays the recorded one.
        dd = _sun_only(ms.scene_dict(mi, shapes, light))
        dd.pop("sun", None)
        dd["integrator"] = {"type": "direct_projective", "sppp": 0}
        dd["sundisk"] = {"type": "disk", "emitter": {"type": "area", "radiance": {
            "type": "rgb", "value": disk_radiance(E, DISK_STAGES_DEG[0])}}}
        sc = mi.load_dict(dd, optimize=False)
        p = mi.traverse(sc)
        rest_t = [mi.TensorXf(np.ascontiguousarray(r)) for r in rest]
        photo_t = [mi.TensorXf(np.ascontiguousarray(x)) for x in photos]

        def aim_disk(el, az, d):
            t = travel(el, az)
            pos = -DISK_DISTANCE_M * t
            r = DISK_DISTANCE_M * math.tan(math.radians(d) / 2)
            p["sundisk.to_world"] = (mi.Transform4f().look_at(origin=pos, target=pos + t, up=[0, 0, 1])
                                     @ mi.Transform4f().scale([r, r, 1]))
            p.update()

        opt = mi.ad.Adam(lr=ADAM_LR_DEG)
        opt["el"], opt["az"] = mi.Float(el0), mi.Float(az0)
        stages, step = [], 0
        for d in DISK_STAGES_DEG:
            p["sundisk.emitter.radiance.value"] = mi.Color3f(*disk_radiance(E, d))
            for _ in range(ADAM_STEPS):
                for j in range(VIEWS_PER_STEP):
                    k = fit_k[(step * VIEWS_PER_STEP + j) % len(fit_k)]
                    aim_disk(opt["el"], opt["az"], d)
                    img = mi.render(sc, p, sensor=sensors[k], spp=FIT_SPP, seed=step * 97 + j,
                                    seed_grad=50_000 + step * 97 + j)
                    x = dr.clip(rest_t[k] + img, 0.0, 1.0)
                    x = dr.select(x <= 0.0031308, 12.92 * x,
                                  1.055 * dr.power(dr.maximum(x, 1e-6), 1 / 2.4) - 0.055)
                    dr.backward(dr.mean(dr.square(x - photo_t[k]), axis=None) / VIEWS_PER_STEP)
                opt.step()
                step += 1
            stages.append({"stage": f"disk {d:g} deg", "elevation_deg": round(float(opt["el"][0]), 3),
                           "azimuth_deg": round(float(opt["az"][0]), 3)})
        el, az = stages[-1]["elevation_deg"], stages[-1]["azimuth_deg"]
        del sc, p, opt, rest_t, photo_t
        drop()

        # The 3x3 checks, with the scorer's directional sun.
        sc = mi.load_dict(_sun_only(ms.scene_dict(mi, shapes, light)))
        p = mi.traverse(sc)
        seen: dict = {}

        def loss(e, z):
            key = (round(e, 4), round(z, 4))
            if key not in seen:
                p["sun.to_world"] = mi.Transform4f().look_at(origin=[0, 0, 0], target=S.direction_from_angles(e, z),
                                                             up=[0, 0, 1])
                p.update()
                tot = 0.0
                for k in fit_k:
                    sun = np.nan_to_num(np.asarray(mi.render(sc, p, sensor=sensors[k], spp=CHECK_SPP, seed=0),
                                                   np.float32))[..., :3]
                    tot += float(((_srgb(rest[k] + sun) - photos[k]) ** 2).mean())
                seen[key] = tot / len(fit_k)
            return seen[key]

        for st in CHECK_STEPS_DEG:
            el, az = min(((el + i * st, az + j * st) for i in (-1, 0, 1) for j in (-1, 0, 1)),
                         key=lambda c: loss(*c))
            stages.append({"stage": f"3x3 check {st:g} deg", "elevation_deg": round(el, 3),
                           "azimuth_deg": round(az, 3)})
        del sc, p
        drop()
        return {"elevation_deg": float(el), "azimuth_deg": float(az) % 360.0,
                "views": [views[k] for k in fit_k], "stages": stages}
    except Exception as e:  # noqa: BLE001 — a worker failure is reported, never raised
        return {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}


def fit_sun_direction(views=None, record: bool = False, out_dir: str = "", timeout_s: float = 1800.0) -> dict:
    t0 = time.time()
    light = lighting.read()
    sun = S.sun_of(light["env"])
    if not sun:
        return {"error": "no sun recorded: record_sun first (sun_direction_from_patch gives a start)"}
    if sun.get("irradiance") is None or max(float(c) for c in sun["irradiance"]) <= 0:
        return {"error": "the sun has no irradiance yet: solve first — the fit holds every source, the "
                         "sun included, at its solved strength"}
    poses = run.views()
    idx = list(range(len(poses))) if not views else [int(v) for v in views]
    if not idx or any(not 0 <= v < len(poses) for v in idx):
        return {"error": f"views must be in 0..{len(poses) - 1}, got {views!r}"}
    el0, az0 = S.angles_of(sun["direction"])
    diam = float(sun.get("angular_diameter_deg") or S.DEFAULT_ANGULAR_DIAMETER_DEG)
    work = os.path.abspath(out_dir) if out_dir else tempfile.mkdtemp(prefix="fit_sun_")
    try:
        shapes = ms.shapes(os.path.join(work, "meshes"))
        kw = {"run_dir": run.run_dir(), "shapes": shapes, "lighting": light, "views": idx,
              "elevation_deg": el0, "azimuth_deg": az0, "irradiance": [float(c) for c in sun["irradiance"]]}
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
            res = ex.submit(_worker, kw).result(timeout=timeout_s)
    except Exception as e:  # noqa: BLE001 — a child crash must not kill the caller
        return {"error": f"fit subprocess failed: {type(e).__name__}: {e}"}
    finally:
        if not out_dir:
            shutil.rmtree(work, ignore_errors=True)
    if res.get("error"):
        return res
    el, az = res["elevation_deg"], res["azimuth_deg"]
    moved = S.angle_between_deg(S.direction_from_angles(el0, az0), S.direction_from_angles(el, az))
    out = {"recorded": {"elevation_deg": round(el0, 3), "azimuth_deg": round(az0, 3)},
           "fitted": {"elevation_deg": round(el, 3), "azimuth_deg": round(az, 3)},
           "moved_deg": round(moved, 3), "views": res["views"], "stages": res["stages"]}
    if record:
        from artisan3d.tools.lighting.record_sun import record_sun
        rec = record_sun(elevation_deg=el, azimuth_deg=az, angular_diameter_deg=diam,
                         note=f"fit_sun_direction: moved {moved:.2f} deg from the recorded sun",
                         method="fit_sun_direction")
        if "error" in rec:
            return {**out, "error": f"record_sun refused the fitted sun: {rec['error']}"}
        out["recorded_sun"] = rec
        note = "recorded; solve again and re-render the views beside the frames to read whether it is better"
    else:
        out["record"] = (f'record_sun.py --elevation_deg {el:.2f} --azimuth_deg {az:.2f} '
                         f'--angular_diameter_deg {diam:g} --note "fit_sun_direction"')
        note = ("nothing written: record it (or --record), solve again and re-render the views beside "
                "the frames to read whether it re-renders them better; keep the recorded sun if not")
    return {**out, "seconds": round(time.time() - t0, 1),
            "note": f"the fitted sun is {moved:.2f} deg from the recorded one; {note}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--views", default="", help="input views to fit, comma-separated (default every view)")
    ap.add_argument("--record", action="store_true", help="record the fitted direction")
    ap.add_argument("--out", default="", help="keep the Mitsuba meshes here (default: a temp dir, removed)")
    a = ap.parse_args()
    try:
        views = [int(v) for v in a.views.split(",") if v.strip()]
    except ValueError:
        print(json.dumps({"error": f"--views must be comma-separated ints, got {a.views!r}"}))
        return
    print(json.dumps(fit_sun_direction(views, a.record, a.out), default=str))


if __name__ == "__main__":
    main()
