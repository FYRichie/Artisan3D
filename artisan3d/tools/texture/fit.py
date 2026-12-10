"""`fit`: measure a texture unit's material values against the solved lighting, by differentiable
rendering. Writes NOTHING to the unit: it reports the values, you decide whether your maps take them.

    python artisan3d/tools/texture/fit.py --unit sofa [--parts cushion,frame] [--views 3,7]
        [--max-views 3] [--iters 200] [--no-picture] [--out <dir>]

WHAT IS FITTED, per part and per map, an affine transfer that keeps the map's own detail:

    out = clip(a * clip(map, lo, hi) + b, lo, hi)      lo, hi = 0.01, 0.99 (transparency 0, 0.99)

    albedo        a, b per channel, on LINEAR values (decode the sRGB png, transfer, encode)
    roughness     a, b on the stored 0..1 value
    metallic      a, b
    transparency  a, b (objects only; the transmission weight)

`a` moves the contrast, `b` the level. Texels in no part keep their value. Not fitted: the lighting
(frozen as lighting/lighting.json holds it), the normal map, emission. A map with almost no spread
over a part is listed in that part's `flat`: there a and b are one degree of freedom, read the mean.

--parts: UV masks on the unit's atlas (L png at the albedo's size, white = in; what `select_region`
writes), as paths or region names under texture/<unit>/regions/. A texel in two parts belongs to the
first. Default: the whole unit, one part.

HOW: the run is built in Mitsuba (`lib/mitsuba_scene.py`: what load_run builds in Blender) and `a`,
`b` are optimised by Adam through `prb` against the photographs, on the pixels where the unit is the
frontmost surface (`texture.view_raster`), the reconstruction's depth agrees with the input depth
(--tol-m) and the segmentation agrees (an object: inside its mask in that view; a room part: in no
object's mask). The views with the most such pixels are used (--max-views, or the --views named).
The error is the frames' own: the render clipped to 1 and sRGB-encoded, as a png shows it, against
the png. `error_before` / `error_after` are its RMSE over those pixels (0..1 sRGB), read off
denoised renders at --eval-spp (the picture's renders). Each step's gradient is unbiased: the
residual comes from one render and the gradient flows through a second, independent one (with a
single render the noise's own variance is in the loss, and saturating the map into the clip is the
cheapest way to shrink it). Only the rays that reach a measured pixel are traced in a step: each
kept pixel gets exactly the samples a full render gives it, at a fraction of the cost. Runs in a
spawned process (Mitsuba's OptiX vs nvdiffrast); minutes.

A fall in the pixel error is not proof the values are the unit's material: a sharp reflection that
lands a few pixels off costs more than a flat average, so chrome can fit to grey plastic. Look at
the picture (frame | before | after, per view, denoised) before you take a value.

Prints JSON: {unit, kind, parts: [{part, texels, maps: {name: {a, b, mean_before, mean_after,
spread}}, flat}], error_before, error_after, pixels, views, view_pixels, finite, picture, out_dir,
seconds} or {error}. Means are over the part's texels, albedo as sRGB. To take the values:
    from artisan3d.tools.texture.fit import transfer
    arrays = transfer(unit, result)        # {map: array as on disk}; then texture.write_maps(unit, arrays)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import mitsuba_scene as ms, run, texture  # noqa: E402

FIT_MAPS = ("albedo", "roughness", "metallic", "transparency")
RANGE = {"transparency": (0.0, 0.99)}
DEFAULT_RANGE = (0.01, 0.99)
MIN_VIEW_PIXELS = 256          # a view with fewer measured pixels is dropped
MIN_UNIT_PIXELS = 1024         # fewer over all views: nothing to fit against
FLAT_SPREAD = 0.02             # texel std under this: the map is flat over the part
PRIOR_WEIGHT = 0.001           # pull toward a=1, b=0: breaks the flat-map tie, keeps an unseen channel still
#                              (0.02 held a recovered albedo gain at 1.3 of 1.67 on a test box: too strong
#                              once the gradient is unbiased and the error small)
RANGE_WEIGHT = 1.0             # out-of-range mass is penalised (a clip has no gradient past its edge)


def value_range(name: str) -> tuple:
    return RANGE.get(name, DEFAULT_RANGE)


def _part_masks(uid: str, parts: list, hw: tuple) -> list:
    """[(name, (H, W) bool)] at the albedo's size, disjoint (first part wins)."""
    from PIL import Image
    if not parts:
        return [("", np.ones(hw, bool))]
    taken, out = np.zeros(hw, bool), []
    for p in parts:
        path = p if os.path.isfile(p) else os.path.join(texture.unit_dir(uid), "regions", f"{p}.png")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"no part mask {p!r} (a png path, or a region under {texture.unit_dir(uid)}/regions/)")
        m = np.asarray(Image.open(path).convert("L")) > 127
        if m.shape != hw:
            raise ValueError(f"{path} is {m.shape[1]}x{m.shape[0]}; the atlas (albedo) is {hw[1]}x{hw[0]}")
        m = m & ~taken
        taken |= m
        out.append((os.path.abspath(path), m))
    return out


def _measured_pixels(uid: str, kind: str, views: list, tol_m: float) -> dict:
    """{view: (H, W) bool}: where the unit is frontmost, the depth agrees and the masks agree."""
    from artisan3d.forkable.shared import cross_view_ref as cvr
    from artisan3d.verification.quality import geometry
    poses, rows = run.views(), run.instances()
    out = {}
    for v, scene_d, _ in geometry.rasterize(views):
        p = poses[v]
        if not p.get("depth_path"):
            continue
        m = texture.view_raster(uid, v)["mask"]
        d = cvr.load_depth(p["depth_path"])
        m &= np.isfinite(d) & (d > 0) & (np.abs(scene_d - d) <= tol_m)
        masks = [(r["instance_id"], x["mask_path"]) for r in rows for x in r.get("masks") or []
                 if int(x.get("view_idx", -1)) == v and os.path.exists(x.get("mask_path", ""))]
        if kind == "object":
            own = [path for iid, path in masks if iid == uid]
            if any(r.get("masks") for r in rows if r["instance_id"] == uid):
                m &= np.any([cvr.load_mask(q) for q in own], 0) if own else False
        else:
            for _, q in masks:
                m &= ~cvr.load_mask(q)
        if int(m.sum()) >= MIN_VIEW_PIXELS:
            out[v] = m
    return out


def _lanes(mi, scene, sensors: dict, masks: dict) -> dict:
    """{view: prb integrator} that traces only the camera rays whose samples reach a measured pixel:
    the measured pixels grown by the film filter's radius (+1). The wavefront keeps the full frame,
    so each kept lane draws the random numbers of a full render; a cropped film would renumber them."""
    from mitsuba.python.ad.integrators.prb import PRBIntegrator
    from scipy.ndimage import binary_dilation
    import drjit as dr

    class LanePRB(PRBIntegrator):
        lanes, width = None, 0

        def sample_rays(self, scene, sensor, sampler):
            ray, weight, pos = super().sample_rays(scene, sensor, sampler)
            px = mi.Vector2i(dr.floor(pos))
            idx = mi.UInt32(dr.clip(px.y, 0, 1 << 30) * self.width + dr.clip(px.x, 0, self.width - 1))
            self._active = dr.gather(mi.Bool, self.lanes, idx)
            return ray, weight, pos

        def sample(self, mode, scene, sampler, ray, δL, state_in, active, **kw):
            return super().sample(mode, scene, sampler, ray, δL, state_in, active & self._active, **kw)

    src, out = scene.integrator(), {}
    for v, m in masks.items():
        film = sensors[v].film()
        integ = LanePRB(mi.Properties())
        for a in ("max_depth", "rr_depth", "hide_emitters"):
            setattr(integ, a, getattr(src, a))
        reach = int(np.ceil(film.rfilter().radius())) + 1
        integ.lanes = mi.Bool(binary_dilation(m, iterations=reach).ravel())
        integ.width = int(film.crop_size()[0])
        out[v] = integ
    return out


def _worker(kw: dict) -> dict:
    """Spawned: optimise (a, b) per part per map, the lighting frozen."""
    import traceback
    try:
        os.environ["OUTPUT_DIR"] = kw["run_dir"]
        import drjit as dr
        import mitsuba as mi
        mi.set_variant("cuda_ad_rgb")
        from PIL import Image

        sid = kw["shape_id"]
        # optimize=False: no shape merging, so the unit keeps its id
        scene = mi.load_dict(ms.scene_dict(mi, kw["shapes"], kw["lighting"], integrator="prb", float_maps=[sid]),
                             optimize=False)
        params = mi.traverse(scene)
        keys = {}
        for n in kw["maps"]:
            hits = [k for k in params.keys() if k.startswith(sid + ".") and k.endswith(f".{ms.PROP[n]}.data")]
            if hits:
                keys[n] = hits[0]
        if "albedo" not in keys:
            return {"error": f"no albedo texture on {sid} in the Mitsuba scene"}
        stored = {n: str(np.asarray(params[k]).dtype) for n, k in keys.items()}
        if any(t != "float32" for t in stored.values()):
            return {"error": f"{sid}'s maps are not stored as float (no gradient reaches them): {stored}"}
        base = {n: np.clip(np.asarray(params[k], np.float32), *value_range(n)) for n, k in keys.items()}
        shape = {n: base[n].shape for n in base}
        flat = {n: mi.Float(base[n].ravel()) for n in base}
        ncoef = {n: 3 if n == "albedo" else 1 for n in base}
        chan = {n: (dr.arange(mi.UInt32, base[n].size) % shape[n][2]) if ncoef[n] == 3
                else dr.zeros(mi.UInt32, base[n].size) for n in base}
        parts = {}
        for i, path in enumerate(kw["part_masks"]):
            m = np.load(path)
            parts[i] = {}
            for n in base:
                H, W = shape[n][:2]
                r = m if m.shape == (H, W) else np.asarray(Image.fromarray(m).resize((W, H), Image.NEAREST))
                parts[i][n] = r.astype(bool)
        sel = {i: {n: mi.Float(np.repeat(parts[i][n].astype(np.float32).ravel(), shape[n][2])) for n in base}
               for i in parts}

        poses = run.views()
        views = [int(v) for v in kw["views"]]
        sensors = {v: ms.sensor(mi, poses[v], kw["spp"]) for v in views}
        masks = {v: np.load(kw["pixels"][str(v)]) for v in views}
        lanes = _lanes(mi, scene, sensors, masks)
        frames = {v: mi.TensorXf(np.asarray(Image.open(poses[v]["rgb_path"]).convert("RGB"), np.float32) / 255.0)
                  for v in views}
        weights = {v: mi.TensorXf(np.repeat(masks[v].astype(np.float32)[..., None], 3, 2)) for v in views}
        n_px = float(sum(int(m.sum()) for m in masks.values()) * 3)

        opt = mi.ad.Adam(lr=float(kw["lr"]))
        for i in parts:
            for n in base:
                opt[f"a{i}|{n}"] = mi.Float([1.0] * ncoef[n])
                opt[f"b{i}|{n}"] = mi.Float([0.0] * ncoef[n])

        def compose():
            out, over = {}, mi.Float(0.0)
            for n in base:
                A = mi.Float(1.0) + mi.Float(0.0) * flat[n]
                B = mi.Float(0.0) * flat[n]
                for i in parts:
                    A = A + sel[i][n] * (dr.gather(mi.Float, opt[f"a{i}|{n}"], chan[n]) - 1.0)
                    B = B + sel[i][n] * dr.gather(mi.Float, opt[f"b{i}|{n}"], chan[n])
                raw = flat[n] * A + B
                lo, hi = value_range(n)
                over += dr.mean(dr.square(dr.maximum(lo - raw, 0.0)) + dr.square(dr.maximum(raw - hi, 0.0)))
                out[n] = mi.TensorXf(dr.clip(raw, lo, hi), shape[n])
            return out, over

        def install(composed):
            for n, t in composed.items():
                params[keys[n]] = t
            params.update()

        def encode(img):
            x = dr.clip(img, 0.0, 1.0)
            return dr.select(x <= 0.0031308, 12.92 * x, 1.055 * dr.power(dr.maximum(x, 1e-6), 1.0 / 2.4) - 0.055)

        def step_loss(it):
            """The masked squared error with an UNBIASED gradient: the residual is read off one
            render (detached) and its gradient flows through a second, independent one. With one
            render the pixel noise's own variance is part of the loss, and the cheapest way to
            shrink it is to saturate the map into the clip (a measured failure: albedo to white)."""
            value, surrogate = mi.Float(0.0), mi.Float(0.0)
            for v in views:
                with dr.suspend_grad():
                    ref = encode(mi.render(scene, params, sensor=sensors[v], spp=int(kw["spp"]), seed=2 * it + 1,
                                           integrator=lanes[v]))
                    res = dr.detach((ref - frames[v]) * weights[v])
                img = encode(mi.render(scene, params, sensor=sensors[v], spp=int(kw["spp"]), seed=2 * it + 2,
                                       integrator=lanes[v]))
                surrogate += dr.sum(dr.ravel(2.0 * res * img * weights[v]))
                value += dr.sum(dr.ravel(dr.square(res)))
            return surrogate / n_px, float(np.asarray(value)[0]) / n_px

        def prior():
            p = mi.Float(0.0)
            for i in parts:
                for n in base:
                    p += dr.mean(dr.square(opt[f"a{i}|{n}"] - 1.0)) + dr.mean(dr.square(opt[f"b{i}|{n}"]))
            return p

        def measure(state):
            """RMSE over the measured pixels of the DENOISED full-frame render at eval_spp (a raw
            render's noise would be most of the number). The renders are the picture's too."""
            num = 0.0
            for v in views:
                with dr.suspend_grad():
                    img = np.nan_to_num(np.asarray(mi.render(scene, params, sensor=sensors[v], spp=int(kw["eval_spp"]),
                                                             seed=ms.SEED), np.float32))[..., :3]
                    img, _ = ms.denoise(mi, img, scene, sensors[v])
                if kw["picture_dir"]:
                    np.save(os.path.join(kw["picture_dir"], f"render_{state}_{v}.npy"), img)
                d = (ms.linear_to_srgb(img) - np.asarray(frames[v])) * masks[v][..., None]
                num += float((d ** 2).sum())
            return float(np.sqrt(num / n_px))

        install(compose()[0])
        e0 = measure("before")
        trace = []
        for it in range(int(kw["iters"])):
            composed, over = compose()
            install(composed)
            surrogate, value = step_loss(it)
            dr.backward(surrogate + PRIOR_WEIGHT * prior() + RANGE_WEIGHT * over)
            opt.step()
            trace.append(value)
        composed, _ = compose()
        install(composed)
        e1 = measure("after")

        after = {n: np.asarray(composed[n], np.float32) for n in base}
        res = []
        for i in parts:
            row = {}
            for n in base:
                m = parts[i][n]
                if not m.any():
                    continue
                b0, b1 = base[n][m].mean(0), after[n][m].mean(0)
                if n == "albedo":
                    b0, b1 = ms.linear_to_srgb(b0), ms.linear_to_srgb(b1)
                one = (lambda x: [round(float(v), 4) for v in np.atleast_1d(x)[:ncoef[n]]])
                sq = (lambda x: x if len(x) > 1 else x[0])
                row[n] = {"a": sq(one(np.asarray(opt[f"a{i}|{n}"]))), "b": sq(one(np.asarray(opt[f"b{i}|{n}"]))),
                          "mean_before": sq(one(b0)), "mean_after": sq(one(b1)),
                          "spread": round(float(base[n][m].std()), 4)}
            res.append(row)
        return {"parts": res, "error_before": round(e0, 5), "error_after": round(e1, 5),
                "loss_first": round(trace[0], 6) if trace else None, "loss_last": round(trace[-1], 6) if trace else None}
    except Exception as e:  # noqa: BLE001 — a worker failure is reported, never raised
        return {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}


def _picture(out_path: str, views: list, pixels: dict, pdir: str) -> str:
    """One row per view: the frame | the unit's pixels rendered before | after, cropped to the unit."""
    from PIL import Image
    rows, poses = [], run.views()
    for v in views:
        try:
            frame = np.asarray(Image.open(poses[v]["rgb_path"]).convert("RGB"), np.float64) / 255.0
            m = pixels[v]
            rend = [ms.linear_to_srgb(np.load(os.path.join(pdir, f"render_{s}_{v}.npy"))) for s in ("before", "after")]
        except (OSError, KeyError, ValueError):
            return ""
        ys, xs = np.nonzero(m)
        y0, y1 = max(ys.min() - 24, 0), min(ys.max() + 25, m.shape[0])
        x0, x1 = max(xs.min() - 24, 0), min(xs.max() + 25, m.shape[1])
        tiles = [frame]
        for r in rend:
            t = frame.copy()
            t[m] = r[m]
            tiles.append(t)
        row = np.concatenate([np.pad(t[y0:y1, x0:x1], ((2, 2), (2, 2), (0, 0)), constant_values=1.0) for t in tiles], 1)
        im = Image.fromarray(np.rint(row * 255).astype(np.uint8))
        rows.append(im.resize((900, max(1, round(900 * im.height / im.width)))))
    sheet = Image.new("RGB", (900, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(out_path)
    return out_path


def fit(uid: str, parts=None, views=None, max_views: int = 3, iters: int = 200, lr: float = 0.08,
        spp: int = 8, eval_spp: int = 64, tol_m: float = 0.05, picture: bool = True, out_dir: str = "",
        timeout_s: float = 3600.0) -> dict:
    t0 = time.time()
    try:
        kind = texture.kind(uid)
    except KeyError as e:
        return {"error": str(e)}
    if not os.path.exists(run.path("lighting")):
        return {"error": "no lighting/lighting.json yet: there is no solved light to fit under"}
    light = ms.lighting()
    hdri = str(light.get("hdri_path") or "")
    if not (hdri and os.path.exists(hdri)) and not light.get("light_sources") and not (light.get("env") or {}).get("sun"):
        return {"error": "lighting.json holds neither an environment map, a sun nor a light source"}
    if any(ms._unit_of(r.get("object_id")) == uid and float(r.get("emission_scale") or 0) > 0
           for r in light.get("light_sources") or [] if isinstance(r, dict)):
        return {"error": f"{uid} is a light source: its radiance is the lighting's, its reflectance is not fitted"}
    maps = texture.read_maps(uid, ["albedo"])
    if "albedo" not in maps:
        return {"error": f"{uid} has no albedo.png: nothing to fit"}
    try:
        part_masks = _part_masks(uid, parts or [], maps["albedo"].shape[:2])
    except (OSError, ValueError) as e:
        return {"error": str(e)}

    out_dir = os.path.abspath(out_dir or tempfile.mkdtemp(prefix=f"fit_{uid}_"))
    work = os.path.join(out_dir, "work")
    os.makedirs(work, exist_ok=True)
    try:
        cand = list(range(len(run.views()))) if not views else [int(v) for v in views]
        pixels = _measured_pixels(uid, kind, cand, tol_m)
        chosen = sorted(pixels, key=lambda v: -int(pixels[v].sum()))[:int(max_views)] if not views else list(pixels)
        total = int(sum(int(pixels[v].sum()) for v in chosen))
        if total < MIN_UNIT_PIXELS:
            return {"error": f"only {total} px of {uid} are seen and agree with the frames over views {cand}: "
                             f"nothing to fit against", "pixels": total}
        shapes = ms.shapes(os.path.join(work, "meshes"))
        sid = next((s["id"] for s in shapes if s["unit"] == uid), None)
        mine = next((s for s in shapes if s["id"] == sid), None)
        if mine is None or "albedo" not in mine["maps"]:
            note = mine["note"] if mine else "it is not in the scene"
            return {"error": f"{uid} is not textured in the Mitsuba scene ({note})"}
        pix_paths, part_paths = {}, []
        for v in chosen:
            pix_paths[str(v)] = os.path.join(work, f"pixels_{v}.npy")
            np.save(pix_paths[str(v)], pixels[v])
        for i, (_, m) in enumerate(part_masks):
            part_paths.append(os.path.join(work, f"part_{i}.npy"))
            np.save(part_paths[-1], m)
        kw = {"run_dir": run.run_dir(), "shapes": shapes, "lighting": light, "shape_id": sid,
              "maps": [n for n in FIT_MAPS if n in mine["maps"]], "part_masks": part_paths, "views": chosen,
              "pixels": pix_paths, "iters": iters, "lr": lr, "spp": spp, "eval_spp": eval_spp,
              "picture_dir": work if picture else ""}
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
            res = ex.submit(_worker, kw).result(timeout=timeout_s)
        if "error" in res:
            return res
        for (name, m), row in zip(part_masks, res.pop("parts")):
            res.setdefault("parts", []).append({"part": name or "(whole unit)", "texels": int(m.sum()), "maps": row,
                                                "flat": [n for n, x in row.items() if x["spread"] < FLAT_SPREAD]})
        nums = [res["error_before"], res["error_after"]] + [
            x for p in res["parts"] for r in p["maps"].values() for k in ("a", "b") for x in np.atleast_1d(r[k])]
        pic = _picture(os.path.join(out_dir, "before_after.png"), chosen, pixels, work) if picture else ""
        return {"unit": uid, "kind": kind, **res, "pixels": total, "views": chosen,
                "view_pixels": {str(v): int(pixels[v].sum()) for v in chosen},
                "finite": bool(np.isfinite(np.asarray(nums, float)).all()), "picture": pic, "out_dir": out_dir,
                "seconds": round(time.time() - t0, 1)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def transfer(uid: str, result: dict) -> dict:
    """The unit's maps with a fit's values applied exactly as the renderer applied them: {map: float
    array 0..1 as on disk (albedo sRGB)}. Nothing is written."""
    from PIL import Image
    maps = texture.read_maps(uid, [n for n in FIT_MAPS])
    out = {}
    for n, arr in maps.items():
        x = np.clip(ms.srgb_to_linear(arr) if n == "albedo" else np.asarray(arr, np.float64), *value_range(n))
        taken = np.zeros(x.shape[:2], bool)
        changed = False
        for p in result.get("parts") or []:
            ab = (p.get("maps") or {}).get(n)
            if not ab:
                continue
            if p["part"] == "(whole unit)":
                m = np.ones(x.shape[:2], bool)
            else:
                m = np.asarray(Image.open(p["part"]).convert("L"))
                if m.shape != x.shape[:2]:
                    m = np.asarray(Image.fromarray(m).resize(x.shape[1::-1], Image.NEAREST))
                m = m > 127
            m &= ~taken
            taken |= m
            a, b = np.asarray(ab["a"], np.float64), np.asarray(ab["b"], np.float64)
            x[m] = np.clip(x[m] * a + b, *value_range(n))
            changed = True
        if changed:
            out[n] = ms.linear_to_srgb(x) if n == "albedo" else x
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unit", required=True)
    ap.add_argument("--parts", default="", help="comma-separated UV mask pngs or region names (default: whole unit)")
    ap.add_argument("--views", default="", help="comma-separated input views to fit on (default: the best --max-views)")
    ap.add_argument("--max-views", type=int, default=3)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--spp", type=int, default=8, help="samples per pixel per optimisation step")
    ap.add_argument("--eval-spp", type=int, default=64, help="samples per pixel of the denoised renders "
                    "error_before / error_after and the picture are read off")
    ap.add_argument("--tol-m", type=float, default=0.05, help="reconstruction vs input depth agreement")
    ap.add_argument("--no-picture", action="store_true")
    ap.add_argument("--out", default="", help="where the picture goes (default: a new temp dir)")
    a = ap.parse_args()
    split = (lambda s: [x.strip() for x in s.split(",") if x.strip()])
    print(json.dumps(fit(a.unit, split(a.parts), [int(v) for v in split(a.views)], a.max_views, a.iters, a.lr,
                         a.spp, a.eval_spp, a.tol_m, not a.no_picture, a.out)))


if __name__ == "__main__":
    main()
