"""The outdoor environment map by diffusion posterior sampling (DPI): a diffusion prior over outdoor
equirect maps (`third_party/DPI/models/outdoor.pt`), each denoising step steered by the gradient of
a differentiable Mitsuba re-render of the run against the input frames.

    estimate(views=None, steps=50, n_views=1, ...) -> dict   writes the map; lighting.json untouched
    env_path()                                     -> lighting/env.exr
    pad_wrap(x)                                    the (H, W, 3) map as Mitsuba's envmap `data` holds it

THE SCENE is `lib/mitsuba_scene.py`'s, the one the texture fit renders: every room part and object
with its maps, every light_sources row as a FIXED area emitter at its current emission_scale, the
sun as a fixed directional emitter, and the sky an envmap whose texels DPI writes each step. So the
map explains what the emitters and the sun leave unexplained (re-estimate after the intensity solve
moved them). The sky is rendered as mitsuba_scene renders a recorded map (sky on +Z, intensity 1,
rotation 0), so the file written reproduces what was fitted when recorded with rotation_deg 0 and
intensity_scale 1. Emitters and the sky are hidden from camera rays (`hide_emitters`).

THE SAMPLE x in [0, 1] (256 x 256, the prior's resolution) maps to radiance
`scale * (x / normalize) ** gamma`: the brightest texel the map can hold is
`scale * (1 / normalize) ** gamma` (4.6 at the defaults; a visible sun disc needs far more, which
is why the sun is its own source).

THE ERROR per view is the frame's own, as `tools/texture/fit.py` reads it: the render clipped to 1
and sRGB-encoded against the png, over the MEASURED pixels: where the reconstruction is hit, its
planar depth agrees with the input depth (tol_m), the segmentation agrees (an object pixel inside
that object's mask in this view, a room pixel in no object's mask) and the surface is no light
source (the frontmost surface per pixel is rasterized, nvdiffrast, as the geometric reading does).
A view with fewer than MIN_VIEW_PIXELS measured pixels is left out. Each step renders `n_views` of
the chosen views (a random subset when fewer than all) at `width` pixels across. The reported
`rmse` is that error once more, off denoised EVAL_SPP renders with the map as written.

The diffusion schedule is the trained 1000-step one, sampled at `steps` evenly spaced DDIM steps.
Mitsuba and torch run in a spawned process (Mitsuba's OptiX context; the model needs ~10 GB).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from artisan3d.lib import mitsuba_scene as ms, run

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DPI_ROOT = os.path.join(REPO, "third_party", "DPI")
SIZE = 256                    # the prior's map is SIZE x SIZE (the full sphere, equirect)
MIN_VIEW_PIXELS = 256         # a view with fewer measured pixels carries no evidence
EVAL_SPP = 64                 # the renders the reported error and the picture are read off
ENV_FILE = "env.exr"


def env_path() -> str:
    return os.path.join(os.path.dirname(run.path("lighting")), ENV_FILE)


def radiance(x, scale: float, normalize: float, gamma: float):
    """The map's radiance from the prior's sample x in [0, 1] (numpy or torch)."""
    return scale * (x / normalize) ** gamma


def pad_wrap(x):
    """Mitsuba's envmap holds its texels with one wrapped column on each side (u periodic):
    (H, W, C) -> (H, W + 2, C), last column first and first column last. numpy or torch."""
    if hasattr(x, "detach"):
        import torch
        return torch.cat([x[:, -1:], x, x[:, :1]], dim=1)
    return np.concatenate([x[:, -1:], x, x[:, :1]], axis=1)


def _render_pose(pose: dict, width: int) -> dict:
    W, H = int(pose.get("width") or 1024), int(pose.get("height") or 768)
    w = min(W, int(width)) if width else W
    out = {**pose, "width": w, "height": max(1, int(round(H * w / W)))}
    if "intrinsics" in pose:
        out["intrinsics"] = (np.diag([w / W, w / W, 1.0]) @ np.asarray(pose["intrinsics"], float).reshape(3, 3)).tolist()
    return out


def _unit_rasters(poses: dict):
    """Yield (view, unit label (H, W) int, planar depth (H, W)) per render pose: the frontmost room
    part or object (nvdiffrast), label -1 where nothing is hit. Returns the label names first."""
    import nvdiffrast.torch as dr
    import torch

    from artisan3d.forkable.shared import cross_view_ref as cvr
    from artisan3d.lib import scene
    meshes = [(pid, v, f) for pid, (v, f, _) in scene.room_parts().items()] + \
             [(iid, v, f) for iid, (v, f) in scene.objects().items()]
    names = [m[0] for m in meshes]
    yield names
    Vs, Fs, L, off = [], [], [], 0
    for k, (_, v, f) in enumerate(meshes):
        Vs.append(np.asarray(v, np.float64))
        Fs.append(np.asarray(f, np.int64) + off)
        L.append(np.full(len(f), k, np.int64))
        off += len(v)
    V, F, L = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(L)
    dev = torch.device("cuda")
    pos = torch.tensor(np.c_[V, np.ones(len(V))], dtype=torch.float64, device=dev)
    tri = torch.tensor(F, dtype=torch.int32, device=dev)
    lab = torch.tensor(L, device=dev)
    ctx = dr.RasterizeCudaContext(device=dev)
    near, far = 0.01, 1000.0
    for v, p in poses.items():
        W, H = int(p["width"]), int(p["height"])
        K = cvr.intrinsics(p, H, W)
        x, y, z, _ = (pos @ torch.tensor(np.linalg.inv(cvr.c2w(p)), dtype=torch.float64, device=dev).T).unbind(-1)
        w = -z
        clip = torch.stack([2 * (K[0, 0] * x + K[0, 2] * w) / W - w, 2 * (-K[1, 1] * y + K[1, 2] * w) / H - w,
                            -(far + near) / (far - near) * z - 2 * far * near / (far - near), w], -1).float()[None].contiguous()
        rast, _ = dr.rasterize(ctx, clip, tri, resolution=[H, W])
        depth, _ = dr.interpolate(w.float()[None, :, None].contiguous(), rast, tri)
        tid = rast[0, ..., 3].long()
        hit = tid > 0
        unit = torch.where(hit, lab[(tid - 1).clamp(min=0)], torch.full_like(tid, -1))
        d = torch.where(hit, depth[0, ..., 0], torch.full_like(depth[0, ..., 0], float("nan")))
        yield v, unit.cpu().numpy(), d.cpu().numpy()


def _view_inputs(poses: dict, rows: list, emitting: set, tol_m: float, work: str) -> dict:
    """{view: {frame, measured}} as .npy files at the render size: the frame (sRGB 0..1) and the
    measured pixels (see the module doc)."""
    from PIL import Image

    from artisan3d.forkable.shared import cross_view_ref as cvr
    has_masks = {r["instance_id"] for r in rows if r.get("masks")}
    rasters = _unit_rasters(poses)
    names = next(rasters)
    out = {}
    for v, unit, planar in rasters:
        p = poses[v]
        w, h = int(p["width"]), int(p["height"])
        frame = np.asarray(Image.open(p["rgb_path"]).convert("RGB").resize((w, h), Image.LANCZOS), np.float32) / 255.0
        d_in = np.full((h, w), np.nan, np.float32)
        if p.get("depth_path") and os.path.exists(p["depth_path"]):
            d_in = np.asarray(Image.fromarray(cvr.load_depth(p["depth_path"])).resize((w, h), Image.NEAREST), np.float32)
        masks = {}
        for r in rows:
            for x in r.get("masks") or []:
                if int(x.get("view_idx", -1)) == v and os.path.exists(x.get("mask_path", "")):
                    m = Image.fromarray(cvr.load_mask(x["mask_path"]).astype(np.uint8)).resize((w, h), Image.NEAREST)
                    masks[r["instance_id"]] = masks.get(r["instance_id"], False) | (np.asarray(m) > 0)
        anyobj = np.any(list(masks.values()), 0) if masks else np.zeros((h, w), bool)
        seg = np.zeros((h, w), bool)
        for k, name in enumerate(names):
            sel = unit == k
            if name in emitting or not sel.any():
                continue
            if name in masks or name in has_masks:          # an object: inside its own mask in this view
                seg |= sel & masks.get(name, np.zeros((h, w), bool))
            elif any(r["instance_id"] == name for r in rows):
                seg |= sel                                  # an object with no masks recorded at all
            else:
                seg |= sel & ~anyobj                        # a room part: in no object's mask
        ok = seg & np.isfinite(d_in) & (d_in > 0) & (np.abs(planar - d_in) <= tol_m)
        out[v] = {"frame": os.path.join(work, f"frame_{v:03d}.npy"), "measured": os.path.join(work, f"measured_{v:03d}.npy")}
        np.save(out[v]["frame"], frame)
        np.save(out[v]["measured"], ok)
    return out


def estimate(views=None, steps: int = 50, n_views: int = 1, scale: float = 1.0, normalize: float = 0.5,
             gamma: float = 2.2, spp: int = 16, width: int = 512, tol_m: float = 0.05, seed: int = 0,
             out: str = "", work_dir: str = "", timeout_s: float | None = None) -> dict:
    """Estimate the map and write it to `out` (default lighting/env.exr). lighting.json is not
    touched: the caller records the map (`lighting.set_hdri`).

    Returns {hdri_path, steps, views, n_views, view_pixels, dropped_views, rmse {view: masked RMSE,
    sRGB 0..1}, rmse_mean, radiance_max, radiance_mean, finite, shape, n_emitters, sun_fixed,
    peak_gpu_bytes, picture, preview, seconds} or {error}.
    """
    t0 = time.time()
    if not (scale > 0 and 0 < normalize <= 1 and gamma > 0):
        return {"error": f"scale > 0, 0 < normalize <= 1 and gamma > 0 are required "
                         f"(got scale={scale}, normalize={normalize}, gamma={gamma})"}
    if int(steps) < 1 or int(n_views) < 1:
        return {"error": f"steps and n_views must be >= 1 (got {steps}, {n_views})"}
    ckpt = os.path.join(DPI_ROOT, "models", "outdoor.pt")
    if not os.path.exists(ckpt):
        return {"error": f"the DPI checkpoint is missing: {ckpt}"}
    if not os.path.exists(run.path("room")):
        return {"error": f"no room yet ({run.path('room')})"}
    if not run.openings():
        return {"error": "the room has no opening (background/openings.json): no outside is seen, "
                         "there is no environment to estimate"}
    poses = run.views()
    cand = list(range(len(poses))) if not views else [int(v) for v in views]
    bad = [v for v in cand if not (0 <= v < len(poses)) or not os.path.exists(poses[v].get("rgb_path") or "")]
    if bad:
        return {"error": f"views {bad} are not input views with a frame (there are {len(poses)})"}

    out = os.path.abspath(out or env_path())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    work = os.path.abspath(work_dir or os.path.join(os.path.dirname(out), "dpi_work"))
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    light = ms.lighting()
    env = dict(light.get("env") or {})
    placeholder = os.path.join(work, "placeholder.exr")
    # the scene's sky: a placeholder map (DPI writes its texels), intensity 1, rotation 0
    scene_light = {**light, "hdri_path": placeholder, "env": {**env, "intensity_scale": 1.0, "rotation_deg": 0.0}}
    shapes = ms.shapes(os.path.join(work, "meshes"))
    rposes = {v: _render_pose(poses[v], width) for v in cand}
    emitting = {s["unit"] for s in shapes if s.get("emit") and float(s["emit"].get("emission_scale") or 0) > 0}
    inputs = _view_inputs(rposes, run.instances(), emitting, float(tol_m), work)
    sun = env.get("sun") if isinstance(env.get("sun"), dict) else {}
    kw = {"run_dir": run.run_dir(), "dpi_root": DPI_ROOT, "shapes": shapes, "light": scene_light,
          "placeholder": placeholder, "poses": {str(v): rposes[v] for v in cand},
          "inputs": {str(v): inputs[v] for v in cand}, "steps": int(steps),
          "n_views": int(n_views), "scale": float(scale), "normalize": float(normalize), "gamma": float(gamma),
          "spp": int(spp), "seed": int(seed), "out": out, "work": work}
    timeout_s = timeout_s or max(3600.0, 20.0 * int(steps) * int(n_views))
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
            res = ex.submit(_worker, kw).result(timeout=timeout_s)
    finally:
        if not work_dir:
            shutil.rmtree(work, ignore_errors=True)
    if "error" in res:
        return res
    return {"hdri_path": out, **res,
            "n_emitters": len(emitting),
            "sun_fixed": bool(sun.get("direction") is not None and sun.get("irradiance") is not None),
            "seconds": round(time.time() - t0, 1)}


def _worker(kw: dict) -> dict:
    """Spawned: build the scene, run the posterior sampling, write the map, read its error."""
    import sys
    import traceback
    try:
        os.environ["OUTPUT_DIR"] = kw["run_dir"]
        import drjit as dr
        import mitsuba as mi
        mi.set_variant("cuda_ad_rgb")
        import random

        import torch
        import yaml
        from PIL import Image

        sys.path.insert(0, kw["dpi_root"])
        from dpi.conditioning import get_conditioning_method
        from dpi.gaussian_diffusion import create_sampler
        from dpi.measurements import RaytracingOperator, get_noise
        from guided_diffusion.unet import create_model
        from util.img_utils import to_output

        random.seed(kw["seed"])
        torch.manual_seed(kw["seed"])
        dev = torch.device("cuda")
        mi.Bitmap(np.full((SIZE, SIZE, 3), 0.5, np.float32)).write(kw["placeholder"])
        scene = mi.load_dict(ms.scene_dict(mi, kw["shapes"], kw["light"], integrator="prb", hide_emitters=True),
                             optimize=False)
        params = mi.traverse(scene)
        if "sky.data" not in params:
            return {"error": "the Mitsuba scene has no environment map to estimate (sky.data)"}
        views = sorted(int(v) for v in kw["poses"])
        sensors = {v: ms.sensor(mi, kw["poses"][str(v)], kw["spp"]) for v in views}
        measured = {v: np.load(kw["inputs"][str(v)]["measured"]) for v in views}
        view_pixels = {v: int(m.sum()) for v, m in measured.items()}
        used = [v for v in views if view_pixels[v] >= MIN_VIEW_PIXELS]
        dropped = [v for v in views if v not in used]
        if not used:
            return {"error": f"no view has {MIN_VIEW_PIXELS} measured pixels (depth and segmentation agreeing, "
                             f"no light source): {view_pixels}", "view_pixels": view_pixels}
        frames = [torch.from_numpy(np.load(kw["inputs"][str(v)]["frame"])) for v in used]
        masks = [torch.from_numpy(measured[v].astype(np.float32)) for v in used]
        cams = [sensors[v] for v in used]

        def encode(img):
            x = dr.clip(img, 0.0, 1.0)
            return dr.select(x <= 0.0031308, 12.92 * x, 1.055 * dr.power(dr.maximum(x, 1e-6), 1.0 / 2.4) - 0.055)

        class RunOperator(RaytracingOperator):
            """DPI's ray-tracing operator over this run's scene: the views' own sensors, the sky
            texels written padded (`pad_wrap`), the render sRGB-encoded as the frames are."""

            def __init__(self):  # noqa: D107 — the parent's __init__ reads XML files; this one is given the scene
                self.device, self.ldr, self.scene, self.params = dev, True, scene, params
                self.n_images, self.rgb_images, self.masks = len(cams), frames, masks
                self.gamma, self.scale, self.normal = kw["gamma"], kw["scale"], kw["normalize"]
                self.loss_fn = torch.nn.MSELoss()
                self.calls = 0

            def render_view(self, envmap, cam_idx, spp=None):
                self.calls += 1
                img = self._render(pad_wrap(envmap.float()).contiguous(), cam_idx, self.calls)
                return self.rgb_images[cam_idx].to(self.device), img

            @dr.wrap_ad(source="torch", target="drjit")
            def _render(self, envmap, cam_idx, seed):
                self.params["sky.data"] = envmap
                self.params.update()
                return encode(mi.render(self.scene, self.params, sensor=cams[cam_idx], spp=kw["spp"], seed=seed))

        dpi_root = kw["dpi_root"]
        model_config = yaml.safe_load(open(os.path.join(dpi_root, "configs", "model_config_outdoor.yaml")))
        model_config["model_path"] = os.path.join(dpi_root, model_config["model_path"])
        model = create_model(**model_config).to(dev).eval()
        diffusion_config = yaml.safe_load(open(os.path.join(dpi_root, "configs", "diffusion_config.yaml")))
        # the trained 1000-step schedule, sampled at `steps` evenly spaced DDIM steps
        diffusion_config.update(sampler="ddim", rescale_timesteps=True, timestep_respacing=kw["steps"])
        sampler = create_sampler(**diffusion_config)
        operator = RunOperator()
        cond = get_conditioning_method("rt-ps+", operator, get_noise(name="gaussian", sigma=0.05),
                                       scales=[1.0, 0.2], scale_method="linear", use_log=False,
                                       n_views=kw["n_views"])
        x0 = torch.randn((1, 3, SIZE, SIZE), device=dev)
        sample = sampler.p_sample_loop(model=model, x_start=x0, measurement=operator.forward_gt(),
                                       measurement_cond_fn=cond.conditioning, record=False, save_root=kw["work"])
        x = to_output((sample + 1.0) / 2)                       # (H, W, 3) in [0, 1]
        env = np.ascontiguousarray(radiance(x, kw["scale"], kw["normalize"], kw["gamma"]), np.float32)
        peak = int(torch.cuda.max_memory_allocated())
        del model, sampler, cond
        torch.cuda.empty_cache()

        tmp = kw["out"] + ".tmp.exr"
        mi.Bitmap(env).write(tmp)
        os.replace(tmp, kw["out"])

        # the reported error and the picture: the map as written (its texels as Mitsuba holds the file,
        # `pad_wrap`), forward path tracing in the same scene (a second scene would be a second OptiX
        # pipeline), denoised as the texture fit reads its error
        params["sky.data"] = mi.TensorXf(pad_wrap(env))
        params.update()
        path = mi.load_dict({"type": "path", "max_depth": ms.MAX_DEPTH, "hide_emitters": True})
        rmse, rows = {}, []
        for v in used:
            img = np.nan_to_num(np.asarray(mi.render(scene, sensor=sensors[v], spp=EVAL_SPP, seed=1, integrator=path),
                                           np.float32))[..., :3]
            img, _ = ms.denoise(mi, img, scene, sensors[v])
            enc = ms.linear_to_srgb(img).astype(np.float32)
            fr = np.load(kw["inputs"][str(v)]["frame"])
            m = measured[v]
            rmse[str(v)] = round(float(np.sqrt(np.mean((enc[m] - fr[m]) ** 2))), 4)
            over = fr.copy()
            over[~m] *= 0.3
            rows.append(np.concatenate([fr, enc, over], 1))
        h = min(r.shape[0] for r in rows)
        sheet = np.concatenate([np.asarray(Image.fromarray((r * 255).astype(np.uint8)).resize(
            (int(r.shape[1] * h / r.shape[0]), h))) for r in rows], 0)
        picture = os.path.join(os.path.dirname(kw["out"]), "env_views.png")
        Image.fromarray(sheet).save(picture)
        preview = os.path.join(os.path.dirname(kw["out"]), "env_preview.png")
        Image.fromarray((ms.linear_to_srgb(env / max(float(env.max()), 1e-6)) * 255).astype(np.uint8)).save(preview)
        return {"steps": kw["steps"], "views": used, "dropped_views": dropped, "n_views": kw["n_views"],
                "view_pixels": {str(v): view_pixels[v] for v in views}, "rmse": rmse,
                "rmse_mean": round(float(np.mean(list(rmse.values()))), 4),
                "radiance_max": round(float(env.max()), 4), "radiance_mean": round(float(env.mean()), 4),
                "finite": bool(np.isfinite(env).all()), "shape": list(env.shape), "peak_gpu_bytes": peak,
                "picture": picture, "preview": preview}
    except Exception as e:  # noqa: BLE001 — a crash comes back as data
        return {"error": f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"}
