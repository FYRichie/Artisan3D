"""`fill_surface_reference`: complete a room part from its observed reference — keep the texels a
camera saw, generate the rest with FLUX.1-Fill-dev.

    fill_surface_reference.py --part wall_3 --prompt "..." [--channel-prompts '{"roughness": "..."}']
                              [--seed 0] [--match-level] [--erode-px 15] [--region <UV mask png>]

One Flux pass per channel (albedo, roughness, metallic), each on that channel's reference map with
--prompt (or the channel's own prompt from --channel-prompts). The paint region is every texel not
in coverage.png plus a border of --erode-px texels (at the resolution Flux sees, FLUX_FILL_RES on the
long side) of the covered ones, so the model continues from inside the seen set; small holes in the
seen set (under 100 texels) are closed by a blur of their neighbours instead. Every other texel is
the reference, exactly. --match-level moves the generated texels' level and contrast (CIELAB per
channel for albedo, value for the others) to the kept texels'. The normal is the albedo's relief
(`forkable/texture/relief.py`; fork it and run the fork afterwards for another reading).

--region: re-fill only the texels of a UV mask png on the atlas (a `select_region` region): inside
it the seen texels are the reference and the rest is generated again; every texel outside it stays
exactly as the maps on disk hold it. Needs a completed part.

A Flux pass is not reproducible, so every fill keeps a copy of the maps it wrote, with its prompts,
seed and paint mask, under texture/<part>/fills/NNN/ (fill.json, paint.png); to go back to one,
`fill_region.py --unit <part> --region all --source maps --params '{"dir": "<that fill dir>"}'`. About 5 minutes on the GPU with 32 GB free (the model loads each
call), several times longer layer by layer on a card with less.
Prints JSON: {part, maps, fill_dir, seen_fraction, generated_fraction (of the part, or of the
region), erode_texels, flux_size, seed, prompts, level_shift, normal_tilt_deg, seconds} or {error}.
The maps on disk are unchanged on an error. Run `prepare_surface` first.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from artisan3d.lib import run, surface, texture  # noqa: E402

FLUX_FILL_MODEL = "black-forest-labs/FLUX.1-Fill-dev"
FLUX_FILL_STEPS = int(os.environ.get("FLUX_FILL_STEPS", "30"))
FLUX_FILL_GUIDANCE = float(os.environ.get("FLUX_FILL_GUIDANCE", "30.0"))
FLUX_FILL_RES = int(os.environ.get("FLUX_FILL_RES", "1024"))
FLUX_MODEL_OFFLOAD_GB = 32        # free GPU memory below which the pipeline is offloaded layer by layer
SMALL_HOLE_PX = 100
CH = ("albedo", "roughness", "metallic")

_pipe = None


# ── FLUX.1-Fill ──────────────────────────────────────────────────────────────────────────────

def flux_available() -> str:
    """"" when the weights are in the local HuggingFace cache, else why not."""
    import importlib.util
    if importlib.util.find_spec("diffusers") is None:
        return "diffusers is not installed in this environment"
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(FLUX_FILL_MODEL, local_files_only=True, allow_patterns=["model_index.json"])
    except Exception:  # noqa: BLE001 — any miss means "not provisioned here"
        return (f"the {FLUX_FILL_MODEL} weights are not in the local HuggingFace cache "
                f"(`hf download {FLUX_FILL_MODEL}`, ~24 GB, after accepting its licence)")
    return ""


def _preload_cudnn() -> None:
    """WHY: diffusers' LoRA loader imports a torch path that dlopens libcudnn, which ships inside the
    nvidia-cudnn-cu12 wheel, off the loader's search path ("libcudnn_graph.so.9: cannot open shared
    object file"). LD_LIBRARY_PATH is read once at exec, so each library is dlopened by absolute path
    with RTLD_GLOBAL; repeated because they depend on each other in an undeclared order."""
    import ctypes
    import importlib.util
    if importlib.util.find_spec("nvidia.cudnn") is None:
        return
    import nvidia.cudnn
    lib = os.path.join(list(nvidia.cudnn.__path__)[0], "lib")
    pending = [n for n in ("libcudnn_graph.so.9", "libcudnn_engines_precompiled.so.9",
                           "libcudnn_engines_runtime_compiled.so.9", "libcudnn_heuristic.so.9",
                           "libcudnn_ops.so.9", "libcudnn_adv.so.9", "libcudnn_cnn.so.9", "libcudnn.so.9")
               if os.path.exists(os.path.join(lib, n))]
    for _ in range(3):
        still = []
        for n in pending:
            try:
                ctypes.CDLL(os.path.join(lib, n), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                still.append(n)
        pending = still


def flux_fill(image: Image.Image, mask: Image.Image, prompt: str, seed: int) -> Image.Image:
    """Inpaint the WHITE of `mask` in `image` (both multiples of 16 on each side)."""
    global _pipe
    import torch
    if _pipe is None:
        _preload_cudnn()
        from diffusers import FluxFillPipeline
        _pipe = FluxFillPipeline.from_pretrained(FLUX_FILL_MODEL, torch_dtype=torch.bfloat16)
        # WHY: the transformer alone is ~24 GB in bf16: offloaded per sub-model, or layer by layer
        # (several times slower) when the card has less than that free (it is shared).
        if torch.cuda.mem_get_info()[0] > FLUX_MODEL_OFFLOAD_GB * (1 << 30):
            _pipe.enable_model_cpu_offload()
        else:
            _pipe.enable_sequential_cpu_offload()
    out = _pipe(prompt=prompt, image=image, mask_image=mask, height=image.height, width=image.width,
                num_inference_steps=FLUX_FILL_STEPS, guidance_scale=FLUX_FILL_GUIDANCE,
                max_sequence_length=512, generator=torch.Generator("cpu").manual_seed(int(seed)))
    return out.images[0]


# ── the paint mask and the level match ───────────────────────────────────────────────────────

def paint_mask(seen: np.ndarray, erode: int):
    """(paint, blur_fill): what the model paints (the unseen texels, less the small holes, plus an
    `erode`-texel border of the seen set) and the small holes closed by blur instead."""
    import cv2
    seen = seen.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - seen, connectivity=8)
    small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < SMALL_HOLE_PX)
    blur_fill = np.isin(labels, small[small > 0])
    closed = (seen.astype(bool) | blur_fill).astype(np.uint8)
    kept = cv2.erode(closed, np.ones((erode, erode), np.uint8)) > 0 if erode > 1 else closed > 0
    return ~kept, blur_fill


def close_small_holes(img: np.ndarray, seen: np.ndarray, holes: np.ndarray, k: int = 15) -> np.ndarray:
    """Fill `holes` with the mask-aware box blur of the seen texels, blur(img*m) / blur(m)."""
    import cv2
    a, m, out = img.astype(np.float32), seen.astype(np.float32), img.copy()
    den = cv2.blur(m, (k, k)).clip(1.0 / (k * k), None)
    for c in range(1 if a.ndim == 2 else a.shape[-1]):
        ch = a if a.ndim == 2 else a[..., c]
        val = np.clip(cv2.blur(ch * m, (k, k)) / den, 0, 255).astype(np.uint8)[holes]
        if a.ndim == 2:
            out[holes] = val
        else:
            out[..., c][holes] = val
    return out


def match_level(values: np.ndarray, gen: np.ndarray, keep: np.ndarray, max_gain: float = 2.0):
    """Move the generated texels' mean and spread per channel (CIELAB for RGB) to the kept texels'.
    The spread's gain is clamped to [1/max_gain, max_gain]. Returns (values, [{shift, gain}])."""
    import cv2
    gen = gen & ~keep
    if not gen.any() or keep.sum() < 16:
        return values, []
    rgb = values.ndim == 3
    x = cv2.cvtColor(values, cv2.COLOR_RGB2LAB).astype(np.float32) if rgb else values.astype(np.float32)[..., None]
    report = []
    for c in range(x.shape[-1]):
        k, g = x[..., c][keep], x[..., c][gen]
        gain = float(np.clip(k.std() / max(g.std(), 1e-3), 1.0 / max_gain, max_gain))
        x[..., c][gen] = (g - g.mean()) * gain + k.mean()
        report.append({"shift": round(float(k.mean() - g.mean()), 2), "gain": round(gain, 3)})
    x = np.clip(x, 0, 255).astype(np.uint8)
    moved = cv2.cvtColor(x, cv2.COLOR_LAB2RGB) if rgb else x[..., 0]
    out = values.copy()
    out[gen] = moved[gen]                 # the kept texels stay their bytes (Lab round trips are lossy)
    return out, report


# ── the tool ─────────────────────────────────────────────────────────────────────────────────

def _fit16(w: int, h: int) -> tuple:
    s = min(1.0, FLUX_FILL_RES / max(w, h))
    return max(16, int(round(w * s / 16)) * 16), max(16, int(round(h * s / 16)) * 16)


def fill_surface_reference(part: str, prompt: str, channel_prompts: str = "", seed: int = 0,
                           level: bool = False, erode_px: int = 15, region: str = "") -> dict:
    from artisan3d.forkable.texture import relief
    t0 = time.time()
    try:
        if texture.kind(part) != "surface":
            return {"error": f"{part} is an object; this tool completes room parts"}
    except KeyError as e:
        return {"error": str(e)}
    if not prompt.strip():
        return {"error": "--prompt is empty: say what the model should paint (the material, its "
                         "pattern, its scale and orientation, what to avoid)"}
    try:
        per = json.loads(channel_prompts) if channel_prompts.strip() else {}
    except ValueError as e:
        return {"error": f"--channel-prompts is not JSON: {e}"}
    if not isinstance(per, dict) or set(per) - set(CH):
        return {"error": "--channel-prompts is a JSON object keyed by albedo / roughness / metallic"}
    prompts = {c: str(per.get(c) or prompt).strip() for c in CH}
    ref, rec = surface.reference(part), surface.record(part)
    if not ref:
        return {"error": f"{part} has no observed reference: run prepare_surface --part {part}"}
    built = run.read_json(os.path.join(texture.unit_dir(part), texture.BUILT_ON), {}) or {}
    if built.get("mesh_sig") != run.file_sig(texture.source_path(part)):
        return {"error": f"room.obj changed after {part}'s atlas was made: run prepare_surface --part {part}"}
    cov = surface.load_mask(surface.obs_path(part, "coverage.png"))
    on = surface.load_mask(surface.obs_path(part, "on.png"))
    H, W = cov.shape
    if not cov.any():
        return {"error": f"no texel of {part} is covered, so there is nothing to continue from"}
    chans = {c: np.asarray(Image.open(surface.obs_path(part, f"reference_{c}.png")).convert(
        "RGB" if c == "albedo" else "L")) for c in CH}
    reg = None
    if region:
        if not os.path.isfile(region):
            return {"error": f"no region png at {region}"}
        reg = surface.load_mask(region, (H, W))
        cur = texture.read_maps(part)
        if any(m not in cur for m in texture.MAPS["surface"]):
            return {"error": f"{part} has no complete map set yet: fill it whole before a region"}
        if not (reg & cov).any():
            return {"error": "no camera saw any texel of that region, so there is nothing of its "
                             "material to continue from"}
        cur = {c: (np.asarray(Image.fromarray((v * 255 + 0.5).astype(np.uint8)).resize((W, H)))) for c, v in cur.items()}
        chans = {c: np.where((reg[..., None] if c == "albedo" else reg), chans[c], cur[c]) for c in CH}
    flux_why = flux_available()
    if flux_why:
        return {"error": f"the generative fill cannot run here: {flux_why}"}

    seen = cov if reg is None else cov & reg
    fw, fh = _fit16(W, H)
    erode = int(round(max(0, erode_px) * max(W, H) / max(fw, fh)))
    paint, holes = paint_mask(seen, erode)
    if reg is not None:
        paint &= reg
    keep = seen & ~paint
    mask_img = Image.fromarray(paint.astype(np.uint8) * 255).resize((fw, fh), Image.NEAREST)
    filled, shift = {}, {}
    for c in CH:
        arr = close_small_holes(chans[c], seen, holes & ~paint & (True if reg is None else reg))
        if paint.any():
            img = arr.copy()
            img[paint] = 0                                   # the unseen texels go to the model black
            rgb = img if img.ndim == 3 else np.repeat(img[..., None], 3, -1)
            try:
                out = flux_fill(Image.fromarray(rgb).resize((fw, fh), Image.BILINEAR), mask_img, prompts[c], seed)
            except Exception as e:  # noqa: BLE001
                return {"error": f"the Flux fill failed on {c}: {type(e).__name__}: {str(e)[:300]}. "
                                 f"The maps on disk are unchanged."}
            got = np.asarray(out.convert("RGB").resize((W, H), Image.BILINEAR))
            arr[paint] = (got if arr.ndim == 3 else got.mean(-1).astype(np.uint8))[paint]
            if level:
                arr, shift[c] = match_level(arr, paint, keep)
        filled[c] = arr

    where = on if reg is None else on & reg
    normal = relief.normal_from_albedo(filled["albedo"], where, rec["px_per_m"])
    if reg is not None:
        normal = np.where(reg[..., None], normal, cur["normal"])
    maps = texture.write_maps(part, {**filled, "normal": normal})

    fills = os.path.join(texture.unit_dir(part), "fills")
    os.makedirs(fills, exist_ok=True)
    fill_dir = os.path.join(fills, f"{len([d for d in os.listdir(fills) if d.isdigit()]):03d}")
    os.makedirs(fill_dir)
    for name, p in maps.items():
        Image.open(p).save(os.path.join(fill_dir, f"{name}.png"))
    surface.save_mask(os.path.join(fill_dir, "paint.png"), paint)
    base = where if reg is None else reg
    n = max(int(base.sum()), 1)
    res = {"part": part, "maps": maps, "fill_dir": fill_dir,
           "seen_fraction": round(float((seen & base).sum()) / n, 4),
           "generated_fraction": round(float((paint & base).sum()) / n, 4),
           "erode_texels": erode, "flux_size": [fw, fh], "seed": int(seed), "prompts": prompts,
           "region": os.path.abspath(region) if region else None, "level_shift": shift,
           "normal_tilt_deg": relief.mean_tilt_deg(normal, where)}
    run.write_json(os.path.join(fill_dir, "fill.json"), res)
    return {**res, "seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", required=True, help="the room part id")
    ap.add_argument("--prompt", required=True, help="what the model paints, in your words, every channel")
    ap.add_argument("--channel-prompts", default="", help='{"roughness": "...", "metallic": "..."}')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--match-level", action="store_true", help="generated texels to the kept texels' level")
    ap.add_argument("--erode-px", type=int, default=15, help="border of seen texels repainted, at Flux's size")
    ap.add_argument("--region", default="", help="a UV mask png on the atlas: re-fill only it")
    a = ap.parse_args()
    print(json.dumps(fill_surface_reference(a.part, a.prompt, a.channel_prompts, a.seed, a.match_level,
                                            a.erode_px, a.region)))


if __name__ == "__main__":
    main()
