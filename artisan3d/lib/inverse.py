"""Inverse rendering of the run's frames, once, in run preparation: MVInverse estimates per-frame
albedo, roughness and metallic from the posed multi-view set (cross-view consistent; the three
channels come from one forward pass), with the baked shading explained away. The texture stage
reads them as the reflectance reference.

    run(frames) -> {frames, estimated_now, cached, channels, batches}

One cache keyed by frame: <run>/texture/_inverse_rendering/<frame>_<channel>.png
and index.json {frame path: {channel: map path}}. Frames already cached are skipped.

MVInverse takes frames of one resolution divisible by 14 (longest side <= 1024); each estimate is
resized back to its frame. One forward holds every view of its batch on the card, so the batch is
sized from the memory free once the weights are resident (GB_PER_VIEW: ~100 views on a 48 GB
card); a batch that still runs out of memory is halved and retried.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MVINVERSE_ROOT = os.path.join(_REPO, "third_party", "mvinverse")
MVINVERSE_CKPT = os.path.join(_REPO, "checkpoints", "mvinverse")
GB_PER_VIEW = float(os.getenv("INVERSE_RENDER_GB_PER_VIEW", "0.45"))
CHANNELS = ("albedo", "roughness", "metallic")
CACHE = "_inverse_rendering"

_model = None


def cache_dir(run_dir: str) -> str:
    d = os.path.join(run_dir, "texture", CACHE)
    os.makedirs(d, exist_ok=True)
    return d


def cached(run_dir: str) -> dict:
    try:
        with open(os.path.join(cache_dir(run_dir), "index.json")) as f:
            index = json.load(f)
    except (OSError, ValueError):
        return {}
    return {fr: m for fr, m in index.items()
            if isinstance(m, dict) and m.get("albedo") and os.path.exists(m["albedo"])}


def _load():
    global _model
    if _model is None:
        import torch  # noqa: F401
        if MVINVERSE_ROOT not in sys.path:
            sys.path.append(MVINVERSE_ROOT)
        from mvinverse.models.mvinverse import MVInverse
        _model = MVInverse.from_pretrained(MVINVERSE_CKPT).to("cuda").eval()
    return _model


def _estimate(frames: list, out_dir: str) -> list:
    import torch
    from PIL import Image
    model = _load()
    sizes = [Image.open(f).size for f in frames]
    w0, h0 = sizes[0]
    s = min(1.0, 1024.0 / max(w0, h0))
    tw, th = max(14, int(w0 * s) // 14 * 14), max(14, int(h0 * s) // 14 * 14)
    x = torch.stack([torch.from_numpy(np.asarray(Image.open(f).convert("RGB").resize((tw, th)),
                                                 np.float32) / 255.0).permute(2, 0, 1) for f in frames]).cuda()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        pred = model(x[None])                      # every head, one pass: [N, H, W, C] each, in [0, 1]
    out = []
    for i, f in enumerate(frames):
        maps = {}
        for c in CHANNELS:
            if c not in pred:
                continue
            a = (pred[c][0][i].clamp(0, 1).float().cpu().numpy() * 255.0).astype(np.uint8)
            a = a[..., 0] if a.ndim == 3 and a.shape[-1] == 1 else a
            dst = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(f))[0]}_{c}.png")
            Image.fromarray(a).resize(sizes[i]).save(dst)
            maps[c] = dst
        out.append(maps)
    del x, pred
    torch.cuda.empty_cache()
    return out


def _batch(frames: list, out_dir: str, ran: list) -> list:
    import torch
    try:
        got = _estimate(frames, out_dir)
        ran.append(len(frames))
        return got
    except torch.cuda.OutOfMemoryError:
        if len(frames) == 1:
            raise
        torch.cuda.empty_cache()
        h = len(frames) // 2
        return _batch(frames[:h], out_dir, ran) + _batch(frames[h:], out_dir, ran)


def run(frames: list, run_dir: str) -> dict:
    """Estimate every frame not yet cached; returns what ran."""
    import torch
    have = cached(run_dir)
    missing = [f for f in frames if f not in have]
    ran: list = []
    if missing:
        _load()
        free = int(torch.cuda.mem_get_info()[0])
        size = max(1, min(len(missing), int(free // (GB_PER_VIEW * (1 << 30)))))
        n_b = math.ceil(len(missing) / size)
        per = math.ceil(len(missing) / n_b)                  # even batches
        out_dir = cache_dir(run_dir)
        est = []
        for k in range(0, len(missing), per):
            est += _batch(missing[k:k + per], out_dir, ran)
        index = {**cached(run_dir), **dict(zip(missing, est))}
        tmp = os.path.join(out_dir, "index.json.tmp")
        with open(tmp, "w") as f:
            json.dump(index, f, indent=1)
        os.replace(tmp, os.path.join(out_dir, "index.json"))
    got = cached(run_dir)
    return {"frames": len(frames), "estimated_now": len(missing), "cached": len(got),
            "channels": [c for c in CHANNELS if got and all(c in m for m in got.values())],
            "batches": ran}
