"""The photometric reading: every input view rendered from the run as it is on disk (Cycles on
the GPU, 64 samples, denoised; in a Blender of its own, `render_views.py`) and compared with its
photograph (`compare.py`): PSNR, SSIM, LPIPS.

    measure(out_dir) -> {measured, views: {view_NNN: {rgb: {...}}}, n_views, seconds}

Keeps each view's render and difference image under out_dir/view_NNN/.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.realpath(__file__))
BLENDER = os.environ.get("BLENDER_BIN") or os.path.expanduser("~/blender-5.1.0-linux-x64/blender")
SAMPLES = 64


def _render(out_dir: str) -> dict:
    p = subprocess.run([BLENDER, "-b", "--factory-startup", "--python", os.path.join(HERE, "render_views.py"),
                        "--", os.environ["OUTPUT_DIR"], out_dir, "rgb", str(SAMPLES)],
                       capture_output=True, text=True, timeout=3000)
    line = next((l for l in p.stdout.splitlines() if l.startswith("RENDERED ")), "")
    if not line:
        raise RuntimeError(f"the render did not finish (exit {p.returncode}): {(p.stderr or p.stdout)[-800:]}")
    return json.loads(line[len("RENDERED "):])


def measure(out_dir: str) -> dict:
    from artisan3d.forkable.shared import compare
    t0 = time.time()
    views = {}
    for cam, paths in sorted(_render(out_dir).items()):
        r = compare.run({"render": paths["rgb"], "view": int(cam.split("_")[-1]), "kind": "rgb",
                         "out_dir": os.path.join(out_dir, cam)})
        views[cam] = {"rgb": {k: x for k, x in r.items() if k not in ("kind", "view")} | {"render": paths["rgb"]}}
    return {"measured": True, "views": views, "n_views": len(views), "seconds": round(time.time() - t0, 1)}
