"""Prepare a run before Claude Code starts: <output_dir>/input.json (frames, camera poses, request,
enabled stages), the held-out views, and the inverse rendering of every frame (MVInverse).

    python artisan3d/prepare_run.py [config.yaml]

Every setting comes from the config file (`artisan3d/config.py`; default `config.yaml` at the repo
root). The input is a folder of images alone (`<data_root>/<scene>/`): pose and depth are
estimated by VGGT-Omega and scaled by MoGe-2. `frames` names the source frames the run
reconstructs from (default all) and `heldout` the ones held out; no other frame is read. With an
input.json already on disk, only the enabled stages (`skip_stages`) are recorded again.

The held-out views and their record go to `heldout_dir`, outside the session's read list, and
nothing under the run's directory names them. The enabled stages are recorded in input.json
(`enabled_stages`), where the hooks and the planner read them.

Inverse rendering runs on every kept frame (GPU, about a minute for 10-100 frames) into
texture/_inverse_rendering/.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from artisan3d import config  # noqa: E402


def _readable_root_of(path: str, run_dir: str) -> str:
    from artisan3d.tools.shared import sandbox

    real = os.path.realpath(path)
    for r in [run_dir] + sandbox.readable_roots({**os.environ, "OUTPUT_DIR": run_dir}):
        root = os.path.realpath(r)
        if real == root or real.startswith(root.rstrip(os.sep) + os.sep):
            return r
    return ""


def _write(path: str, state: dict) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, path)


def main() -> None:
    try:
        cfg = config.load(sys.argv[1] if len(sys.argv) > 1 else "")
    except (OSError, ValueError) as e:
        sys.exit(f"prepare_run: {e}")
    out = cfg["output_dir"]
    os.environ["OUTPUT_DIR"] = out
    enabled = [s for s in config.STAGES if s not in cfg["skip_stages"]]
    path = os.path.join(out, "input.json")
    if os.path.exists(path):
        with open(path) as f:
            state = json.load(f)
        state["request"] = config.REQUEST
        state["enabled_stages"] = enabled
        _write(path, state)
        print(f"Read {path}: {len(state.get('frames') or [])} frame(s); stages {', '.join(enabled)}.")
        return
    inside = _readable_root_of(cfg["data_root"], out)
    if inside:
        sys.exit(f"prepare_run: the dataset {os.path.realpath(cfg['data_root'])} is inside the session's read "
                 f"list ({inside}); keep it outside the repo and the run's directory.")
    held = cfg["heldout"]
    store = cfg["heldout_dir"]
    if held:
        inside = _readable_root_of(store, out)
        if inside:
            sys.exit(f"prepare_run: the held-out store {os.path.realpath(store)} is inside the session's read "
                     f"list ({inside}); set `heldout_dir` outside it.")
    os.makedirs(out, exist_ok=True)

    from artisan3d.lib.datasets.ldr import discover_frame_indices, load_ldr_scene

    idxs = cfg["frames"] or [i for i in discover_frame_indices(cfg["data_root"], cfg["scene"])
                             if i not in set(held)]
    if held:
        os.makedirs(store, exist_ok=True)
        _write(os.path.join(store, "heldout_views.json"),
               {"data_root": cfg["data_root"], "scene": cfg["scene"],
                "kept_source_indices": idxs, "heldout_source_indices": held})
    frames, poses = load_ldr_scene(cfg["data_root"], cfg["scene"], idxs, held,
                                   output_dir=os.path.join(out, "input_prep"),
                                   heldout_dir=os.path.join(store, "prep") if held else "")
    state = {"request": config.REQUEST, "enabled_stages": enabled, "frames": frames, "camera_poses": poses}
    _write(path, state)
    print(f"Wrote {path}: {len(frames)} frame(s); {len(held)} held out; stages {', '.join(enabled)}.")

    from artisan3d.lib import inverse
    r = inverse.run(frames, out)
    print(f"Inverse rendering (MVInverse): {r['estimated_now']} estimated now, {r['cached']} cached, "
          f"channels {r['channels']}, batches {r['batches']}.")


if __name__ == "__main__":
    main()
