"""Render every input camera of a run, in a Blender of the reading's own (not the agent's MCP one):

    blender -b --factory-startup --python render_views.py -- <run_dir> <out_dir> <passes> <samples>

passes: comma-separated, of rgb, depth, normal. Writes <out_dir>/view_NNN/{rgb.png, depth.npy,
normal.npy} in the input's conventions (`forkable/shared/render_passes.py`) and prints one line
`RENDERED <json {view_NNN: {pass: path}}>`.
"""
import json
import os
import sys

argv = sys.argv[sys.argv.index("--") + 1:]
run_dir, out_dir, passes, samples = argv[0], argv[1], tuple(argv[2].split(",")), int(argv[3])
# Blender's Python ignores PYTHONPATH, which carries the import root under the read allow-list.
sys.path[:0] = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p not in sys.path]
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))))

import bpy  # noqa: E402

from artisan3d.forkable.shared import render_passes  # noqa: E402
from artisan3d.tools.shared import load_run  # noqa: E402

print(load_run.load(run_dir=run_dir), file=sys.stderr)    # resets to factory settings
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

out = {}
for cam in sorted(bpy.data.collections["cameras"].objects, key=lambda o: o.name):
    out[cam.name] = render_passes.render(cam.name, os.path.join(out_dir, cam.name), passes=passes,
                                         samples=samples)
print("RENDERED " + json.dumps(out))
