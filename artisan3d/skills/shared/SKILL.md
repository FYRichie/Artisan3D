---
name: shared
description: What every Artisan3D agent shares — the Blender MCP, loading the run into Blender, rendering and comparing with the input views, the run's files, forking an example, and the shared tools.
---

# shared — every agent

## Running a tool
From the repo root; `python` is the artisan3d env and `OUTPUT_DIR` is the run:

```bash
python artisan3d/tools/<stage>/<tool>.py --flag value          # a fixed tool
python artisan3d/forkable/<stage>/<example>.py --json '{...}'  # an example
```
The result is JSON on the last stdout line. Read a tool's docstring for its flags or args; you
may read any tool's code.

## Blender
Blender 5.1 runs headless behind the MCP tool `execute_blender_code`: your Python runs inside it,
and what you `print` comes back. There is no viewport (`look` and screenshots fail): to see,
render a camera and Read the image. `artisan3d` imports as it is:

```python
from artisan3d.tools.shared import load_run
print(load_run.load())          # the run, as it is on disk now; replaces the scene
```
After it the scene holds, by collection: `cameras` (`view_000` ... posed and FOV-matched to the
input views), `input_points` (the input depth back-projected, coloured by the frames, hidden from
renders), `room` (one object per part, named by part id), `openings` (one outline per opening,
hidden from renders), `objects` (one per object: its mesh in its own canonical frame, its pose on
`matrix_world`), `lights`. Textured units wear their maps and the solved lighting is in, once
those stages have run. Load again after any file the scene comes from changes on disk.

## Rendering and comparing with an input view
```python
from artisan3d.forkable.shared import render_passes
print(render_passes.render("view_003", "<run>/blender/renders/view_003",
                           passes=("rgb", "depth", "normal"), samples=64, scale=1.0))
```
`depth.npy` is planar metres, `normal.npy` world-space as the mesh is wound (a face wound inward
reads about 180° off), `rgb.png` sRGB. Then, in Bash:

```bash
python artisan3d/forkable/shared/compare.py --json '{"render": "<run>/blender/renders/view_003/depth.npy", "view": 3}'
```
args: `render`, `view`, `kind` (rgb | depth | normal; default from the file), `out_dir`. It returns
the standard numbers (depth: abs_rel, rmse, delta1 ...; normal: mean / median angle, share
within 11.25 / 22.5 / 30°; rgb: PSNR, SSIM, LPIPS) and `diff_path`, an error image to Read. An rgb
compare only means something once the scene is textured and lit.

## The run's files
| file | holds |
|---|---|
| `input.json` | `frames`, `camera_poses` [{c2w_matrix (OpenGL 4x4), fov (horizontal, rad), width, height, depth_path, normal_path}] |
| `object_3d/instances.json` | one row per object: instance_id, label, mesh_path (canonical), transform (4x4 canonical→world), placed, placed_on_mesh, recessed_in, masks [{view_idx, mask_path}], source, copy_of |
| `background/room.obj`, `parts.json`, `openings.json` | the room: every part's faces; {parts: [{part_id, kind, faces}]}; [{id, kind, wall, contour_world}] |
| `texture/<unit>/` | a unit's maps (albedo, roughness, metallic, normal, transparency .png), the UV mesh they are on (`textured.glb` / `prepared.npz`), `built_on.json`; regions under `regions/` (`lib/texture.py`) |
| `lighting/lighting.json`, `lighting/<unit>/` | hdri_path, env {sun, rotation_deg, intensity_scale}, light_sources [{object_id (the unit), emission_map, emission_color, emission_scale, group, solved}]; a light source's glow on its unit's atlas (`emission.png`, `emission_mask.png`) (`lib/lighting.py`) |
| `verification/readings.json`, `verification/<geometry\|photometric>/<n>/views.json` | every reading taken when a stage returned (means over the views); reading n's numbers per view, with each view's difference images beside it |

Rows and files are written by their tools (`record_object`, `record_pose`, `export_room`, ...),
which check what they write; read the JSON directly.

## Forking an example
Everything under `artisan3d/forkable/` is an example: copy it into the run, edit it, and
run the copy behind the write sandbox (it writes under the run and /tmp only):

```bash
mkdir -p $OUTPUT_DIR/forks && cp artisan3d/forkable/transformation/fit.py $OUTPUT_DIR/forks/fit_mirror.py
python artisan3d/tools/shared/sandbox.py -- python $OUTPUT_DIR/forks/fit_mirror.py --json '{...}'
```
A Blender-side example (`render_passes`, `outline_region`) is forked the same way and run with
`exec(open("<fork>.py").read())` inside `execute_blender_code`.

## Shared tools
- `tools/shared/stage_status.py --stage <stage>`: what your stage still owes, read from disk now.
  It is the same check that refuses your stop.
- `tools/shared/select_views.py --target <t> --n 4 [--purpose verify|source]`: the fewest views
  that see a target (`room`, `wall:<part_id>`, `opening:<id>`, `object:<instance_id>`,
  `box:x0,y0,z0,x1,y1,z1`), with a contact sheet to Read.
- `tools/shared/sam3.py --view N (--text "wooden chair" | --box X1 Y1 X2 Y2 | --point X Y)
  [--conf 0.3] [--keep all|best] [--name stem] [--for <instance_id>]`: SAM 3 masks in one view and an
  overlay to Read; `--for` (with one mask) adds it to that object's `masks`.

## Your clock and your stop
Each stage run has a clock: object_3d 60 min, background 30, transformation 10 per object,
texture 10 per object or room part, lighting 30 + 10 per light source. Your stop is refused while
your stage owes something, until the clock runs out; after that every tool call is refused and
you write your report.

## When two readings explain the same pixels
A shadow or paint, a reflection or an object, a recess or a thing in front of the wall: the case
skills (`artisan3d:<case>`, listed by their symptom) each carry what was seen in earlier
runs, the readings, and the operation that told them apart. When none matches, say so in your
report.
