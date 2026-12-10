---
name: lighting
description: Lighting stage — the room's light with geometry and materials held fixed: each light source's glow on its unit, the environment map through the openings (DPI), the sun (direction, disc, irradiance), and every intensity solved against the photographs by a forkable program.
---

# lighting

**Done** when `lighting/lighting.json` holds the room's light: every light source with a glow on
its unit and an intensity the solve wrote since the source, the map or the sun last changed; and,
when the room has openings, an environment map and a decided sun (or a recorded none).
`stage_status.py --stage lighting` lists what is owed. `lighting.json` and the glow files are
written by the tools below (`lib/lighting.py`), never by hand.

## Three kinds of source
- **Light sources:** a lamp, a pendant, a glowing strip or panel — a texture unit (an object or a
  room part) whose glow is `lighting/<unit>/emission.png` (colour and pattern) inside
  `emission_mask.png` (the texels that emit), at the radiance the solve measures.
- **The environment:** the sky and what lies outside, one HDR map seen through the openings.
- **The sun:** its own source beside the map, which cannot hold one (its brightest texel is a few
  times the sky; the sun is 10⁴–10⁵ times it): a direction, an angular diameter (0.53° for the real
  sun) and an irradiance.

A pixel is albedo × light. With geometry and materials fixed, light is the one unknown left, and
it is linear in each source: render each source alone at unit strength and the frame is a
non-negative sum of those renders. So you decide the STRUCTURE (which units emit, where, which
share a group, the sun's direction and disc) and the solve measures every intensity. A shadow
baked into an albedo reads as missing light, a highlight baked in as an extra source: decide
which before you change either.

## Light sources
- `python artisan3d/tools/lighting/add_light_source.py --unit pendant_1 [--group pendants]`:
  the unit glows white over its whole surface, unsolved. Fixtures of one type share a `--group`:
  one intensity for all of them, which also keeps a fixture no view sees well from taking a free
  value. Re-adding resets the glow to full.
- Take the glow off what does not emit (a housing, a shade's frame, a cable): select the part in a
  view, then fill it `unlit`:
  ```bash
  python artisan3d/tools/texture/select_region.py --unit pendant_1 --name housing --view 4 --sam3 --text "lamp housing"
  python artisan3d/tools/texture/fill_region.py --unit pendant_1 --channel glow --region housing --source unlit
  ```
  `--source emission --params '{"color": [1, 0.9, 0.7]}'` makes a region glow; `--source maps
  --params '{"dir": "/tmp/glow"}'` takes a pattern (tubes behind a diffuser) baked from a Blender
  material with `export_material.export("pendant_1", out_dir="/tmp/glow")`. Each fill keeps the
  glow it replaced under `lighting/<unit>/history/<n>/`; return with `--region all --source maps
  --params '{"dir": "<that dir>"}'`. A glow change re-opens the source's intensity.
- `remove_light_source.py --unit <id>`: not a light source after all.
- A bright spot is not always a source: a specular highlight, a white sill in daylight or a sun
  patch is lit, not emitting. A light the frames show with no mesh under it goes in your report.

## The sun (a room with openings)
- **Direction:** `sun_direction_from_patch.py --view 3 --points '[[0.41, 0.72], [0.55, 0.81]]'
  [--opening_id s7]` — picks (0..1 of the frame) on a sunlit patch; the sun lies in the cone the
  opening subtends from each pick (the far end of the patch gives the tightest).
- **Record it:** `record_sun.py --elevation_deg 38.5 --azimuth_deg 81 --note "patch on the floor
  through s7"`; frames with no patch and soft, even window light are overcast:
  `record_sun.py --none --note "<why>"`. Azimuth is from world +X toward +Y, world +Z up.
- **Refine** once the solve has priced every source: `fit_sun_direction.py [--views 3,7,12]
  [--record]` fits the direction to the frames by differentiable rendering; solve again after
  recording, and keep the earlier direction if the renders do not match the photos better.
- **Disc:** `sun_sharpness_from_shadow.py --view 3 --line '[0.52, 0.64, 0.52, 0.80]'` — a line
  across one crisp shadow edge, lit end first; record the diameter only if it differs from 0.53°.
- **Irradiance** is the solve's; `read_sun_contrast.py --view 3 --lit '[0.48, 0.71]' --unlit
  '[0.48, 0.86]'` reads (sun + ambient) / ambient on one material as a cue before it.
A new direction or disc re-opens every solved intensity.

## The environment (a room with openings)
`python artisan3d/tools/lighting/estimate_hdri.py [--views 0,3,7] [--steps 50]`: a
diffusion prior over outdoor maps, each step steered by a re-render of this room against the
frames, with every light source at its current intensity and the sun held fixed — so estimate
after a first solve. Read `env_views.png` (frame | re-render | measured pixels). 50 steps is a
quick pass, 250+ a careful one. Recording the map re-opens every solved intensity.

## The solve
```bash
python artisan3d/forkable/lighting/solve_program.py --json '{"views": 3, "samples": 128, "scale": 0.25}'
```
One Blender render per column (a light source or group, `env`, `sun`) at unit strength, then a fit
of the non-negative intensities: linear least squares as a start, then every column refined
against the photographs as saved (clipped and sRGB). Writes the values to `lighting.json` and
`lighting/solve/<n>/view_NNN/{frame,recon,residual,compare}.png`: Read them. Args: `views`,
`samples`, `scale`, `columns`, `fix` (e.g. `["env"]`), `denoise`, `write` — the docstring header
has each. The program is the policy: fork it (shared skill) to change which views, which columns,
or how the residual is weighed; the intensities it writes go through `lib/lighting.py`.

A usual order: light sources and their glow → the sun's direction → solve → `estimate_hdri` →
solve → `fit_sun_direction --record` → solve. Compare the intensities across solves: one that
jumps while the residual stays low is a column no view constrains — group it with a visible
fixture of its type.

## Before you stop
Load the run in Blender and render the input cameras beside the photos (shared skill:
`render_passes`, `compare.py` with rgb). Read where they differ:
- **Frame brighter:** light the scene lacks (a source not added, daylight a shell does not let
  in) — or a shadow baked into the albedo, which follows the surface's own colouring.
- **Render brighter:** a glow over too much of a unit, or light baked into an albedo. Fix the
  structure and solve again; an intensity is never typed.
- **A sun patch moved, blurred or missing:** its direction, its disc, or its irradiance — or the
  geometry that casts it. Compare the shapes, not only the level.
Your report says the sources, the environment and the sun, and where the render still differs,
with whose fault it is (the light, a material, the geometry).
