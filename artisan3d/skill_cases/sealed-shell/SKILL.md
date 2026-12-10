---
name: sealed-shell
description: "Lighting, Background: the solve drops the env column (it lights nothing) though the frames show daylight at a window, and the lamp group climbs across re-solves — an opening the shell never cut, or a lamp that really is that bright."
---

# A sealed room with daylight in the frames

Ambiguity: geometry-lighting · Status: procedure not yet proven in a run — gating_completeness never cut its windows and lit the room with stand-ins for daylight.

## Symptom
The solve's `notes` drop the `env` column: the environment lights nothing in the fitted views. `estimate_hdri`'s `env_views.png` re-renders the window dark. The frames show sky or trees at a window. The solve prices the missing daylight into the lamps and the window-shaped rows: their intensities climb across solves (new rows, views or a texture fit), and the render stays darker than the frames where the window lights.

## Readings
- **Opening not cut** (geometry): outdoors in the frames, closed wall there; a render of the room alone (`objects` hidden from render) draws wall. `openings.json` naming a window while no light enters there means the opening was recorded but never cut.
- **A bright lamp** (lighting): the render matches the frames at the lamp, and nothing is missing where the window lights.

## Operations
Lighting: report that no daylight enters (the env column dropped, and the lamp intensity per solve), then solve with the rows the instruction allows. Where the instruction needs emission only where light is produced (relighting, simulation), remove the window's wall, pane or blind rows; where it asks only that renders reproduce the frames, keep them, named in your report as daylight stand-ins, until the cut lands.
```
python artisan3d/tools/lighting/remove_light_source.py --unit <that row's unit>
python artisan3d/forkable/lighting/solve_program.py --json '{"views": 3, "samples": 128}'
```
Name the uncut window in your report. The environment stays owed until a map reaches the interior; a map recorded only to clear it measures nothing.

When background is dispatched for it: cut the window (`artisan3d:window-cut-charged-by-glass-depth`).

## Check
From disk now: the solve keeps and prices the `env` column, and the rgb render from the window's views shows the frames' daylight there.

## When it does not apply
- Cut, window still dark: glass or blind blocks it (`artisan3d:glass-fitted-opaque`, `artisan3d:backlit-blind`).
- No frame shows the outdoors: emitters alone.

## Seen in
- ai_001_001 / gating_completeness — lighting passes 1–3: both window cuts rolled back (f-0011); estimate_hdri refused SEALED; wall patches at both windows and roller_blind_2 priced as daylight; wall_lamps 8.29 → 10.07 → 13.39 → 17.27 "standing in for daylight", worst-view luminance_corr −0.116 → −0.176 → −0.186; a synthetic env_synth.exr ("cannot reach the interior") cleared the environment item; blocked-opening f-0055 cleared with the windows uncut; not held.
