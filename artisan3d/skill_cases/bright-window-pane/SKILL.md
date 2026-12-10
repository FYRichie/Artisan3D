---
name: bright-window-pane
description: "Lighting, Texture, Background: a window pane is among the brightest areas of the frames (sky, trees, sun patches on the floor) while a render draws it as a flat glow, black or flat white — an emitter on the pane, or outdoor light through an open window."
---

# A window pane bright in the frames

Ambiguity: material-lighting, geometry-lighting · Status: procedure not yet proven in a run — two runs lit the pane or the wall behind it; the third cleared the glass, but its environment brought no daylight through.

## Symptom
A window clips on 0.28–0.44 of its pixels in the frames; lit lamps 0.02–0.04. The frames show the view through the glass and sun stripes on the floor. The scene's rgb render draws the pane as a flat glow, near-black or flat white, and no stripes.

## Readings
- **Emitter**: the pane gives soft light; its pattern stays fixed between views.
- **Transmission**: outdoor light through the opening, the pane left open (the window object carries no glass); the view shifts against the frame between views, and the sun throws sharp patches.

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") only transmission draws the view and the sun; with a glowing pane the solve gives the missing daylight to the lamps.

## Operations
Lighting: no window, pane or wall behind one is a light source; such a row comes out before `estimate_hdri`:
```
python artisan3d/tools/lighting/remove_light_source.py --unit wall_7
```
After the solve, per window, render rgb from view `<v>` with the `objects` collection hidden from render, then with everything:
- Dark alone: the environment is dark that way. The solve only scales it per channel, and `estimate_hdri`'s `--scale` / `--normalize` / `--gamma` bound its brightest texel (4.6 at the defaults): report lighting.json's `env`.
- Dark only with everything: a pane built into the window object, or a blind, blocks it.
In your report: "<id> panes render black before a lit opening".
When object_3d is dispatched for it: a pane built into the window comes out (`artisan3d:object-3d`: panes stay open). The pane's brightness is light, never albedo.

## Check
lighting.json holds no pane row; the full render from `<v>` shows the view through the pane, its `compare.py` `diff_path` dark there, and the sun patches.

## When it does not apply
- No hole at the window, or one smaller than the glass: `artisan3d:sealed-shell`, `artisan3d:window-cut-charged-by-glass-depth`.
- Fabric in front of the glass glows: `artisan3d:backlit-blind`.
- No view through it from any angle: a lit panel, an emitter.

## Seen in
- ai_001_001 / refined_geometry — reveal_1, reveal_2 (uncut): emitters, "reading B: it transmits the outdoor light"; "uniform window panes over-bright in view 0, plus the missing sun stripes"; not held.
- ai_001_001 / gating_completeness — window, window_1: refused as openings; wall_2, wall_7 glowed instead; lamps 8.3 → 13.4 → 17.3; not held.
- ai_001_001 / background_rework — window, window_1: holes cut, glass cleared (f-0047, f-0048); flat white and near-black, DPI map "dark toward -X", no sun (f-0050 open); not held.
