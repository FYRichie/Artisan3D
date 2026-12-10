---
name: glass-fitted-opaque
description: "Texture: a fit drives a glass or translucent part's transparency toward 0 (0.918 -> 0.008) and frosts it, roughness up, while the render before the fit draws the glass black — the light behind the glass missing from the render, or a part that is really opaque."
---

# A fit makes clear glass opaque

Ambiguity: material-lighting · Status: held in gating_completeness, background_rework

## Symptom
`fit.py` takes a clear part's transparency (the transmission weight) from ~0.92 to near 0, roughness up, albedo mostly up, for a nil (4.005 -> 3.999) or large (0.735 -> 0.625) error gain. Rendered before the fit, the part is black where the frame shows the room through it.

## Readings
- **Clear, light missing behind it**: the frames show what lies behind it; the render draws it black, so the fit makes an opaque plate.
- **Opaque, authored clear**: nothing shows through it in the frames; the fit is right.

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") the frames decide.

## Operations
Read each part's transparency `mean_before -> mean_after`; `fit.py` writes nothing, so a value reaches the maps only when you take it.
- Clear: leave its transparency; take the other maps' values when they read right (`transfer`, then `texture.write_maps` with those maps alone, as in `artisan3d:chrome-fitted-matte`).
- Opaque: take the transparency; take the other maps too when they read as the material.
- A window pane: a window is built without its glass (`artisan3d:object-3d`), since a pane blocks the outdoor light from every shadow ray. In your report: "window_1 carries a glass pane; the frames show the garden through it", for object_3d to take it out.
When lighting is dispatched for it: the environment there is dark (background_rework: one view, no sun).

## Check
The unit alone, an area light behind it and a point light in front: clear glass shows the light through it. In the room, from input camera `<k>` with the light moved: what lies behind shows through.

## When it does not apply
The frames show nothing through it: toothbrush_cup (authored 0.918) kept its fit to 0.072; shampoo_bottle (0.95, red plastic) was re-authored opaque. Transparency rising while albedo floors at 0.1: `artisan3d:fits-shift-tone-across-units`.

## Seen in
- ai_001_001 / gating_completeness — glass_shelf, small_bottle: declined, held.
- ai_001_001 / background_rework — window_1, glass_shelf, three bottles, soap_dish: declined, held (window_1 still black, lighting finding open); toothbrush_cup kept, shampoo_bottle re-authored, held.
- ai_001_001 / refined_geometry — roller_blind, bottle_3: 0.3 fitted to ~0, installed (no decline tool then); not held.
