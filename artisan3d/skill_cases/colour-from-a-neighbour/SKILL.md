---
name: colour-from-a-neighbour
description: "Texture: a unit's albedo carries the colour of something beside it — red blotches on a cup holding toothbrushes, a tan cast under a wooden block, a blue tint near blue walls — the neighbour's pixels projected onto it, light bounced off the neighbour, or its own paint or label."
---

# Colour from a neighbour

Ambiguity: geometry-material, material-lighting · Status: held in refined_geometry, background_rework (projection); bounce not yet proven in a run — never acted on

## Symptom
Under a plain light the albedo shows a neighbour's colour; it stays put when the light moves.

## Readings
- **Projection (geometry-material).** The neighbour's pixels were in the unit's cut-out (an occluder, a mask edge, a pose offset); the Trellis2 start copied them, even all over (the cup's cut-out: 6 reddish pixels of 1122). Hard edges, the neighbour's colour or grain.
- **Bounce (material-lighting).** Light reflected off a coloured neighbour: a soft cast on faces turned to it. The solved scene path-traces it.
- **Paint or label (material).** Fixed on the object in every frame that sees it.

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") the albedo is the unit's own colour.

## Operations
Read `<run>/texture/<id>/trellis_input.png` (the start's cut-out) beside a point-lit render; note colour, place, neighbour.

Projection: select by colour, not by segment (a segment clone missed soap_tray's tan): a mask of the neighbour's pixels in the start's view, or `albedo.png` thresholded near its colour saved as `regions/<name>.png`; clone clean texels:
```
python artisan3d/tools/texture/select_region.py --unit soap_tray --name tan --view <v> --mask <the neighbour's pixels in view v> --grow-px 3
python artisan3d/tools/texture/select_region.py --unit soap_tray --name rim --view <v> --sam3 --text "tray rim"
python artisan3d/tools/texture/fill_region.py --unit soap_tray --region tan --source clone --params '{"from": "rim"}'
```
Nothing clean left: a Blender material on the whole unit, baked with `export_material.export("<id>")`.

Bounce, after the solve: clone a local cast out. `fit.py` renders the bounce: take its albedo values when they lower that channel's level (`b`).

## Check
- Projection: point-lit again: no neighbour colour.
- Bounce: from input camera `<k>`, solved light: a cast stronger than the frame's is counted twice.

## When it does not apply
A label sits inside the unit's own pixels in `trellis_input.png`, away from neighbours: keep it. One cast on many units: `artisan3d:fits-shift-tone-across-units`. A smear on a room surface: `artisan3d:occluder-on-a-surface`.

## Seen in
- ai_001_001 / refined_geometry — cup ("red blotches bled from toothbrushes"): a program, held; soap_dish: teal soap lassoed, cloned, held; bowl (blue fringe), heated_towel_rail (yellow), towel ("probably room bounce"): not held.
- ai_001_001 / background_rework — soap_tray: the wooden block's tan flooded, cloned, held (faint streaks left); bottle: red marks read as stain, print, absent, cloned over; the last look saw a red/white label, not held.
- ai_001_001 / gating_completeness — ceiling_1: cyan read as stale observed colour, bounce off the blue-grey walls never considered, not held.
