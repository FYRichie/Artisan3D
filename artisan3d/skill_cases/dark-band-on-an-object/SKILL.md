---
name: dark-band-on-an-object
description: "Texture: a dark band, crease or underside on an object stays put when the light moves, or delight_region does not keep its delighting, or keeps one that leaves it — the photographs' shadow or occlusion baked into the albedo, or the object's own darker colour."
---

# A dark band on an object

Ambiguity: material-lighting · Status: held in refined_geometry, gating_completeness, background_rework for towel_2, towel_stack, bottle, towel; most flagged bands untested

## Symptom
A darker band in a fold, under a rim or along the underside stays put when the light moves. `delight_region.py` reports `shading_correlation_before -> after`: how closely the albedo follows shading fitted to the shape (ambient occlusion, normals, position), and keeps the delit albedo only on a fall.

## Readings
- **Baked shading**: the photographs' shadow or occlusion; soft-edged, on occluded geometry. `before` high; a keep drops it far (towel_1 0.844 → 0.329).
- **Own colour**: a darker glaze, rim line or dye, edged by the structure. Not kept (blue_plate rim 0.20 → 0.65); `before` near 0 (0.015–0.04): no such shading in the albedo.

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") a baked shadow renders twice, painted and from the solved light; own colour stays.

## Operations
Render the unit facing the band, lit from the camera, and Cycles' ambient-occlusion pass (dark where occluded); name both in one note.

Mark, in one input view (x, y normalised over the frame): `lit` on the open face, `shadow` in the band, `protect` on pattern.
```
python artisan3d/forkable/texture/delight_region.py --json '{"unit": "<id>", "view": <v>, "marks": {"lit": [[0.5, 0.3]], "shadow": [[0.33, 0.78]], "protect": [[0.7, 0.5]]}}'
```
Not kept, yet still shadow on one material: the unit's own shape cannot explain it. Fork it with the shading's cause, or replace the band from the clean material (`select_region.py`, `fill_region.py --source clone`); not yet run. A colour read inside the band bakes the shadow in.

## Check
The same render after the keep or fill: band gone. A keep says only the tracking fell (decorative_bowl 0.455 → 0.427, band stayed).

## When it does not apply
- Gone under a light reaching into it: the render's own shading.
- A thin line on a seam: `artisan3d:dark-line-groove-or-paint`.

## Seen in
- ai_001_001 / refined_geometry — towel_2: kept 0.034 → 0.022, held; towel_1: refused 0.023 → 0.081, "the darkness comes from the geometry", held.
- ai_001_001 / gating_completeness — towel_stack: kept 0.071 → 0.030, held; towel_1: crease refused though it "stays darker with a uniform white light", not held; decorative_bowl: not held.
- ai_001_001 / background_rework — bottle underside: kept 0.162 → 0.130, held; towel: refused 0.079 → 0.917, program fill, held; bathtub apron: colour "measured under shade", "a mask over shadow", not held.
