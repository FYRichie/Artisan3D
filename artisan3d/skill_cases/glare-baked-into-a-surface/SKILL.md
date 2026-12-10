---
name: glare-baked-into-a-surface
description: "Texture: bright white streaks or blobs in the albedo of glossy tile or glaze, often beside a window, the pattern breaking under them — a window's specular highlight (glare) or a light's glow copied in from the frames, or the surface's own white tile or paint."
---

# Glare baked into the albedo

Ambiguity: material-lighting · Status: held in background_rework, partly in refined_geometry; on objects not yet proven in a run — highlights noted, shipped short

## Symptom
White streaks or blobs in `albedo.png` beside a window or lamp, breaking the grout or glaze pattern; they stay when your light moves.

## Readings
- **Light**: a window mirrored by glossy tile or glaze (glare), or a light's glow spot, copied from the frames; glare moves between frames.
- **Material**: white tile or paint, fixed in every frame, carrying the structure (motifs, grout).

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") the highlight belongs to the solved light and a low roughness; baked, it renders twice.

## Operations
Note each streak's place and the frames it moves between.

Room surface: one tight box per streak (normalised over the atlas, x across, y down), the pattern around it left seen.
```
python artisan3d/tools/texture/mask_surface_reference.py --part <id> --ops '[{"op": "remove_rect", "x0": 0.88, "y0": 0.0, "x1": 1.0, "y1": 0.58}]'
python artisan3d/tools/texture/fill_surface_reference.py --part <id> --prompt "<your prompt naming the pattern>"
```
Object: select the streak's pixels in the view the start came from (the frame's clipped white inside the object), clone from the clean glaze around it (`delight_region` removes shading, not highlights).
```
python artisan3d/tools/texture/select_region.py --unit <id> --name glare --view <v> --mask <the streak's pixels in view v> --grow-px 2
python artisan3d/tools/texture/select_region.py --unit <id> --name glaze --view <v> --sam3 --text "<the object>"
python artisan3d/tools/texture/fill_region.py --unit <id> --region glare --source clone --params '{"from": "glaze"}'
```

## Check
A point light at the left, then the right: nothing bright stays put. Room surface: `covered_fraction` fell by the streaks only, the pattern still seen in `mask_overlay.png`.

## When it does not apply
- Bright, carrying the structure, fixed across frames: material, keep it.
- A smooth fall-off: `artisan3d:light-ramp-on-a-surface`.
- Clipped white in its only view: nothing seen there holds the material.

## Seen in
- ai_001_001 / refined_geometry — wall_4: "almost certainly window glare or specular baked into the albedo"; wide boxes (seen 53% → 20%) lost the band and tile grid, narrow ones (28%) kept both but missed one streak; partly held.
- ai_001_001 / background_rework — wall_9, wall_10: glow spot boxed out, held; wall_3, wall_2: a white floral-tile panel, kept, held; floor_4, wall_20: clipped white, not corrected.
- ai_001_001 / gating_completeness — soap_dish_2, decorative_bowl: noted, shipped short; not held.
