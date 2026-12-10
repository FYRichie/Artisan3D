---
name: light-ramp-on-a-surface
description: "Texture: a smooth brightness ramp across a wall, floor or ceiling albedo, darker away from the window or toward a corner, with no edge — the room's light (window fall-off) copied in from the frames, or a real change of colour."
---

# Light ramp on a room surface

Ambiguity: material-lighting · Status: held in refined_geometry (ceiling_3, floor_1); elsewhere left in the albedo

## Symptom
In `albedo.png` it darkens smoothly toward one end (a band along a ceiling's edge, a floor dark-left to bright-right), crossing tiles and grout. Neither a re-fill (seen texels stay as measured) nor `fit.py` (one affine per map per part) removes it.

## Readings
- **Light**: irradiance falling off from a window or into a corner, left in the albedo by inverse rendering: smooth, toward the light, blind to the pattern.
- **Material**: a real colour change, edged along the structure (a rail, a tile panel).

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") the fall-off belongs to the solved light; left in the albedo it renders twice.

## Operations
Note the ramp's direction and extent.

Remove the ramp's far end from the seen set, keep the largest even area, fill once. The fill takes the kept level.
```
python artisan3d/tools/texture/mask_surface_reference.py --part <id> --ops '[{"op": "remove_rect", "x0": 0, "y0": 0, "x1": 1, "y1": 0.4}]'
python artisan3d/tools/texture/fill_surface_reference.py --part <id> --prompt "<your prompt: smooth painted plaster, a uniform colour field with micro-variation only, no lighting or shading>"
```
On a flat part `delight_region.py` fits shading linear in position: `lit` and `shadow` marks at the two ends take out a straight ramp; a curved fall-off needs a fork.

## Check
- Plain surface: after a fill asking for a uniform field, `albedo.png` holds one level end to end (ceiling_3's kept-texel gradient: 0.42 with the band, 0.03 after).
- A constant world light lights a lone flat surface evenly: render the part alone (everything else hidden from render) under a plain world light, from below for a ceiling, from above for a floor; an even tone means no ramp is left.

## When it does not apply
Hard straight steps at the seen-set boundary: exposure differing between cameras. Bright streaks breaking the pattern: `artisan3d:glare-baked-into-a-surface`. Sun stripes: light no solve made, not albedo.

## Seen in
- ai_001_001 / refined_geometry — ceiling_3: pass 1 called "the faint grey gradient" the room's light and left it; pass 3 masked the band (seen 100% → 52%), re-filled; held. floor_1: masks on exposure blocks (52% → 32%) took the ramp too; held, reading unsettled.
- ai_001_001 / gating_completeness — floor_1: split readings (window fall-off or fill mismatch); not held.
- ai_001_001 / background_rework — ceiling_2: bottom-edge gradient, untested (no view observes it); not held.
