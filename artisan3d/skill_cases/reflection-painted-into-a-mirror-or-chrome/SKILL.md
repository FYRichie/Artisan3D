---
name: reflection-painted-into-a-mirror-or-chrome
description: "Texture: a mirror, chrome or glass unit's albedo shows the room, a window or tiles (streaks, blotches, a photo-coloured tint) that stay in place when the light moves — a reflection the generator baked in as paint, or the material's own pattern."
---

# The room painted into a mirror

Ambiguity: geometry-material · Status: held in background_rework, refined_geometry, gating_completeness; not held where no uniform material replaced the albedo

## Symptom
A mirror, chrome or glass unit's albedo shows the room (a window, streaks, tiles; "a dark brown photo reflection", mean (84,54,51)); metallic and roughness are uniform. It stays put when the light moves; at metallic 1 it tints every reflection, darkening or colouring the face.

## Readings
- **Reflected room (geometry).** The room seen by reflection or through the glass in the one photo the generator saw (`<run>/texture/<id>/trellis_input.png`); across frames it shifts over the face.
- **Own pattern (material).** A print, etching or tint, fixed on the unit in every frame.

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") a mirror reproduces its photo by reflecting the rebuilt room; paint is wrong from every other camera.

## Operations
Give the plate one uniform material in Blender, front and back alike (a Principled BSDF: Base Color hex C8C8C8, Roughness 0.02, Metallic 1.0), and bake it onto the unit:
```python
from artisan3d.tools.texture import export_material
print(export_material.export("mirror"))
```
A frame around the plate keeps its own material: give the plate's faces a material slot of their own. Glass: Metallic 0, a near-white Base Color, Transmission Weight as its transparency.

## Check
albedo.png is one tone over the face, and so is a render under a plain world light. After the lighting solve, render from an input camera under the solved light, then with the light moved: a reflection moves, paint stays.

## When it does not apply
A fit lowers metallic or tints the albedo: `artisan3d:chrome-fitted-matte`. Sky on a reveal's edge is the backward warp seeing past the opening: `mask_surface_reference` `remove_rect` (background_rework reveal_3–5).

## Seen in
- ai_001_001 / background_rework — mirror: back segment missed; albedo still "a bright window with blue/yellow streaks"; uniform program, held. window_1: "outdoor scenery and room photo colour" in the pane, not held.
- ai_001_001 / refined_geometry — mirror: region on the back sheet; front re-selected, silver program; reflection "travels", held. towel_ring: teal patches stayed put under moved light, not held.
- ai_001_001 / gating_completeness — mirror: back slab "reflected-room paint", backing program; reflections "change with the light", held. perfume_bottle: "room/photo content painted into albedo", not held.
