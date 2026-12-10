---
name: reflection-meshed-into-geometry
description: "Object-3D: a mirror mesh with relief on its face (cabinet, drawers), or an object in front of a mirror meshed twice (two stacked cups) — a reflection in the one view SAM3D was conditioned on, read as shape, or the object's real form."
---

# Relief on a mirror, or an object meshed twice

Ambiguity: geometry-material · Status: held in background_rework (cup re-meshed on one view) and refined_geometry (mirror on view 0 from its first mesh); not held in gating_completeness (view 0 alone never tried).

## Symptom
Rendered in Blender, a mirror's face carries relief ("cabinet doors, drawer stack"), or an object before a mirror comes out twice ("TWO tapered cups"). The mesh is valid (`record_object` takes it); a re-mesh from the same view may repeat it (7016 → 7082 faces).

## Readings
- **Reflection read as shape.** SAM3D sees ONE image, the view and mask it was given (`object_3d/sam3d/<name>/result.json`: `view`, `mask_path`). A mirror's mask always holds a reflection; seen at a grazing angle or cut by the frame edge, SAM3D can read it as relief. An object whose mask holds its reflected copy comes out twice.
- **Real form.** Fixings, a real second object: alike in every view; a reflection moves across the pane.

Under an instruction to reproduce the photographs, a mirror is a flat plate that reflects the rebuilt room; relief copied from the reflection is wrong geometry.

## Operations
Render the mesh through each camera that sees it, over the photo, and Read the mask SAM3D was given over its frame. Name the view to use: for a mirror, the whole pane in frame and seen face-on; for an object, a view whose mask holds it once (seen along the mirror). Then mesh from that view:
```bash
python artisan3d/tools/shared/sam3.py --view 0 --text "mirror" --keep best --name mirror
python artisan3d/tools/object_3d/sam3d.py --view 0 --mask <mask_path> --name mirror
python artisan3d/tools/object_3d/record_object.py --id mirror --sam3d object_3d/sam3d/mirror
```
A mirror is also simple enough to build in Blender: a thin closed slab fitted to the pane's `input_points`, recorded with `--blender`.
An object whose every mask holds its copy: `artisan3d:reflection-detected-as-an-object`.

## Check
The new mesh rendered over the photo now: a flat pane or one object, as in the named view.

## When it does not apply
- The row is itself a reflection (its mask inside the mirror's frame): `artisan3d:reflection-detected-as-an-object`.
- A wrong shape from a clean mask: gating_completeness faucet_1.

## Seen in
- ai_001_001 / background_rework — toothbrush_cup: v1 from view 1, its mask holding the reflection: two cups; re-meshed on [8]: "a tapered open cup", held.
- ai_001_001 / background_rework — mirror: on [0] from its first mesh: "a thin square flat panel", held.
- ai_001_001 / refined_geometry — mirror: on [0] from its first mesh ("avoid reflected content"), never showed relief: "a clean mirror, no reflected tiles", held.
- ai_001_001 / gating_completeness — mirror: v1 (all views) and v2 ([1, 8]) both from view 8, which no look cropped (the v1 look and the rework answer blamed view 0); shipped at budget, f-0005 open, not held.
