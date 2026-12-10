---
name: dark-line-groove-or-paint
description: "Texture: a thin dark line on a unit (tile grout, a joint, a crack across a globe, a hairline along a bottle) stays put when the light moves — a groove in the geometry, paint in the albedo, or a UV or mesh seam no frame shows."
---

# A thin dark line: groove, paint or seam

Ambiguity: geometry-material · Status: procedure not yet proven in a run — no run looked under a low light

## Symptom
A thin dark line in a render or `albedo.png` (grout, a joint, a crack, a hairline) that stays when the light moves.

## Readings
- **Groove** (geometry): shading; its lit and dark edges swap as a low light crosses it.
- **Paint** (albedo): the same under every light and in every frame.
- **Seam**: in no frame; on the UV island borders (the maps), or swapping like a groove (a crack in the mesh).

A room surface is a plane whose normal map is read off its own albedo, darker = deeper: every dark line it carries gets a shallow groove in the normal map, a painted one too. Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") a line the frames show renders right once, as paint or as a groove the mesh carries; relighting asks a groove for relief.

## Operations
Beside the photograph, render the unit from input camera `<i>` lit only by a low sun raking across the line, then from the other side; then compare the line with the unit's UV island borders in Blender. Say which reading.

Paint stays (a room surface's fill names it in its `--prompt`). A seam in the maps: select it (`select_region.py`), soften, look again; if it stays, report it.
```
python artisan3d/tools/texture/fill_region.py --unit <id> --region <region> --source soften --params '{"sigma": 2.0}'
```
A crack in the mesh:
In your report: "<id>: a dark line along <where> that no frame shows; no map of the unit removes it", with the low-light render.
When object_3d is dispatched for it: rebuild or regenerate the mesh; `record_object` refuses one that is not closed.

## Check
The two low-light renders: paint unchanged, a groove's lit edge switches sides. After a fix, under the solved light beside the photograph: the line where the frame has it, once.

## When it does not apply
A soft band in a fold or under a rim that lifts under a light aimed into it: `artisan3d:dark-band-on-an-object`.

## Seen in
- ai_001_001 / refined_geometry — bottle, bottle_1, bottle_4: hairlines called mesh seams, untested; ceiling_1: a border band "could not be settled as geometry vs painted"; not held.
- ai_001_001 / gating_completeness — wall_3: dark joints "identical in both frames", kept as grout colour; wall_6: grout or banded panel, unsettled; not held.
- ai_001_001 / background_rework — wall_sconce_1: globe cracks "not UV/mesh seams", then on UV chart seams; re-fill and soften (sigma 3) left them; not held.
