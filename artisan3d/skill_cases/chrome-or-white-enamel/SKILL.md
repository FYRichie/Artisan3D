---
name: chrome-or-white-enamel
description: "Texture: a thin, bright part seen in few views (a towel rail) reads pale grey-white in the frames and near-black or mirror-like in the render — polished chrome reflecting a pale wall, or white enamel or paint lit by the room."
---

# A pale thin part: chrome or white enamel

Ambiguity: material-lighting · Status: procedure not yet proven in a run — no look compared the two views that see it

## Symptom
A thin part at a frame edge, in two views, is pale grey-white in the frames, near-black as chrome under the solved light. No fit settles it: from chrome the error stays (refined_geometry 0.7169 → 0.7164); from enamel it halves at metallic ~0.40 (background_rework 0.344 → 0.173).

## Readings
- **Chrome**: mirrors its surroundings, pale beside a pale wall; sharp bands slide along the tube between views.
- **White enamel or paint** (metallic 0): smooth shading fixed on each tube in every view; only a small highlight moves.

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") the frames decide, not the object's name; change the class only on evidence the last reading lacked.

## Operations
Read each frame that sees it (`select_views.py --target object:<id>`), following one tube, beside known chrome (a tap); render the same cameras under the solved light. Note where its bands sit per view, or "undecided".

Enamel: give the unit's object a Principled BSDF in Blender (Base Color hex EBEBE8, Roughness 0.15, Metallic 0; chrome is C8CACE, 0.08, 1.0) and bake it:
```python
from artisan3d.tools.texture import export_material
print(export_material.export("heated_towel_rail"))
```
A fit pulling metallic to the middle is neither: leave its values.

Chrome kept, rendering dark against pale frames:
In your report: "chrome <id> reflects dark where the frames show it pale".
When lighting is dispatched for it: chrome shows the surfaces facing it and the environment.

## Check
The note places the bands per view; the next fit lowers the error, metallic unmoved.

## When it does not apply
- The room legible in it, a fit taking it matte: `artisan3d:chrome-fitted-matte`.
- Tile on it that stays put when the light moves: `artisan3d:reflection-painted-into-a-mirror-or-chrome`.

## Seen in
- ai_001_001 / refined_geometry — heated_towel_rail: view 8 read "like white enamel or a mirror of the bright wall"; chrome kept; not held.
- ai_001_001 / gating_completeness — heated_towel_rail: chrome against a "soft pale grey-blue" photo; environment blamed, no finding; not held.
- ai_001_001 / background_rework — heated_towel_rail: read chrome, enamel, chrome, white paint over four passes; fits to metallic ~0.40 declined; not held.
