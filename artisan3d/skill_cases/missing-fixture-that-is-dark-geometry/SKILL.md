---
name: missing-fixture-that-is-dark-geometry
description: "Lighting, Transformation: the solve's residual has the frame brighter over most of a view with no light source under it, and the lit render shows the placed objects black while the room is lit — a light the scene lacks, or object faces pointing inward, so the frame is brighter than the render over every object."
---

# A missing fixture over objects that render black

Ambiguity: geometry-lighting · Status: held in refined_geometry

## Symptom
The solve's residual (`lighting/solve/<n>/view_NNN/residual.png`) is blue (the frame brighter) over most of a view, no light source under it (refined_geometry: a box of [0, 51, 1017, 717] of 1024×768). In a render of the scene the placed objects are solid black, light sources included, the room lit.

## Readings
- **Missing fixture**: a light with no geometry: a compact residual, fixed across views, lighting what is near it.
- **Dark geometry**: object faces pointing inward (a mirrored pose) return no light where a renderer draws objects one-sided: the frame is brighter over every object, in one box no instance matches.

Under the default instruction ("… renders from the input cameras reproduce the photographs") a light added here brightens a room that already matches.

## Operations
Render view `<v>` (`render_passes`): depth shows the objects; normals read about 180° off the input on faces turned inward (`compare.py`).
In your report: "<k> of <n> placed objects render black while the room is lit", with the images.
No light source for it; after the fix, solve again and render.

When transformation is dispatched for it: a pose is a proper rotation (`record_pose` refuses det < 0); a mirror goes into the mesh vertices, faces re-wound (`record_object`).

## Check
Normals agree with the input over the objects; after the fix the objects are lit in the render, and the next solve's residual is no longer blue there.

## When it does not apply
- The whole render dim (gating_completeness: 0.2–0.4× the frames): missing daylight, `artisan3d:sealed-shell`.
- A compact region with nothing under it in the depth pass: a real fixture.
- One object black: its material.
- A sunlit pane or blind: `artisan3d:bright-window-pane`.

## Seen in
- ai_001_001 / refined_geometry — pass 1: f-0053 boxed nearly all of view 0, every placed object black in the probes (32 of 33 poses det < 0); "The 'missing fixture' bright region is this window and niche glare plus black objects, not a real missing light", f-0052 to transformation; after the pose fix luminance_corr −0.032 → 0.004, no fixture added, f-0053 cleared, the re-derived f-0057 closed by the planner; held.
