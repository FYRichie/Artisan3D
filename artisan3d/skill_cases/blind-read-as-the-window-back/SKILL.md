---
name: blind-read-as-the-window-back
description: "Background, Object-3D, Transformation: a window reveal, its hole or the window's mask stops at, or runs over, a roller blind hanging in the reveal, short of the head — the fabric is the window's back plane, or a thin transmissive object in front of glass that runs on behind it."
---

# A blind read as the window's back

Ambiguity: geometry-material · Status: held in background_rework for the reveals; not held in gating_completeness — holes and masks behind the blinds stayed wrong.

## Symptom
A roller blind hangs in a window reveal over the upper glass; the depth stops on it. A back-plane fit ends short of the head, the window's mask runs over the blind, and a hole cut to the window's outline (the sash only) leaves the wall closed behind the blind.

## Readings
- **Geometry:** the fabric is the window's back; the opening ends with the depth.
- **Material:** a thin transmissive object in front of the glass; the opening runs on behind it (hidden is not absent).

The side faces decide: jambs and head show past the blind. What a hole short of the head costs is read against the run's instruction: daylight through the windows needs it open to the head; a geometry-only run needs the reveal fit.

## Operations
Background:
1. In `execute_blender_code`, histogram the `input_points` between the wall face and the back plane along each in-plane axis; the outermost local peaks are jambs, sill and head.
2. Build the reveal part (`reveal_<n>`, closed, with thickness) to those faces; `export_room.export()`.
3. Not yet run: cut the opening to the reveal's sill and head, not to the window's projected outline, which covers only the sash: take `outline_region.project("<window>", "<wall>")`, move the outline's head edge up to the fitted head, then Solidify and Boolean as usual.

Transformation, when the window's mask runs over the blind: mask it again without the blind (`sam3.py --view <k> --box X1 Y1 X2 Y2 --keep best --for <window>`), or in your report: "<window> align_rms_m <value>: its mask runs over the roller blind".

Object-3D: the window (`--recessed-in true`) and the blind are separate rows; a blind recorded as "window" is relabelled with `record_object.py --id <id> --label "roller blind" --recessed-in false`.

## Check
Render depth and normals of the reveal's views and `compare.py` them: normal error low up to the head. Render depth with the `objects` collection hidden from render: no hit (NaN) over the opening from sill to head, including where the blind hangs; jambs, sill and head still hit.

## When it does not apply
"Slats" in a render: look at both objects in Blender over the photo first; in gating_completeness they were the window's glazing bars on an uncut wall (`artisan3d:window-painted-on-a-wall`). Side faces ending with the depth mean a real head.

## Seen in
- ai_001_001 / background_rework — reveals A, B: back-plane fit 8–18 cm short; side faces (`forks/fit_reveal.py`) reached z 2.307 (view 6 within_11_25 0.859→0.907), held. Holes cut to sash-only meshes (f-0040) and window masks over the blinds (f-0039, cloud_fit 0.187), not held; blind rows cleared of "window" detections, held.
- ai_001_001 / gating_completeness — recess_pY (+Y reveal): first traced to the head, then redone to window_1's sash-only mesh; ends at z 1.65 under roller_blind_2, which sits on the closed wall face up to the head; not held.
