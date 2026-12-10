---
name: reflection-detected-as-an-object
description: "Object-3D: one object detected twice side by side at a mirror, or a mask inside a mirror's frame that views along the mirror do not show — its specular reflection, a second real object, or a real object a mirror-plane rule dropped."
---

# One object detected twice at a mirror

Ambiguity: geometry-material · Status: held where decided by depth (refined_geometry; background_rework's perfume bottle); not held where decided by eye (background_rework's cup; gating_completeness).

## Symptom
In a view facing a mirror, SAM 3 finds one object twice under one name (cup 0.63 / 0.60); one box can hold both. By eye, the wrong copy gets called real, or both.

## Readings
- **Specular reflection:** on the mirror plane, flat (0.002 m); only views facing the pane show it.
- **The object:** about 0.1 m in front of the glass; views along the mirror show it once. Thin parts read mixed (brushes 51–90%).
- **Both in one mask:** 41% in front.

Brightness does not separate them: the paler cup was real. Under an instruction to reproduce the photographs, the copy comes back as the mirror reflecting the rebuilt object; meshed, it is a second object.

## Operations
Count in a view along the mirror: `sam3.py --view 8 --text "cup"`, Read the overlay.
Measure, do not pick by eye: back-project the mirror's mask and each candidate mask at its view's depth (`unproject` in `forkable/shared/cross_view_ref.py`), fit a plane to the mirror's points, and take each candidate's share of points more than 2 cm in front of it. Almost none in front: the reflection, record nothing. Mixed: mask the in-front part again (`--box` or `--point`) and record that.
A recorded reflection: `python artisan3d/tools/object_3d/remove_object.py --id <id>`.

## Check
The measurement re-run on the depth on disk: every row's masks in front of the plane; views along the mirror show the kept count.

## When it does not apply
A mask over the pane named mirror (refined_geometry d076) is the mirror itself. Meshed in: `artisan3d:reflection-meshed-into-geometry`.

## Seen in
- ai_001_001 / refined_geometry — shelf items: a plane rule dropped 30 (21 ≥ 85% on it, the rest ≤ 0.19 score); cup 98–99% in front, held.
- ai_001_001 / background_rework — perfume bottle: copies restored by eye, dropped by depth (y −0.013 vs −0.105), held.
- ai_001_001 / background_rework — toothbrush cup: the real cup (95–98% in front) dropped by id; kept masks 59% / 45% on the plane, not held.
- ai_001_001 / gating_completeness — a second cup, bottle and soap (99–100% on the plane, views 0, 1 only) placed, not held.
