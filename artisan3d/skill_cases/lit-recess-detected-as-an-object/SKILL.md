---
name: lit-recess-detected-as-an-object
description: "Object-3D, Background: a bright rectangle in a wall, with bottles or soap standing in it, is detected as 'shelf', 'glass shelf' or 'window' — a lit niche (architecture; its light is emission that lighting reads) or a real shelf or lamp (an object)."
---

# A lit recess detected as an object

Ambiguity: geometry-lighting · Status: held in refined_geometry, gating_completeness, background_rework for dropping the niche detections (by world position and name; by name and score in gating_completeness). Only refined_geometry filed the niche to background; the mask-depth measurement below is not yet run as written; gating_completeness's carves rolled back.

## Symptom
One large mask covers the niche's bright back in most views: 'shelf' (0.11–0.78), 'glass shelf' (0.11–0.38), or 'window' (0.14) on the niche glow. The niche's items stand in front, or are swallowed.

## Readings
- **Architecture:** a lit recess (room, not an object: `object-3d`, "Which things are objects"), its back behind the wall face (0.19 m here).
- **An object:** a shelf or lamp on or in front of the wall face.

A window reveal sits as deep (-0.20 m beside the niche's -0.19 m); what lies behind the mask separates them: a closed back with items on a sill, or glass, a blind, the garden. The glow is light built into the architecture: lighting puts its emission on the niche's room parts (refined_geometry: group niche_glow on two wall parts), so the niche gets no object row and no emitter row of its own. Whether to build the recess follows the run's instruction.

## Operations
Object-3D: back-project each such mask at its view's depth (`unproject` in `forkable/shared/cross_view_ref.py`) and compare its median world point with the wall face's plane, fitted to the `input_points` around it. A mask on the recess's faces (back, sill, head), behind the face, is the niche: record nothing for it. A mask standing clear of them is an item: record it.
In your report: "a lit wall niche at <x, z m>, its back <d> m behind the wall face, items on its sill: room, not an object".

When background is dispatched for it: build the recess as room parts. Cameras above see the back only below the head lip; take the head where camera rays cross the wall face.

## Check
`object_3d/instances.json`: no niche row, a row per item. After background: depth and normal `compare.py` in the niche's views improve (refined_geometry view 6: 0.819 → 0.987).

## When it does not apply
A shelf standing out from the wall (the glass shelf under the mirror). A lit window (Readings). A bright patch in a mirror: `artisan3d:reflection-detected-as-an-object`.

## Seen in
- ai_001_001 / refined_geometry — wall niche: filed to background (f-0001); 23 'glass shelf' detections dropped by world box and name; background built both niches (-X v24, view 6 matched 0.819 → 0.987; -Y head 1.2258 → 1.3219), held.
- ai_001_001 / gating_completeness — niche cavity: 22 'glass shelf' detections dropped, held; background merged the -X niche with window A's reveal, all 4 carves rolled back (e.g. 0.995 → 0.919), not held.
- ai_001_001 / background_rework — d007 'shelf' 0.50: 38 niche and ledge detections dropped; background raised the -Y head 1.2298 → 1.3099 (view 2 abs_rel 0.0184 → 0.0043), held.
