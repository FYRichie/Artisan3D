---
name: thin-part-fused-with-a-neighbour
description: "Texture, Object-3D: a thin object (towel ring, towel rail) looks meshed together with what hangs on it or shows behind it (a slab under the ring, panels between rungs), so one unit seems to hold two materials — a neighbour carried in the mesh, or the object's own form seen edge-on."
---

# A thin object looks fused with its neighbour

Ambiguity: geometry-material · Status: procedure not yet proven in a run — background_rework looked only edge-on; in gating_completeness the face-on look was taken and read as filled after the work order said so; nothing filed.

## Symptom
A ring or rail shows a second part: "a long vertical slab hanging from it, which is the towel cloth", "filled panels between the tubes", "a solid egg-shaped blob". A fit taking metallic 0.99 → 0.011 gets read as "averaged fabric and chrome".

## Readings
- **Neighbour in the mesh (geometry).** The mask took the towel or the wall between rungs; SAM3D meshed it. Face-on, faces fill the opening. When the neighbour is also its own object in `object_3d/instances.json`, the scene holds it twice.
- **Own form, edge-on (one material).** A ring edge-on is a bar; rungs seen along the rail stack into one oval. Face-on, it is open.

Under an instruction to reproduce the photographs (or a sim-ready one), cloth on a chrome ring's loop and a duplicated towel are both wrong.

## Operations
Render the unit alone from two directions 90° apart (a flat object is face-on in one), with a bright area light behind it and a point light in front, so a gap shows bright; beside it the photo from its source view. Read the opening from the picture: the light between the parts means open, whatever an earlier note or work order says.

Opening clear: the region named as the neighbour (e.g. 'towel') is the object's own loop; clone the object's material back onto it:
```
python artisan3d/tools/texture/select_region.py --unit <id> --name ring --view <v> --sam3 --text "chrome ring"
python artisan3d/tools/texture/fill_region.py --unit <id> --region towel --source clone --params '{"from": "ring"}'
```
Before naming a second material on a thin object, render it face-on.

Opening filled: report it.
In your report: "<id>: faces in the opening carry <neighbour> face-on; no material of the unit belongs there", with that render.
When object_3d is dispatched for it: Read the mask SAM3D was given (`result.json` `mask_path`) over its frame. Mask again without the neighbour (`sam3.py --box` / `--point`) and run `sam3d` from a clean view, or build the ring or rail in Blender from bars (simple parts), then `record_object`.

## Check
A face-on render made now: no faces in the opening.

## When it does not apply
Neighbour in the mask only, mesh clean: nothing to file. A matte fit on a correct mesh: `artisan3d:chrome-fitted-matte`.

## Seen in
- ai_001_001 / background_rework — towel_ring_1: edge-on ring read as towel; its "towel" region (49.3%) is the whole loop, now cloth; the mesh an open ring; not held.
- ai_001_001 / gating_completeness — heated_towel_rail: the face-on t000p+15 look shows background between the drops, but its note says "the space between the drops is filled slab", as the work order had said; nine blades, gaps open; not held.
- ai_001_001 / refined_geometry — heated_towel_rail: "8.5% of its view-8 mask points are wall between the rungs", cloud_fit 0.126; mask only, nothing filed; not held.
