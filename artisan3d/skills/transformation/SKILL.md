---
name: transformation
description: Transformation stage — measuring what each object rests on and cuts into, choosing per object how to place it (by eye, cloud fit, MASt3R start pose, overlap solve, gravity), and recording the pose.
---

# transformation

**Done** when every object with a mesh has a pose recorded on its current mesh (`record_pose`).
`stage_status.py --stage transformation` lists what is owed.

## Every object starts posed
`load_run` puts each object at its row's `transform`: where it was built, or SAM 3D's estimate. An
object's local frame in Blender is its mesh file's, so its `matrix_world` IS its pose.

## What rests on what
```bash
python artisan3d/forkable/transformation/contacts.py --json '{}'
```
Measured on the meshes where they stand now (`gap_m` 0.02 by default) and written to
`transformation/scene_graph.json`: per object `rests_on` / `hangs_from` / `against` (target, gap,
share of rays), `nearest_below` (at any gap: how far a floating object is from what is under it),
`penetrates` (depth into each object or closed room part), and `frame.axis` — the axis its turn
keeps (up for a floor or a table, the wall's normal for a wall). Run it again after you move things.
It is an example: fork it when its rule misreads a case.

## Placing one object — choose per object
- **By eye in Blender**, over the photos and the input points: often enough for an object built
  on the points.
- **Cloud fit**: `forkable/transformation/fit.py --json '{"instance_id": "armchair", "rotate": "axis"}'`
  descends the distance from the observed points to the mesh. `cloud`: `mask` (the row's masks) or
  `near` (input points within `near_m` of the mesh; needs a start already close). A mask spills onto
  what is behind the object at its edges, which can pull the fit; fork it to erode the masks.
- **A start pose from far away** (a SAM 3D pose read from one view):
  `python artisan3d/tools/transformation/init_pose.py --id armchair` — MASt3R matches between
  the mesh and the photos, aligned by Umeyama. Needs a mask (`sam3.py ... --keep best --for armchair`).
- **Overlap and contact**: `forkable/transformation/physics.py --json '{"ids": ["teapot"]}'` pushes the
  objects out of what they cut into and onto their supports (from `contacts`). It takes the shortest
  way out: a body sunk past half a thin support's thickness leaves through its far side, so start it
  above. Its `penetrations` per pair shows a body wedged between others.
- **Gravity**, when the run asks for a scene that holds up in simulation: Blender's rigid body
  (the room and settled objects passive, the object active), a few seconds, then read the settled
  `matrix_world`.

`fit`, `init_pose` and `physics` print the new 4x4 (canonical→world); none writes the row. Set it
on the object's `matrix_world`, look, then record.

## Recording a pose
```bash
python artisan3d/tools/transformation/record_pose.py --id armchair --transform '[[...],[...],[...],[0,0,0,1]]'
python artisan3d/tools/transformation/record_pose.py --id armchair --transform transformation/init/armchair.json
```
or `--blender object_3d/blender/armchair` after `export_object.export("armchair")`. A pose must be a
rotation with uniform scale and a translation: a mirrored one is refused. The row is placed on the
mesh it carries now; a later new mesh leaves it owed again.

## Order
The room exists when you start, cut around the windows and doors at their object-3d pose: if you
move one, its opening has to move with it (background). Place what holds things before what it holds.
