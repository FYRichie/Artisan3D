---
name: object-3d
description: Object-3D stage — which things are objects, building one in Blender or generating it with SAM 3D, recording it in instances.json, copies, fixing a wrong detection.
---

# object-3d

**Done** when every row of `object_3d/instances.json` has a valid mesh in canonical space and a
pose (`transform`). `stage_status.py --stage object_3d` lists what is owed.

## Which things are objects
An object is what you could lift out or unscrew and still have the same room: furniture, lamps,
plants, rugs, cushions, things on shelves. A window (its frame, sash, bars and grille) and a door
are objects too, recorded with `--recessed-in true`: the room is cut to fit them. Leave a window's
pane open, with no glass, and a door's glass panel too: light from outside then reaches the room
directly, where a pane blocks every shadow ray through it and leaves the room dark and noisy in a
render. Glass that outside light does not pass through (a shelf, a cup, a vase) is built. The walls, floor, ceiling, niches,
built-in shelving and trim are the room (background). A mirror or picture flush in a wall is an
object when it has its own frame or edge; paint or a pattern on the wall is the wall's texture.

## Two ways to make one

**Build it in Blender** when it is made of simple parts — panels, bars, frames, a lattice, a
table. Model it on the input points, seen through the cameras that see it, as one closed mesh
(join and union the parts), named by its instance id. Then:

```python
from artisan3d.tools.object_3d import export_object
print(export_object.export("wooden_table"))     # -> object_3d/blender/wooden_table/
```
```bash
python artisan3d/tools/object_3d/record_object.py --id wooden_table --label "wooden table" --blender object_3d/blender/wooden_table
```
The mesh is put into SAM 3D's canonical frame (+Y up, centred, largest side 1) and the row's
transform puts it back where you built it.

**Generate it with SAM 3D** when the shape is complex — curved furniture, a plant, a sculpted lamp:

```bash
python artisan3d/tools/shared/sam3.py --view 3 --text "armchair" --keep best   # Read the overlay
python artisan3d/tools/object_3d/sam3d.py --view 3 --mask <mask_path> --name armchair
python artisan3d/tools/object_3d/record_object.py --id armchair --label "armchair" --sam3d object_3d/sam3d/armchair
```
SAM 3D sees one image: give it the view where the object is largest and least hidden, with a mask
that holds the object and nothing else (a `--box` or `--point` prompt when the text grabs a
neighbour). It takes a minute or two. Its pose is read from that one view and is often off by
tens of centimetres; transformation refines it.

## Looking at it
`load_run` loads every recorded object at its pose. A SAM 3D result not yet recorded, with its
canonical axes (+Y up) turned into Blender's (+Z up) so an edit exports in the right frame:

```python
import bpy, json; import numpy as np; from mathutils import Matrix
r = json.load(open("<run>/object_3d/sam3d/armchair/result.json"))
V, F = load_run.read_obj(r["mesh_path"])
V = np.c_[V[:, 0], -V[:, 2], V[:, 1]]                       # canonical -> Blender local axes
ob = load_run._mesh_object("armchair_sam3d", V, F, bpy.data.collections["objects"])
ob.matrix_world = Matrix(r["canonical_to_world"]) @ Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))
```
Look at it
through each camera that sees it, over the photo: render the camera with only the object visible
and a transparent film, and lay it over the frame (or compare its depth with `compare.py`).

## Editing a SAM 3D mesh
SAM 3D's mesh is usually right in most of its parts and wrong in a few places: a leg too thick or
missing, the gap between two parts filled in, a proportion off, a lumpy surface. Fix those places on
its mesh, the way an artist cleans up a generated or scanned model; an object rebuilt from boxes
loses everything SAM 3D got right. Load it as above and view it over the input points, then:

| What is wrong | In Blender |
|---|---|
| a proportion (too wide, too tall, leaning) | Lattice or Simple Deform (taper, bend) modifier; scale a vertex group with proportional editing |
| the surface off the input points | move a vertex group toward them: Laplacian Deform with pinned handles, or geometry nodes (Sample Nearest on the input points, Set Position) within a short distance |
| a gap filled in (between legs, under an arm) | Boolean difference with a box or cylinder; Bisect; Knife Project from an input camera |
| a thin part missing (a leg, a rail) | add a primitive and union it with a Boolean |
| lumps and noise | Smooth, Corrective Smooth or Laplacian Smooth; Voxel Remesh, then Decimate |

Record SAM 3D's result first (`--sam3d`; the row keeps its mask through later changes). After
editing, apply the modifiers, keep it closed (Valid meshes, below), and record it again from
Blender:

```python
print(export_object.export("armchair_sam3d"))       # -> object_3d/blender/armchair_sam3d/
```
```bash
python artisan3d/tools/object_3d/record_object.py --id armchair --label "armchair" --blender object_3d/blender/armchair_sam3d
```

## Copies
A repeated object (four identical chairs) is built once: duplicate its Blender object (same mesh),
place the duplicate, export it, and record it as a copy — it shares the original's mesh file:

```bash
python artisan3d/tools/object_3d/record_object.py --id chair_2 --copy-of chair_1 --blender object_3d/blender/chair_2
```
When the original's mesh changes, its copies follow it.

## Changing or removing a row
`record_object.py --id X` with no mesh changes only the fields given (`--label`, `--recessed-in`,
`--notes`); with a mesh it replaces the mesh and leaves the row unplaced. A detection that is not
an object (a "mirror" that is a pattern on the wall) is removed:
`python artisan3d/tools/object_3d/remove_object.py --id alcove_mirror` (refused while
copies of it exist). A new id is remove + record.

## Valid meshes
`record_object` refuses a mesh that is not closed, has non-manifold edges, degenerate or
duplicate faces, or inconsistent winding, and says which. In Blender: Merge by Distance, Recalculate
Outside, fill the holes, and union overlapping parts with a Boolean.

## Cross-view matching
`forkable/object_3d/project_instance.py --json '{"src_view": 0, "mask_path": "<mask>", "dst_view": 4}'`
carries a mask into another view through the depth: where the same object should be there
(`predicted_bbox`, which you can pass to `sam3.py --box`) and how much of it is hidden.
