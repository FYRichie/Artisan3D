---
name: background
description: Background stage — the room as closed parts with real thickness, built in Blender on the input points, openings cut with an object's outline, exported to room.obj / parts.json / openings.json, checked by depth and normal error.
---

# background

**Done** when `background/room.obj`, `parts.json` and `openings.json` exist and every part is a
valid closed mesh. `stage_status.py --stage background` lists what is owed.

## What the room is made of
One Blender object per PART in the collection `room`: each wall, the floor, the ceiling, a reveal,
a niche's back, a built-in shelf — a closed solid with real thickness (a wall slab, not a plane).
Name a part `<kind>_<n>` (`wall_3`, `floor_1`, `ceiling_1`, `reveal_2`, or anything else for
`other`), or set its `kind` property. Parts may touch and overlap one another; each must be closed
on its own. Every window or door you can see through is an OPENING: a flat outline of the hole,
one object in the collection `openings` (property `kind`: window | door).

## Where to start
- `python artisan3d/tools/background/room_bounds.py`: the LIMIT box (nothing of the room
  lies beyond it) and the START box (the axis-aligned box whose planes carry the most measured
  wall). A room turned off the world axes has no start box (`fitted: false`).
- The `input_points` object is the measured surface: its vertices are world points, so a wall's
  plane is a fit to the points near it (numpy, inside `execute_blender_code`).
- The `recessed_in` objects (windows, doors) stand at the pose object-3d gave them: the room is
  cut to fit them.

## Cutting an opening
Project the window or door onto its wall and cut the wall with that outline:

```python
from artisan3d.forkable.background import outline_region
print(outline_region.project("large_barred_window", "wall_3"))   # -> object outline_large_barred_window
```
Give the outline thickness past both faces of the wall (Solidify), subtract it from the wall
(Boolean, Difference, Exact), and move the flat outline into `openings`. The wall stays closed. The
projection is an example: fork it when a surface needs another rule.

## Writing the room
```python
from artisan3d.tools.background import export_room
print(export_room.export())     # collections "room" and "openings" -> the three files
```
`invalid` names every part that is not a valid closed mesh and why (the files are still written,
and the part stays owed). `load_run` reads the files back the same way.

## Checking it against the input
Render depth and normals from the input cameras and compare each with the input maps
(`render_passes` and `compare.py`, in `shared`). A normal error near 180° is a face wound inward.
Before transformation the objects may not be placed, so furniture in front of a wall reads as room
error: decide each large error by looking (the photo and the input points), and fix only the room's.
