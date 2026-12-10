---
name: planner
description: Planner — the stages, what each needs, dispatching one, and what comes back when it returns (completeness, the geometric and photometric readings over every view).
---

# planner

## The stages
| stage | agent (`subagent_type`) | needs | makes |
|---|---|---|---|
| object_3d | `artisan3d:object-3d` | the frames | every object's mesh and start pose |
| background | `artisan3d:background` | the `recessed_in` objects (windows, doors) with their mesh and pose | the room, its parts and openings |
| transformation | `artisan3d:transformation` | the meshes and the room | every object's pose |
| texture | `artisan3d:texture` | the meshes and the room | every unit's maps |
| lighting | `artisan3d:lighting` | placed, textured geometry | environment, sun, light sources |

The stages this run may use are `enabled_stages` in the run's `input.json`; a dispatch of any other,
or of a stage whose inputs are not on disk, is refused with why. Your stop is refused while an
enabled stage still owes work, and while the photometric reading misses a floor. A usual order: object_3d → background → transformation → texture →
lighting. Redoing a stage makes what was built on its output stale (texture
on a changed mesh, a pose on a changed mesh): that unit is owed again.

## A dispatch
One stage at a time. The prompt is the work: what to make or fix, the object, part or region, and
the view where you saw it. Each stage run has a clock (object_3d 60 min, background 30,
transformation 10 per object, texture 10 per unit, lighting 30 + 10 per light source); a stage
leaves complete, or when its time runs out with what it still owes.

## When a stage returns
Beside the stage's own report you get `[harness]` lines: whether the stage is complete now (and
how long it took), and the readings of the scene as it is on disk then:

- **geometry**, once object_3d, background and transformation are complete: depth (abs_rel,
  rmse, delta1 ...) and normal (mean, median angle ...) against the input maps;
- **photometric**, once all five are complete: PSNR, SSIM, LPIPS against the photographs.

Each comes as its means over the views and the path of its `views.json`: every view's numbers,
and beside it each view's difference images (and its render, photometric). Choose the views and
the numbers to look into; a mean hides one wrong object in a few views. The photometric means
carry floors: each reading says which it misses,
and a miss holds your stop. No stage is held by them: which stage to send
back, texture or lighting, is yours to decide from the views.

A reading that misses a floor also brings a judge's text on each view: an agent with no history,
shown only that reading's photographs beside their renders, lists the regions that differ on each
view. It comes back with the same thing until the render changes: that is yours to fix. Pass its words on in your dispatch, and
read `judge.txt` in each view's directory for the reading's text later.

Judge the numbers with the images, against what the request means. Every reading is listed in
`verification/readings.json`.

## Looking yourself
Through the Blender MCP: `load_run`, then `render_passes` from the input cameras and Read each
render beside its photograph (`shared`). A fault's cause is often a stage upstream of where it
shows: a texture blamed for a wall that is in the wrong place is background's.
