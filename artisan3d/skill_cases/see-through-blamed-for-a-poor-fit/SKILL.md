---
name: see-through-blamed-for-a-poor-fit
description: 'Transformation, Object-3D: a glass or mirror object sits on its mask but its cloud fit (align_rms_m) stays far above target, blamed on "the depth sees through the glass" or "the mirror depth reads the reflected room" — depth behind the surface, or a few mask pixels spilled onto the far background.'
---

# A poor fit blamed on see-through glass

Ambiguity: geometry-material · Status: held in refined_geometry for glass_shelf and cup (not bottle_2); gating_completeness and background_rework froze the shelf unmeasured.

## Symptom
A glass shelf, cup or mirror sits on its mask, yet its cloud fit (then `cloud_fit`, now `fit.py`'s `align_rms_m`) stays at 0.07–0.46 m, far above the contract's target (0.05 in these runs), whatever the pose. The report blames see-through or reflection.

## Readings
- **Behind the surface** (transmission, specular reflection): the frame depth lies past the placed mesh over most of its footprint, in every view.
- **Mask spill** (segmentation): a few far pixels off the mesh's footprint at one view's mask edge, or one view's whole mask that the other views do not support (a grazing view). The fit is an RMS, so a few pixels set it: 5 cup pixels took view 9 from 0.005 to 0.126.

The run's instruction says what a remaining misfit costs.

## Operations
Fork `forkable/transformation/fit.py` as `$OUTPUT_DIR/forks/split_cloud.py`. Per mask view: back-project the mask (`unproject` in `forkable/shared/cross_view_ref.py`); a pixel is far when its distance to the posed mesh is above 5 cm (`lib/distance.py` `unsigned_m`, mesh from `lib/scene.py` `world(row)`); split the far pixels into behind (the camera ray hits the mesh: `distance.ray_hits`) and off the footprint (no hit). Return the shares, the far pixels' box, and the RMS without them (`fit.align_loss`).
```bash
python artisan3d/tools/shared/sandbox.py -- python $OUTPUT_DIR/forks/split_cloud.py --json '{"instance_id": "glass_shelf"}'
```
Spill: mask that view again without the far pixels (`sam3.py --view 9 --box X1 Y1 X2 Y2 --keep best --for glass_shelf` replaces its mask there), then fit again.
In your report: "glass_shelf fit held up by view 9: 50 of 1308 px sit 1.57 m off (behind 0-3%)".
Behind: report the shares.
Look at the view the fork names over the photo, with the mesh's depth `compare.py`d against the input there.

## Check
After the new mask, `fit.py`'s `before.align_rms_m` agrees with the fork's value without the far pixels (shelf: 0.112 → 0.009).

## When it does not apply
- Far points in every view, and the outline is off in the views that agree with each other: a wrong pose.
- Behind on most of the footprint in every view: real see-through.
- The mesh carries the reflection: `artisan3d:reflection-meshed-into-geometry`.

## Seen in
- ai_001_001 / refined_geometry — glass_shelf: "the depth sees through", measured 50 spilled pixels (f-0013), froze at 0.009; cup: 5 stray pixels (f-0017), 0.017; held. bottle_2: "mostly background", unmeasured, retired at 0.1065; not held.
- ai_001_001 / gating_completeness — mirror: cloud median on the glass, view 8's whole mask "a segmentation error", no finding, 0.459; glass_shelf unmeasured, 0.136; not held.
- ai_001_001 / background_rework — glass_shelf: "reads the wall behind it", unmeasured, 0.119; not held.
