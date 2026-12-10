---
name: fits-shift-tone-across-units
description: "Texture, Lighting: fits on many units move albedo one way under one light — tile and cloth lifted to ~0.99 white, items darkened to 0.1 with metallic up, or one colour cast — the solved light too dim, too bright or tinted there, the geometry around them, or each unit's own albedo."
---

# Many fits shift tone the same way

Ambiguity: material-lighting · Status: held in gating_completeness, background_rework — fits declined, cause never corrected

## Symptom
`fit.py` on unlike materials, under one solved light, moves albedo one way:
- too dim: albedo to ~0.99, hue lost (floor_1 [0.56,0.64,0.70] -> 0.98); error falls less.
- too bright: albedo toward 0.1, metallic up, the render before the fit clipped white; error falls far (soap_box 11.96 -> 1.33).
- tinted: one channel offset on neutral units (towel_ring +0.285 blue).

## Readings
- **Light**: the solve is off there; the fit has no exposure term, so albedo cancels it.
- **Geometry**: they sit inside the room's parts, e.g. an uncarved niche.
- **Material**: one unit's own albedo, moving alone.

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") the values of a fit that cancels the light stay out of the maps, however far the error fell.

## Operations
Texture: leave the values (the maps stay as they are) and name the light's sign (albedo down: too bright). Report it once:
In your report: "fits grey the niche's white tile" (view 6: wall_18 2.35->0.28, wall_20 2.41->0.22).
When lighting is dispatched for it: render rgb from view `<k>` and fork `compare.py` to report the render/frame brightness ratio inside the part's pixels (`wall:<part_id>` or `object:<id>`); find the source, solve again.

## Check
- `fit.py` on several units under the current `lighting/lighting.json`: one sign across materials.
- Lighting: ratio inside the part above 1 too bright, below 1 too dim.

## When it does not apply
One unit alone, or white units up hundredths (bathtub 0.986 -> 0.991, kept). One chrome or glass unit: `artisan3d:chrome-fitted-matte`, `artisan3d:glass-fitted-opaque`. A recess glowing, no fixture: `artisan3d:glowing-niche`.

## Seen in
- ai_001_001 / refined_geometry — towel_ring: +0.285 blue, "absorbed the blue ambient light"; kept (no decline tool then), not held.
- ai_001_001 / gating_completeness — floor_1, sponge, towel_1 to ~0.99, six niche items in an uncarved wall to 0.1: declined, held.
- ai_001_001 / background_rework — floor_1, wall_1/3/4 washed white, wall_18/20, other_3 greyed: declined, held; wall_21's warm cast kept twice, declined three times; the niche finding to lighting never filed.
