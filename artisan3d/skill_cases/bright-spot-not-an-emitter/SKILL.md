---
name: bright-spot-not-an-emitter
description: "Lighting: a bright or clipped spot in the frames (a mirror, drain, bottle, white sill or reveal, a sun patch) or a solve's bright residual on a room part — an emitter, a specular highlight on a glossy surface, or a high-albedo surface under strong light."
---

# Bright, but not a light source

Ambiguity: material-lighting · Status: held in gating_completeness, refined_geometry, background_rework

## Symptom
How much of a unit clips in the frames (share of its pixels ≥ 250) does not tell a bright spot from a lamp: background_rework's drain 0.21, mirror 0.035, lit sconces 0.034–0.041. A solve's residual (`lighting/solve/<n>/view_NNN/residual.png`, blue = the frame brighter) lands on a room part.

## Readings
- **Emitter**: bright from every view; lights what is near it.
- **Specular highlight**: a source reflected in a glossy surface; moves between views.
- **Lit surface**: high albedo under strong light; stays put, shaped like the opening the light came through.

Choose by the run's instruction. Under the default ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") only what the frames show giving light emits; a glow elsewhere takes light from the real source.

## Operations
Add what the frames show giving light (fixtures of one type in one group); leave the rest out and say in your report why each bright one is not a source:
```
python artisan3d/tools/lighting/add_light_source.py --unit wall_sconce --group sconces
```
Look: the frames that see it (`select_views.py --target object:<id>`); a room part: render rgb from the views that see it and `compare.py` each (`shared`).
A light: add it. Otherwise no source; one added in doubt comes out:
```
python artisan3d/tools/lighting/remove_light_source.py --unit wall_4
```

## Check
- A patch no brighter in the rgb `diff_path` than the rest of a view that is too dim overall is light missing room-wide, not this patch's (gating_completeness, wall_4: the view at 0.54–0.60 of the frame's brightness).
- Glossy object, after a solve: its render shows the highlight where the photo has it, with no emission; if not, see `artisan3d:chrome-fitted-matte`.
- A later solve's residual there again: the same lit patch; it stays out.

## When it does not apply
A fixture seen giving light: the frosted-globe wall lamps, declared in every run. A surface lit by a source no frame shows (`artisan3d:glowing-niche`), or passing light through (`artisan3d:backlit-blind`, `artisan3d:bright-window-pane`), stands in for its source.

## Seen in
- ai_001_001 / gating_completeness — part:wall_4: forced back by a solve residual; NOT_EMITTER (lit reveals, sill, sun patches), held.
- ai_001_001 / refined_geometry — mirror, sink, tub: left out at triage ("bright only by reflection or albedo"), held.
- ai_001_001 / background_rework — mirror, drain, bottles: left out at triage ("speculars"), held.
