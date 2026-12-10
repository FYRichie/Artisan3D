---
name: window-painted-on-a-wall
description: "Texture, Lighting, Background: a wall's observation shows a window (frame, glass, sky or trees) on a plane with no hole, and removing it leaves little or nothing seen — an opening never cut, a picture that is the wall's material, or daylight taken for a glow on the wall."
---

# A window painted on a wall

Ambiguity: geometry-material, geometry-lighting · Status: procedure not yet proven in a run — the cut was declined in refined_geometry and never made in gating_completeness.

## Symptom
A room part's observed reference (`texture/<id>/observed/`) shows a window (frame, glass, view out) where `background/openings.json` lists no hole. On a reveal's back plane it is nearly all seen: removed, the seen share falls to 0 (38% → 0%), the fill refuses; kept, the panes are near-black albedo. Lighting: the solve suggests the window or `part:<wall>` as an emitter candidate; with no other hole, `estimate_hdri` refuses "this room is SEALED" (`artisan3d:sealed-shell`).

## Readings
- **Opening never cut** (geometry): sky or trees shift against the frame between views.
- **A picture** (material): fixed in its frame, lit like the wall; keep it seen.
- **A glow on the wall** (lighting): an emitter on the plane. Its emission stays fixed on the plane and has no direction, so it cannot draw the sun patches or blind stripes the frames show; daylight through an opening can.

## Operations
Texture (no window instance: `remove_rect`):
```
python artisan3d/tools/texture/mask_surface_reference.py --part <id> --ops '[{"op": "remove_instance", "instance_id": "<window id>", "dilate_px": 8}]'
python artisan3d/tools/texture/fill_surface_reference.py --part <id> --prompt "<your prompt naming the wall's pattern>"
```
Until the window is cut, the fill over the window is a placeholder; if the cut is declined, what the window costs there is read against the run's instruction. Nothing left seen: keep the observed start (a frame-margin fill is generated colour; another pass adds no seen texel) and report it:
In your report: "<id>: the frames see a window at <x, z m>; the unit is wall there" (seen <a>% -> <b>% without it).
When background is dispatched for it: cut the hole from the placed window's outline (`artisan3d:window-cut-charged-by-glass-depth`).

## Check
From disk: a `window` row in `background/openings.json` covering it.

## When it does not apply
Cut, a window object in it: its pane is left open (glass in it: `artisan3d:glass-fitted-opaque`).

## Seen in
- ai_001_001 / refined_geometry — wall_4, reveal_1, reveal_2: window tiled over, panes near-black; f-0049 filed to background, and f-0050 to lighting made the reveals emitters; the planner declined the cut ("a cut now reopens the whole scene") citing those emitters; not held.
- ai_001_001 / gating_completeness — wall_7: 38% → 0% seen without window_1 and roller_blind_2; a fill forced from a 7% frame margin shipped pink, metallic 0.72; glow "a dark, patterned map", then a flat pane; not held.
