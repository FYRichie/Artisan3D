---
name: occluder-on-a-surface
description: "Texture: an object's silhouette, halo or colour smear in a wall, floor or ceiling albedo, where a bottle, towel, tub or blind stands in front of it in the frames — the object copied onto the surface by the backward warp, or a real marking of the surface."
---

# An object's smear on a room surface

Ambiguity: geometry-material · Status: held in refined_geometry, gating_completeness, background_rework; not on refined_geometry ceiling_4

## Symptom
In `albedo.png`: an object's outline (a bottle's body and neck, slat stripes, a black disc) where it stands in front in the frames, often fringed magenta or haloed.

## Readings
- **Geometry**: the backward warp put the object's colour on the plane where its instance mask missed and no placed mesh stood in the way (a mask's edge, an object with no instance or no placement, a grazing one-camera read).
- **Material**: a real marking, fixed in every frame, carrying the surface's grout or grid.

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") remove it: a copy flattened into the albedo lands wrong from the other cameras.

## Operations
Name the shape and where, normalised over the atlas (x across the wall, y down it; a box takes them as is): "bottle silhouette at x 0-1, y 0.65-0.86".

Remove the instance with a dilate; an op that leaves `covered_fraction` unchanged misses this surface: box the shape, or remove it as a region of the part (`select_region.py --unit <id> --name towel --view <v> --sam3 --text "towel"`, then `{"op": "remove_select", "mask": "<run>/texture/<id>/regions/towel.png"}`). Cut the shape only: the fill continues what stays seen.
```
python artisan3d/tools/texture/mask_surface_reference.py --part <id> --reset --ops '[{"op": "remove_instance", "instance_id": "bottle", "dilate_px": 20}, {"op": "remove_rect", "x0": 0, "y0": 0.655, "x1": 1, "y1": 0.86}]'
python artisan3d/tools/texture/fill_surface_reference.py --part <id> --prompt "<your prompt naming the pattern>"
```

## Check
`mask_overlay.png` shows the shape and its rim removed; a plain surface is filled with a prompt asking for a uniform field; a render beside the photos holds no ghost of it (`error_to_uv.py`).

## When it does not apply
A block carrying the surface's grout or motif tiles in every frame is material; boxing it takes that pattern too. An uncarved window or niche: `artisan3d:window-painted-on-a-wall`.

## Seen in
- ai_001_001 / refined_geometry — floor_1: `bathtub` dilate 12 plus a box, held. other_3: dilate 10 left halos; 20 plus a box, held. reveal_5, wall_1 (towel, no instance): boxed, held; boxing wall_1's cream block lost its motif squares. ceiling_4: `roller_blind` 0 texels, stripes stayed; not held.
- ai_001_001 / gating_completeness — wall_2: bottle, lamp, smears removed, held. floor_3: grazing hairlines boxed, held; mottling kept.
- ai_001_001 / background_rework — wall_17, wall_18, other_3, wall_2: niche items, a towel blob boxed, held.
