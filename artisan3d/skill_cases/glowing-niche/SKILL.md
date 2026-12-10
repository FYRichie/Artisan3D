---
name: glowing-niche
description: "Lighting, Texture, Background: a recessed shelf niche is far brighter than the tile around it, brightest at its head and falling off down its back — a light hidden in the niche head, the niche's faces emitting, or a bright albedo lit by spill."
---

# A niche that glows

Ambiguity: material-lighting, geometry-lighting · Status: procedure not yet proven in a run — background_rework's head strips came closest but rendered blown white; gating_completeness had no niche to light.

## Symptom
In the frames a niche reads as a lit box: brightest along its head, falling off down the back and sill, items inside lit from above. The solve's residual lands there. Texture may see "a saturated pure-white rectangle exactly where the frames show the glowing lit niche".

## Readings
- **Hidden source** (lighting): a strip built into the niche head, out of every camera's sight; the fall-off from the head is its light on the niche's own faces.
- **Emitting faces** (lighting): the back itself glows: even brightness over the back, no fall-off.
- **Bright albedo** (material): white tile lit by spill; no brighter than white tile beside a lamp.

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") emission goes where the light is produced, on geometry the room has; a source with no mesh goes in the report, never an analytic light.

## Operations
Niche built: the head face is the light source, not the back, grouped with the niche's twin. It starts glowing whole; keep the glow on the strip, take it off the rest:
```
python artisan3d/tools/lighting/add_light_source.py --unit <head> --group niche_strips
python artisan3d/tools/texture/select_region.py --unit <head> --name not_strip --view <v> --mask <the head's pixels outside the strip in view v>
python artisan3d/tools/texture/fill_region.py --unit <head> --channel glow --region not_strip --source unlit
```

Niche not built: no emitter.
In your report: "a glow at <x, z m> with no surface under it to carry the emission".
When background is dispatched for it: carve the recess (`artisan3d:lit-recess-detected-as-an-object`). Texture: the niche back's white is light, not albedo; over-lit fits there are `artisan3d:fits-shift-tone-across-units`.

## Check
After the solve, render rgb from the views of `wall:<back>` and `compare.py` each: the niche's `diff_path` dark, the fall-off from the head, not flat white.

## When it does not apply
- Even brightness over a pane with the view out: `artisan3d:bright-window-pane`.
- A bright patch that moves between views: `artisan3d:bright-spot-not-an-emitter`.

## Seen in
- ai_001_001 / refined_geometry — both niche backs (part:wall_9, part:wall_11) made emitters, "lit from a hidden source, the glow seen on this surface", group niche_glow at 0.68; texture: "a white emitter cannot match any darker pixel"; not held.
- ai_001_001 / background_rework — niche heads (part:other_2, part:other_4) as "concealed LED strip" emitters, group niche_strips at 11.89; VERIFY: "blown to flat white"; niche tile fits over-lit and declined; not held.
- ai_001_001 / gating_completeness — no niche built (carves rolled back), nothing could emit; texture: "niche light baked into the albedo", never removed; not held.
