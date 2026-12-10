---
name: backlit-blind
description: "Lighting, Texture: a roller blind in a window glows cream in the frames but renders dark, brown or olive, or its solve scale runs far past every other source — a fabric passing daylight, an emitter standing in for that daylight, or a reflective fabric lit from the room."
---

# A blind glowing in a window

Ambiguity: material-lighting · Status: procedure not yet proven in a run — one blind still renders olive.

## Symptom
A translucent blind inside the opening, as bright as the sky in the panes beside it, often banded. It renders near black, brown or olive. Alone in its group, it solved hundreds of times every other source (854).

## Readings
- **Transmitter**: daylight through the fabric; holds where the render lights it from behind (panes beside it render bright).
- **Emitter stand-in**: emission in place of that daylight, where they render dark.
- **Lit fabric**: room-lit, as bright as the walls near it.

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs"): transmitter where daylight reaches it, else stand-in. A relightable room needs the transmitter.

## Operations
Render rgb from the views that see it (`select_views.py --target object:roller_blind`) and `compare.py` each.

Transmitter: no light source on it. In your report: "roller_blind renders opaque; frames show daylight through it".
When texture is dispatched for it: transparency above 0, both faces (Transmission Weight in its Blender material, baked with `export_material.export("roller_blind")`).

Stand-in: a light source grouped with what passes the same daylight, its glow taken off the roll bar and hem:
```
python artisan3d/tools/lighting/add_light_source.py --unit roller_blind --group window_A
python artisan3d/tools/texture/select_region.py --unit roller_blind --name roll_bar --view <v> --sam3 --text "roller blind bar"
python artisan3d/tools/texture/fill_region.py --unit roller_blind --channel glow --region roll_bar --source unlit
```
Not yet run: evenly spaced bands across the fabric are its pattern, a glow baked from a Blender material (`export_material.export("roller_blind", out_dir="/tmp/blind_glow")`, then `fill_region.py --channel glow --region all --source maps --params '{"dir": "/tmp/blind_glow"}'`).

## Check
The rgb `diff_path` over the blind no longer bright, the render not the darker side; no scale hundreds of times the others'. Which face emits: render it from both sides.

## When it does not apply
A white reveal as bright as the walls: `artisan3d:bright-spot-not-an-emitter`. A fit taking transparency to ~0: `artisan3d:glass-fitted-opaque`.

## Seen in
- ai_001_001 / refined_geometry — roller_blind_1: 854 alone, then grouped into window_A (0.77 at the last solve). roller_blind: refused, dark brown (f-0061), a fit took transparency 0.3 to ~0; not held.
- ai_001_001 / gating_completeness — "lit translucent fabric, not lights", then "dark opaque brown"; roller_blind_2 emitter (4.1), roller_blind refused, khaki; not held.
- ai_001_001 / background_rework — "a backlit translucent blind looks, not a white wall catching light"; both blinds 3.86 in daylight_blinds; one olive, emissive face unresolved; not held.
