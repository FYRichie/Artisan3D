---
name: chrome-fitted-matte
description: "Texture: a reflectance fit takes chrome or a mirror matte (metallic falls from ~0.99, roughness rises, albedo whitens) where the frames show the room reflected in it — a sharp reflection a few pixels off that the re-rendering error punishes, or a real satin finish."
---

# A fit turns chrome matte

Ambiguity: geometry-material · Status: held in gating_completeness, background_rework

## Symptom
On chrome or a mirror, `fit.py` moves metallic down (0.99 → 0.31) or roughness up (0.02 → 0.39), often whitening the albedo, for a nil (4.759 → 4.754) or large (0.362 → 0.241) error gain. In the fit's picture (frame | before | after) the unit after is a matte blur where the frame shows the room.

## Readings
- **Chrome, reflection misplaced (geometry).** A sharp reflection a few pixels off is counted wrong twice, where it is and where it belongs; a flat average costs less.
- **Satin or brushed metal (material).** The frames show soft highlights and no legible room; metallic stays high.

Under the default instruction ("rebuild the room the frames show, so renders from the input cameras reproduce the photographs") chrome the frames show stays chrome.

## Operations
`fit.py` writes nothing: read each map's `mean_before -> mean_after` and take only the maps that read as the material. Chrome keeps its metallic and roughness; take the albedo when it reads right (whitened: leave it too), in Python outside Blender:
```python
from artisan3d.lib import texture
from artisan3d.tools.texture.fit import transfer
arrays = transfer("faucet", result)                 # result: fit.py's JSON
texture.write_maps("faucet", {"albedo": arrays["albedo"]})
```
A nil gain is no reason to take a value: faucet_1 kept 0.99 → 0.84, and the next fit started there.

Look: render the unit from an input camera the fit used, under the solved light, then with the sun or lights moved; say what moved.

## Check
Metallic and roughness read as before the fit; with the light moved the reflections shift. Under placed lights alone a mirror reads near-black (a dark surround).

## When it does not apply
- A satin sheen in the frames: a fit keeping metallic high may be right (background_rework towel_ring_1: read as satin; untested).
- A reflection that stays put when the light moves: `artisan3d:reflection-painted-into-a-mirror-or-chrome`.
- Every unit's fit shifting one way: `artisan3d:fits-shift-tone-across-units`.

## Seen in
- ai_001_001 / refined_geometry — basin_tap, tub_tap, towel_ring: no decline tool; shipped at metallic 0.49, 0.36, 0.05, two after a reset and a mirror re-fill; not held.
- ai_001_001 / gating_completeness — faucet, faucet_1, towel_ring ("a flat grey average beats a reflection that lands a few pixels off"), towel_ring_1, mirror: declined, held.
- ai_001_001 / background_rework — basin_tap ("gain of 0.006 rmse is a misplaced reflection"), bathtub_mixer_tap, bathtub_drain, towel_ring, towel_ring_1, mirror, glass_shelf brackets: declined, held.
