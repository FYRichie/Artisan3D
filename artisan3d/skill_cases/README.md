# skill_cases — one skill per recognized ambiguous case

Each `<case>/SKILL.md` (`artisan3d:<case>`): symptom, readings, operations, check, when
not, runs seen in. Every case comes from a run. No agent loads this README.

Tools are named by their path (`tools/<stage>/`, `forkable/<stage>/`).

Status: **held** = the procedure worked in at least one run; **not yet proven** = the case happened, the
procedure was never shown to work.

| case | ambiguity | stages | status |
|---|---|---|---|
| `backlit-blind` | material-lighting | Lighting, Texture | not yet proven |
| `blind-read-as-the-window-back` | geometry-material | Background, Object-3D, Transformation | held |
| `bright-spot-not-an-emitter` | material-lighting | Lighting | held |
| `bright-window-pane` | material-lighting, geometry-lighting | Lighting, Texture, Background | not yet proven |
| `chrome-fitted-matte` | geometry-material | Texture | held |
| `chrome-or-white-enamel` | material-lighting | Texture | not yet proven |
| `colour-from-a-neighbour` | geometry-material, material-lighting | Texture | held |
| `dark-band-on-an-object` | material-lighting | Texture | held |
| `dark-line-groove-or-paint` | geometry-material | Texture | not yet proven |
| `environment-through-shell-gaps` | geometry-lighting | Texture, Lighting, Background | held |
| `fits-shift-tone-across-units` | material-lighting | Texture, Lighting | held |
| `glare-baked-into-a-surface` | material-lighting | Texture | held |
| `glass-fitted-opaque` | material-lighting | Texture | held |
| `glowing-niche` | material-lighting, geometry-lighting | Lighting, Texture, Background | not yet proven |
| `light-ramp-on-a-surface` | material-lighting | Texture | held |
| `lit-recess-detected-as-an-object` | geometry-lighting | Object-3D, Background | held |
| `missing-fixture-that-is-dark-geometry` | geometry-lighting | Lighting, Transformation | held |
| `occluder-on-a-surface` | geometry-material | Texture | held |
| `reflection-detected-as-an-object` | geometry-material | Object-3D | held |
| `reflection-meshed-into-geometry` | geometry-material | Object-3D | held |
| `reflection-painted-into-a-mirror-or-chrome` | geometry-material | Texture | held |
| `sealed-shell` | geometry-lighting | Lighting, Background | not yet proven |
| `see-through-blamed-for-a-poor-fit` | geometry-material | Transformation, Object-3D | held |
| `thin-part-fused-with-a-neighbour` | geometry-material | Texture, Object-3D | not yet proven |
| `window-cut-charged-by-glass-depth` | geometry-material | Background | not yet proven |
| `window-painted-on-a-wall` | geometry-material, geometry-lighting | Texture, Lighting, Background | not yet proven |
