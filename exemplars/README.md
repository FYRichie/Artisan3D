# exemplars

Starting points the stage agents copy and edit, as opposed to tools that do the work. Large or
third-party content is not in git: each folder has a script that fetches it.

## material/

Procedural PBR materials as Blender node graphs, for the texture agent (`artisan3d/skills/texture/SKILL.md`):
it appends one into its Blender scene, changes its inputs, and bakes it onto a unit with
`export_material`.

```bash
exemplars/material/download.sh            # ~1 min download + ~2 min conversion; needs Blender 5.1
```

| file | what | licence |
|---|---|---|
| `materials.blend` | Blender Studio's Essentials online materials: 36 node-graph materials (bricks, concrete, tiles, wood floors, fabric, leather, metals, glass, porcelain, ...), from Blender's `blender-assets` repository | CC0 1.0 |
| `infinigen2.blend` | 72 Infinigen 2 presets as Blender materials, "Infinigen2 - <preset>" (marble, granite, bricks, carpet, fabric, leather, paint, plastic, stone, wood grain and planks, scratched metal and wood) | BSD 3-Clause (Princeton University) |
| `infinigen2/` | the Infinigen 2 shader code they come from (`src/infinigen2/shaders` + `LICENSE`, pinned commit) | BSD 3-Clause |
| `procfunc/` | procfunc, the library that code is written in (`src` + `LICENSE.md`, pinned commit) | BSD 3-Clause |

In git: this README, `material/download.sh` and `material/convert_infinigen2.py`, which builds
`infinigen2.blend` by running procfunc inside Blender's own Python (a stub stands in for pandas,
and the socket names Blender renamed after 4.2 are mapped), so nothing is installed.

Baked to a unit's five maps (albedo, roughness, metallic, normal, transparency), a material keeps
its colour, gloss and relief; coat, sheen, subsurface and anisotropy are lost. The Blender Studio
metals are art-directed darker than measured metal: take a metal's colour from a measured value.
