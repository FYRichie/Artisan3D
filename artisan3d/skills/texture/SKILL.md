---
name: texture
description: Texture stage — every object and room part gets its PBR maps on its own UVs: a first material (Trellis2 for an object, the observed reference + FLUX fill for a room part, or a Blender material baked with export_material — for a repeating pattern, authored from what read_period measures), then regions selected and filled, shading taken out, values fitted against the solved light.
---

# texture

**Done** when every unit — each object and each room part — has its maps on its current mesh:
albedo, roughness, metallic, normal, plus transparency for an object. `stage_status.py --stage
texture` lists what is owed. A unit's files (`texture/<unit>/`, the UV mesh, `built_on.json`) are
`lib/texture.py`'s; every tool below writes them, and `load_run` puts them on the Blender material.

## The material is reflectance only
The albedo is the surface's own colour, never the room's light: no shadow, highlight, sun patch or
reflection painted into it. Transparency is the transmission weight, never alpha. A window's pane
is left open (no glass), so it gets no transparency map to fake one.

## A unit's first material — choose per unit
- **An object, from a photo:** `python artisan3d/tools/texture/trellis2.py --id armchair
  --view 3` — Trellis2 on the view where the object is largest and least hidden (two minutes).
  Read `trellis_input.png`: the cut-out it was given.
- **A room part, from what the cameras saw:**
  `python artisan3d/tools/texture/prepare_surface.py --part wall_3` warps every
  inverse-rendered frame onto the part's atlas (`observed/`, coverage = the texels a camera saw);
  `mask_surface_reference.py --part wall_3 --ops '[...]'` removes what is not the wall (an object's
  smear, a highlight, a sun patch; `mask_overlay.png` shows the seen set, magenta = the views
  disagree there, often a fine pattern that is still the wall); then
  `fill_surface_reference.py --part wall_3 --prompt "..."` keeps every seen texel and generates the
  rest with FLUX.1-Fill (five minutes). The prompt says the material, its pattern, scale and
  orientation, and what it must not hold. One that continued a tile band well: "Seamless, strictly
  periodic, tileable repeating base color texture of blue and white glazed diamond tiles. Continue
  the existing pattern's structure, scale and orientation. Match the existing texture's overall hue
  and brightness. No lighting, no shading, no shadows, no highlights, no gloss, no stains, no dirt,
  no text." Ask a plain painted wall for a uniform field; asked of planks it flattens them. Each fill
  is kept under `fills/NNN/`: return to one with `fill_region.py --unit wall_3 --region all
  --source maps --params '{"dir": "<run>/texture/wall_3/fills/002"}'`.
- **Any unit, built in Blender:** give its object a material (your own nodes, or one appended from
  the exemplars below), then bake it onto the unit's UVs:
  ```python
  from artisan3d.tools.texture import export_material
  print(export_material.export("wall_3", res=2048))
  ```
- **A room part with a repeating pattern (tiles, a lattice, a printed repeat), authored by you:**
  worth it where the observed reference comes out soft or smeared (the views land a fine pattern
  centimetres apart, and the fill guesses the rest): a pattern drawn from one view's measurements
  is usually much cleaner. A plain or irregular surface keeps the observed reference.
  `python artisan3d/forkable/texture/read_period.py --json '{"part": "wall_2", "box_m":
  [null, 1.5, null, 2.2]}'` rectifies the part out of the one view that sees it best (a mean over
  views blurs a fine pattern) and returns the repeat, the lattice, the mean cell, the main colours,
  the bands where the pattern changes, and `mapping`. Open photo.png first: its labels are the
  `box_m` coordinates (with the returned `angle_deg` passed back), so read one band at a time
  off it, and keep sun patches and shadows out of the box. Then write the material in Blender from
  what it measured, either as nodes or as a program that draws one cell (numpy / PIL, cell_m in
  size) used as a repeating image texture, on the cell coordinates `mapping` gives:
  ```python
  mp = result["mapping"]                 # read_period's result
  nt = mat.node_tree
  pos = nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"]          # world position
  def cell_coord(axis, offset, size):                                      # (P·axis - offset) / size
      dot = nt.nodes.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"
      dot.inputs[1].default_value = axis; nt.links.new(pos, dot.inputs[0])
      m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY_ADD"
      m.inputs[1].default_value, m.inputs[2].default_value = 1 / size, -offset / size
      nt.links.new(dot.outputs["Value"], m.inputs[0]); return m.outputs[0]
  st = nt.nodes.new("ShaderNodeCombineXYZ")
  nt.links.new(cell_coord(mp["u_axis"], mp["u_offset_m"], mp["cell_m"][0]), st.inputs[0])
  nt.links.new(cell_coord(mp["v_axis"], mp["v_offset_m"], mp["cell_m"][1]), st.inputs[1])
  img = nt.nodes.new("ShaderNodeTexImage"); img.image = bpy.data.images.load("<your cell png>")
  img.extension = "REPEAT"; nt.links.new(st.outputs[0], img.inputs["Vector"])
  ```
  The bands of one part (a dado under a field) are one material whose nodes switch on height
  (P·v_axis), or one bake per band (`export_material` with out_dir) filled into its region
  (`fill_region --source maps`). The colours it reads hold the room's light: take them as
  relative, and the values from `fit` once the light is solved.

## Exemplars: procedural materials
`exemplars/material/materials.blend` (in the repo) holds Blender Studio's procedural
materials (CC0): Bricks (Regular, Natural, Cobblestone), Concrete (Clean, Panels), Tiles (Regular,
Alternating, Checkered, Terracotta), Wood - Plywood, Wooden Boards (Strip, Herringbone,
Basketweave), Fabric (Canvas, Denim, Knitted, Linen, Mesh), Leather, Metal (Brushed, Chrome,
Galvanized, Gold, Tinged Bronze, Rough, Rusted, Pattern), Glass, Glass - Frosted, Porcelain,
Plastic, Paper, Clay. Each is one node group: change its inputs (sizes, colours, seed) in Blender.
Their metal colours are darker than measured metals: set a metal's colour from its measured value.
`exemplars/material/infinigen2.blend` beside it holds 72 more (Infinigen 2, BSD-3),
named "Infinigen2 - <preset>": marble (white, gray, black, navy, gold, ...), granite, terrazzo-like
gravel concrete, smooth stone, bricks (painted, masonry, checkered, ...), carpet, fabric, leather,
paint (bumps, spots, strokes), plastic, wood grain and wood planks (blonde, brown, varnished, ...),
scratched metal and wood. They read object coordinates; append them the same way.
```python
import os, artisan3d
P = os.path.join(os.path.dirname(os.path.dirname(artisan3d.__file__)), "exemplars/material/materials.blend")
with bpy.data.libraries.load(P, link=False) as (src, dst):
    dst.materials = ["Tiles - Regular"]
obj.data.materials.clear(); obj.data.materials.append(bpy.data.materials["Tiles - Regular"])
```
A pattern scales with the object's coordinates; check it against the photo before you bake.

## Working on a region
- `select_region.py --unit sofa --name cushion --view 3 --sam3 --text "seat cushion"` (or `--box`,
  `--point`, `--mask <png>`): the pixels picked in an input view, carried onto the atlas
  (`regions/<name>.png`). Only what that view sees is taken: add another view with `--op add`.
- `fill_region.py --unit sofa --region stain --source clone --params '{"from": "clean_seat"}'`;
  `--source soften` (a seam), `--source maps --params '{"dir": "/tmp/shade"}'` — a material for one
  region: give the object that material in Blender and bake it on the unit's own UVs with
  `export_material.export("lamp", out_dir="/tmp/shade")` (maps only; the unit is untouched). Each
  fill keeps the maps it replaced under `history/<n>/`.
- On a tiled part, before a clone, snap the patch to whole repeats:
  `forkable/texture/snap_to_period.py --json '{"unit": "wall_6", "source": "band_src", "target": "band_gap"}'`.
- Shading painted into the albedo: `forkable/texture/delight_region.py --json '{"unit": "sofa",
  "view": 3, "marks": {"lit": [[0.4, 0.3]], "shadow": [[0.4, 0.7]], "protect": [[0.8, 0.5]]}}'` —
  lit and shadow on the SAME material, protect on a real dark colour; written only if the albedo
  tracks the fitted shading less.
- `forkable/texture/relief.py` remakes a room part's normal from its albedo's detail.

## Values against the solved light
Once `lighting/lighting.json` holds a result,
`python artisan3d/tools/texture/fit.py --unit sofa --parts cushion,frame` measures, per part
and per map, `out = a * map + b` against the photographs and returns a, b, each map's mean before
and after, and the re-rendering error before and after. It writes nothing: take the values into
your maps (or your Blender material) only when they read as the material: `fit.transfer(unit, result)` gives the maps with them applied (keep the maps you want, then `texture.write_maps`). A sharp reflection that
lands a few pixels off costs more than a flat average, so chrome can fit to grey plastic: look at
its picture before you take a value.

## Before you call a unit done
Render it in Blender from the input cameras beside the photos (`load_run`, then `render_passes`
with `rgb`): colour, gloss, pattern, and no light or shadow painted in. `forkable/texture/error_to_uv.py
--json '{"unit": "sofa", "renders": "<dir of view_NNN/rgb.png>"}'` carries |render − photo| onto
the unit's atlas, to see where on the texture it disagrees.
