"""`add_light_source`: make one texture unit a light source, emitting over its whole surface.

    add_light_source.py --unit brass_table_lamp
    add_light_source.py --unit ceiling_2 --group ceiling_panels

A light source is a texture unit (an object's instance_id or a room part's part_id) whose texture
is done: its glow lives on the unit's own atlas and UVs. Adding writes that glow FULL: every texel
of the atlas the UV mesh covers emits white (lighting/<unit>/emission.png, emission_mask.png, at
the atlas size), and the row {object_id, emission_map, emission_color [1, 1, 1],
emission_scale 1.0, group} goes into lighting/lighting.json, unsolved. Take away what does not
glow with `fill_region --channel glow --source unlit`; the intensity solve then writes the row's
colour and scale. Units sharing a --group share one solved intensity.

Adding a unit that already is a light source resets its glow to full and its row to unsolved.
Refused: an id that is no unit, a unit with no UV mesh yet (its texture is not done).
Prints JSON: {unit, kind, group, emission_map, emission_mask, texels, share, replaced} or {error}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import lighting, texture  # noqa: E402


def add_light_source(unit: str, group: str = "") -> dict:
    from artisan3d.tools.texture import select_region as sr
    try:
        kind = texture.kind(unit)
    except KeyError as e:
        return {"error": str(e)}
    if texture.read_mesh(unit) is None:
        return {"error": f"{unit} has no UV mesh yet ({texture.unit_dir(unit)}): its texture is not "
                         "done, and a glow lives on the unit's atlas"}
    try:
        H, W = sr.atlas_shape(unit)
    except FileNotFoundError as e:
        return {"error": str(e)}
    cover = sr.texels(unit)["mask"]
    if not cover.any():
        return {"error": f"{unit}'s UV mesh covers no texel of its {W}x{H} atlas"}
    replaced = lighting.source(unit) is not None
    glow = lighting.write_glow(unit, emission=np.ones((H, W, 3), np.float32), mask=cover)
    group = str(group or "").strip()
    lighting.put_source({"object_id": unit, "emission_map": glow["emission_map"],
                         "emission_color": [1.0, 1.0, 1.0], "emission_scale": 1.0, "group": group})
    return {"unit": unit, "kind": kind, "group": group, "emission_map": glow["emission_map"],
            "emission_mask": glow["emission_mask"], "texels": glow["texels"],
            "share": round(glow["share"], 4), "replaced": replaced}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unit", required=True, help="an object's instance_id or a room part's part_id")
    ap.add_argument("--group", default="", help="units sharing a group share one solved intensity")
    a = ap.parse_args()
    print(json.dumps(add_light_source(a.unit, a.group)))


if __name__ == "__main__":
    main()
