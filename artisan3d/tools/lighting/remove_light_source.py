"""`remove_light_source`: a unit stops being a light source.

    remove_light_source.py --unit brass_table_lamp

Drops the unit's row from lighting/lighting.json. Its glow files (lighting/<unit>/emission.png,
emission_mask.png, history/) stay on disk: nothing renders or measures a glow without a row, and
`add_light_source` writes a fresh full glow if the unit is added again.
Refused: a unit that is not a light source.
Prints JSON: {unit, removed, light_sources: [the units still emitting]} or {error}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from artisan3d.lib import lighting  # noqa: E402


def remove_light_source(unit: str) -> dict:
    if lighting.source(unit) is None:
        return {"error": f"{unit!r} is not a light source; light sources: "
                         f"{[r['object_id'] for r in lighting.sources()] or 'none'}"}
    after = lighting.drop_source(unit)
    return {"unit": unit, "removed": True,
            "light_sources": [r["object_id"] for r in after["light_sources"]]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unit", required=True, help="the light source's unit id")
    a = ap.parse_args()
    print(json.dumps(remove_light_source(a.unit)))


if __name__ == "__main__":
    main()
