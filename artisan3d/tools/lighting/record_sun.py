"""`record_sun`: your decision on the sun — its direction, angular diameter and irradiance, or that
there is none. Writes `env.sun` in lighting/lighting.json (through `lib/lighting.set_sun`).

    record_sun.py --elevation_deg 38.5 --azimuth_deg 81 [--angular_diameter_deg 0.53]
        [--irradiance 700,680,640] [--note "patch on the floor through the west window"]
    record_sun.py --direction=-0.13,-0.75,-0.64 ...      (with '=': the value starts with '-')
    record_sun.py --none --note "overcast frames: no shadow edge anywhere"

The sun is its own source beside the environment map (the map carries the sky and cannot hold a
sun). The direction is the sun's elevation above the horizon and azimuth (degrees from world +X
toward +Y, world +Z up), or the unit vector the light TRAVELS (z < 0). `sun_direction_from_patch`
measures it from a sunlit patch and the opening it comes through, `fit_sun_direction` refines it by
differentiable rendering; `sun_sharpness_from_shadow` measures the angular diameter from a shadow
edge; `read_sun_contrast` reads a quick sun-over-ambient ratio. The irradiance is the solve's to
measure: omitted, the record keeps the irradiance it had.

Recording again replaces the record. A new direction or diameter (or none) re-opens every solved
light-source intensity (`solve_reopened`); a new irradiance alone does not.

Prints JSON: {sun: the record as stored, path, solve_reopened} or {error}.
Refuses: a room with no openings in background/openings.json (no sun can enter it, and none is
owed); a direction below the horizon; a diameter outside (0, 30]; --none without a --note; both
the angles and a direction.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from artisan3d.lib import lighting, run, sun as S  # noqa: E402


def record_sun(elevation_deg=None, azimuth_deg=None, direction=None, angular_diameter_deg=None,
               irradiance=None, none: bool = False, note: str = "", method: str = "designer") -> dict:
    if not run.openings():
        return {"error": "this room has no recorded openings (background/openings.json), so no sun "
                         "enters it: nothing to record, and none is owed"}
    before = lighting.read()
    was_solved = any(r.get("solved") for r in before["light_sources"])
    if none:
        if not str(note or "").strip():
            return {"error": "say in --note why there is no sun (overcast frames, no opening faces it, ...)"}
        rec = {"none": str(note).strip()}
    else:
        if direction is not None and (elevation_deg is not None or azimuth_deg is not None):
            return {"error": "give the angles or the direction, not both"}
        if direction is None:
            if elevation_deg is None or azimuth_deg is None:
                return {"error": "give --elevation_deg and --azimuth_deg, or --direction x,y,z, or "
                                 "--none with a --note"}
            direction = S.direction_from_angles(float(elevation_deg), float(azimuth_deg))
        diam = (float(angular_diameter_deg) if angular_diameter_deg is not None
                else S.DEFAULT_ANGULAR_DIAMETER_DEG)
        rec = {"direction": direction, "angular_diameter_deg": diam, "method": method}
        prev = S.sun_of(before["env"]) or {}
        if irradiance is not None:
            rec["irradiance"] = irradiance
        elif prev.get("irradiance") is not None:
            rec["irradiance"] = prev["irradiance"]           # the last solve's, until solved again
        if note:
            rec["note"] = str(note)
        why = S.validate(rec)
        if why:
            return {"error": why}
        rec = S.normalised(rec)
    after = lighting.set_sun(rec)
    reopened = was_solved and not any(r.get("solved") for r in after["light_sources"])
    return {"sun": after["env"]["sun"], "path": lighting.path(), "solve_reopened": reopened}


def _floats(text: str) -> list[float]:
    return [float(x) for x in str(text).replace(";", ",").split(",") if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--elevation_deg", type=float, default=None, help="sun elevation above the horizon (> 0)")
    ap.add_argument("--azimuth_deg", type=float, default=None, help="sun azimuth, degrees from world +X toward +Y")
    ap.add_argument("--direction", type=_floats, default=None, help="instead of the angles: x,y,z the light travels (z < 0)")
    ap.add_argument("--angular_diameter_deg", type=float, default=None,
                    help=f"the disc's angular diameter (default {S.DEFAULT_ANGULAR_DIAMETER_DEG})")
    ap.add_argument("--irradiance", type=_floats, default=None, help="r,g,b W/m^2 facing the sun (default: keep the recorded one)")
    ap.add_argument("--none", action="store_true", help="record that there is no sun; --note says why")
    ap.add_argument("--note", default="", help="one line on what decided it")
    print(json.dumps(record_sun(**vars(ap.parse_args())), default=str))


if __name__ == "__main__":
    main()
