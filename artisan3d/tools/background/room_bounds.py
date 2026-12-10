"""`room_bounds`: the room's two boxes, read off the cameras' depth — information to build from.

    python artisan3d/tools/background/room_bounds.py [--subsample 8]

  limit  the deepest thing any camera measured (0.5 / 99.5th percentile per axis), widened to hold
         every camera: nothing of the room lies beyond it
  start  the box whose six planes carry the most measured wall, inside the limit: the main walls,
         floor and ceiling usually lie on its planes
Prints JSON: {limit: {x_min .. z_max, widened_to_cameras}, start: {x_min .. z_max, fitted,
planes: {side: [{value, area_m2}]}, n_cameras_inside, measured_area_m2, note}}. World metres,
the input's frame (+Z up). Writes nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from artisan3d.lib import room_box, run  # noqa: E402


def room_bounds(subsample: int = 8) -> dict:
    views = run.views()
    depth = [v.get("depth_path", "") for v in views]
    normals = [v.get("normal_path", "") for v in views]
    limit = room_box.limit_box(depth, views, subsample)
    if "error" in limit:
        return limit
    lim = {k: limit[k] for k in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")}
    start = room_box.fit_start_box(depth, views, normals, limit=lim, subsample=subsample)
    return {"limit": {**lim, "widened_to_cameras": limit.get("widened_to_cameras", [])}, "start": start}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subsample", type=int, default=8, help="pixel step through each depth map")
    print(json.dumps(room_bounds(ap.parse_args().subsample), default=str))


if __name__ == "__main__":
    main()
