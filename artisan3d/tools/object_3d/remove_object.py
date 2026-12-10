"""`remove_object`: take one object's row out of object_3d/instances.json — a detection that was
not an object (a mirror that is a painting on the wall belongs to the wall: background builds it).

    python artisan3d/tools/object_3d/remove_object.py --id alcove_mirror

Refused while copies of it are recorded (remove or re-record them first). Its files stay on disk.
Prints JSON: {removed, rows_left} or {error}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from artisan3d.lib import run  # noqa: E402


def remove_object(instance_id: str) -> dict:
    rows = run.read_json(run.path("instances"), []) or []
    if not any(r.get("instance_id") == instance_id for r in rows):
        return {"error": f"no row {instance_id!r}"}
    copies = [r["instance_id"] for r in rows if r.get("copy_of") == instance_id]
    if copies:
        return {"error": f"{instance_id} has copies {copies}: remove or re-record them first"}
    left = [r for r in rows if r.get("instance_id") != instance_id]
    run.write_json(run.path("instances"), left)
    return {"removed": instance_id, "rows_left": len(left)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--id", required=True)
    print(json.dumps(remove_object(ap.parse_args().id)))


if __name__ == "__main__":
    main()
