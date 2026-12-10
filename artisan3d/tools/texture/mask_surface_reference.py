"""`mask_surface_reference`: change what a room part's observed reference counts as SEEN — the texels
the surface fill keeps — by recorded ops, replayed whenever `prepare_surface` rebuilds the reference.

    mask_surface_reference.py --part wall_3 --ops '<one op or a JSON list>' [--reset]

Ops, applied in order (boxes are NORMALIZED 0..1 over the atlas: x across it, y down it):
    {"op": "remove_rect", "x0": 0.1, "y0": 0.6, "x1": 0.4, "y1": 0.9}
    {"op": "add_rect", "x0": ..., "y0": ..., "x1": ..., "y1": ...}
    {"op": "remove_select", "mask": "<a UV mask png on the atlas, e.g. a select_region region>"}
    {"op": "add_select", "mask": "<png>"}
    {"op": "remove_instance", "instance_id": "cabinet_0", "dilate_px": 8}   its instance masks' texels
Removing is free (over-removal only costs coverage the fill generates). An add takes only texels a
camera saw the part on before the instance masks (an over-wide object mask may have hidden them).
A selection mask is copied beside the ops when recorded, so later edits to the png change nothing.
--reset discards the ops recorded so far. The maps change only when the part is filled again.

Prints JSON: {part, ops_recorded, covered_fraction_before, covered_fraction, mask_ops_notes,
mask_overlay} or {error}; mask_overlay.png: dimmed = unseen, magenta = the views disagree, red =
removed, green = added. Nothing is recorded on an error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from artisan3d.lib import run, surface, texture  # noqa: E402


def _bad(op) -> str:
    if not isinstance(op, dict) or op.get("op") not in surface.MASK_OPS:
        return f"each op is an object with \"op\" one of {', '.join(surface.MASK_OPS)}; got {str(op)[:80]}"
    kind = op["op"]
    if kind.endswith("_rect"):
        try:
            box = [float(op[k]) for k in ("x0", "y0", "x1", "y1")]
        except (KeyError, TypeError, ValueError):
            return f"{kind} needs x0, y0, x1, y1 (fractions 0..1 of the atlas); got {op}"
        if not all(0.0 <= v <= 1.0 for v in box) or box[0] == box[2] or box[1] == box[3]:
            return f"{kind}: x0, y0, x1, y1 are fractions 0..1 with a positive area; got {op}"
    elif kind.endswith("_select"):
        if not os.path.isfile(str(op.get("mask") or "")):
            return f"{kind} needs \"mask\": a UV mask png on the atlas; got {op.get('mask')!r}"
    elif op.get("instance_id") not in {r.get("instance_id") for r in run.instances()}:
        return f"remove_instance names no object of this run: {op.get('instance_id')!r}"
    return ""


def mask_surface_reference(part: str, ops_json: str, reset: bool = False) -> dict:
    try:
        if texture.kind(part) != "surface":
            return {"error": f"{part} is an object; mask ops are for room parts"}
    except KeyError as e:
        return {"error": str(e)}
    try:
        given = json.loads(ops_json) if ops_json.strip() else []
    except ValueError as e:
        return {"error": f"--ops is not JSON (one op object or a list of them): {e}"}
    ops = given if isinstance(given, list) else [given]
    for op in ops:
        why = _bad(op)
        if why:
            return {"error": why}
    ref = surface.reference(part)
    if not ref:
        return {"error": f"{part} has no observed reference yet: run prepare_surface --part {part}"}
    before = ref.get("covered_fraction")
    rec = surface.record_ops(part, ops, reset)
    return {"part": part, "ops_recorded": rec["mask_ops"], "covered_fraction_before": before,
            "covered_fraction": rec["covered_fraction"], "mask_ops_notes": rec["mask_ops_notes"],
            "mask_overlay": surface.obs_path(part, "mask_overlay.png")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", required=True, help="the room part id")
    ap.add_argument("--ops", required=True, help="one op or a JSON list of them")
    ap.add_argument("--reset", action="store_true", help="discard the ops recorded so far")
    a = ap.parse_args()
    print(json.dumps(mask_surface_reference(a.part, a.ops, a.reset)))


if __name__ == "__main__":
    main()
