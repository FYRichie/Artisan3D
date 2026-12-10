"""The readings, from the run as it is on disk: taken when a stage returns to the planner, and when a
stage or the planner tries to stop while a floor applies.

    geometry      (`geometry.py`) when object_3d, background and transformation are complete:
                  depth and normal against the input maps, every view
    photometric   (`photometric.py`) when all five stages are complete: PSNR, SSIM, LPIPS
                  against the photographs, every view
(complete among the stages this run enables: a run without texture and lighting has no
photometric reading). Reading n of each is kept in <run>/verification/<measure>/<n>/: `views.json`
(every view's numbers) and each view's images; <run>/verification/readings.json lists every
reading with its means over the views and the SIGNATURE of the files it read (each file's size and
modification time under the stages' directories). A reading is taken again only when that
signature has changed: the last one, with the same signature, is the disk as it is now.

FLOORS: the photometric means must reach QUALITY_FLOOR_PSNR (at least),
QUALITY_FLOOR_SSIM (at least) and QUALITY_FLOOR_LPIPS (at most) from the environment — set from
`config.yaml` (16 / 0.4 / 0.45 by default); an unset or empty one holds
nothing. A miss holds only the planner's stop (`hooks/run_stop.py`): the floors measure texture and
lighting together, so no stage is held by them. The geometric reading carries no floor. A reading
that misses a floor gets the judge's text for each view, once (`judge.py`).

    after_stage(returned_stage) -> [line]   what the planner reads: each reading's means, the
                                            floors it misses, the judge's text, the path of its
                                            views.json, or what it waits for
    take(name, triggered_by) -> entry       the reading now (the last one when its signature holds)
    waiting(name) -> [stage]                the stages a reading waits for (None: not in this run)
    misses(mean) -> [str]                   the floors a photometric reading's means miss
    judge_text(entry) -> str                the judge's text for a reading
"""
from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone

import numpy as np

from artisan3d.lib import run
from artisan3d.verification import completeness
from artisan3d.verification.quality import judge

MEASURES = {"geometry": ("object_3d", "background", "transformation"), "photometric": completeness.STAGES}
SHOWN = {"depth": ("abs_rel", "rmse", "delta1"), "normal": ("mean_angle_deg", "median_angle_deg", "within_11_25"),
         "rgb": ("psnr", "ssim", "lpips")}
#: The directories each reading reads (its signature is taken over their files).
INPUTS = {"geometry": ("background", "object_3d", "transformation"),
          "photometric": ("background", "object_3d", "transformation", "texture", "lighting")}
#: The floored metrics and their direction; each floor is the environment's QUALITY_FLOOR_<NAME>.
FLOORED = {"psnr": ">=", "ssim": ">=", "lpips": "<="}


def _enabled() -> tuple:
    got = (run.read_json(run.path("input"), {}) or {}).get("enabled_stages")
    return tuple(s for s in completeness.STAGES if s in (got or completeness.STAGES))


def _measure(name: str, out_dir: str) -> dict:
    if name == "geometry":
        from artisan3d.verification.quality import geometry as m
    else:
        from artisan3d.verification.quality import photometric as m
    return m.measure(out_dir)


def _mean(views: dict) -> dict:
    out = {}
    for kind in sorted({k for v in views.values() for k in v}):
        keys = sorted({k for v in views.values() for k, x in (v.get(kind) or {}).items()
                       if isinstance(x, (int, float)) and k != "n_px"})
        out[kind] = {k: round(float(np.mean(vals)), 4) for k in keys
                     if (vals := [v[kind][k] for v in views.values() if (v.get(kind) or {}).get(k) is not None])}
    return out


def _fmt(mean: dict) -> str:
    return "; ".join(f"{kind} " + ", ".join(f"{k} {m[k]}" for k in SHOWN.get(kind, tuple(m)) if k in m)
                     for kind, m in mean.items())


def floors() -> dict:
    """{metric: (">=" | "<=", value)} for each QUALITY_FLOOR_<NAME> set in the environment."""
    return {k: (op, float(os.environ[f"QUALITY_FLOOR_{k.upper()}"])) for k, op in FLOORED.items()
            if os.environ.get(f"QUALITY_FLOOR_{k.upper()}", "").strip()}


def floors_text() -> str:
    return ", ".join(f"{k.upper()} {'≥' if op == '>=' else '≤'} {v:g}" for k, (op, v) in floors().items())


def misses(mean: dict | None) -> list[str]:
    """The floors a photometric reading's means miss, e.g. ['PSNR 14.5 < 18']."""
    rgb = (mean or {}).get("rgb") or {}
    out = []
    for k, (op, v) in floors().items():
        x = rgb.get(k)
        if x is None or (x < v if op == ">=" else x > v):
            out.append(f"{k.upper()} {x} {'<' if op == '>=' else '>'} {v:g}")
    return out


def signature(name: str) -> str:
    """Every file the reading reads, by its size and modification time."""
    h = hashlib.sha1()
    root = run.run_dir()
    for d in INPUTS[name]:
        for dp, dirs, files in os.walk(os.path.join(root, d)):
            dirs.sort()
            for f in sorted(files):
                p = os.path.join(dp, f)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                h.update(f"{os.path.relpath(p, root)}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def waiting(name: str) -> list | None:
    """The enabled stages a reading still waits for; None when the run takes no such reading."""
    enabled = _enabled()
    stages = [s for s in MEASURES[name] if s in enabled]
    if not stages or (name == "photometric" and not {"texture", "lighting"} <= set(enabled)):
        return None
    return [s for s in stages if completeness.owed(s)]


def take(name: str, triggered_by: str) -> dict:
    """The reading now: the last one when nothing it reads has changed since (`reused`), else a new
    one, measured and recorded in readings.json."""
    readings_p = os.path.join(run.run_dir(), "verification", "readings.json")
    readings = run.read_json(readings_p, []) or []
    mine = [r for r in readings if r.get("measure") == name]
    sig = signature(name)
    if mine and mine[-1].get("signature") == sig and mine[-1].get("measured"):
        _judge(mine[-1], readings_p)
        return {**mine[-1], "reused": True}
    n = len(mine) + 1
    out_dir = os.path.join(run.run_dir(), "verification", name, str(n))
    try:
        r = _measure(name, out_dir)
    except Exception as e:  # noqa: BLE001 — a reading that fails is reported, never raised
        r = {"measured": False, "reason": f"{type(e).__name__}: {e}"}
    entry = {"measure": name, "n": n, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "triggered_by": triggered_by, "measured": r.get("measured", False), "n_views": r.get("n_views"),
             "seconds": r.get("seconds"), "reason": r.get("reason"), "signature": sig}
    if r.get("views"):
        entry["mean"] = _mean(r["views"])
        entry["views"] = os.path.join(out_dir, "views.json")
        run.write_json(entry["views"], r["views"])
    readings = run.read_json(readings_p, []) or []
    readings.append(entry)
    run.write_json(readings_p, readings)
    _judge(entry, readings_p)
    return entry


def _judge(entry: dict, readings_p: str) -> None:
    """A photometric reading that misses a floor gets the judge, once; what it did is in readings.json."""
    if entry["measure"] != "photometric" or not entry.get("views") or "judge" in entry or not misses(entry.get("mean")):
        return
    entry["judge"] = judge.finish(os.path.dirname(entry["views"]), sorted(run.read_json(entry["views"], {})))
    readings = run.read_json(readings_p, []) or []
    for r in readings:
        if r.get("measure") == entry["measure"] and r.get("n") == entry["n"]:
            r["judge"] = entry["judge"]
    run.write_json(readings_p, readings)


def judge_text(entry: dict) -> str:
    return (f"The judge on reading {entry['n']} (an agent with no history, shown only each view's photograph "
            f"beside its render):\n"
            + judge.report(os.path.dirname(entry["views"]), sorted(run.read_json(entry["views"], {}))))


def previous(entry: dict) -> dict | None:
    """The measured reading of the same kind before `entry`."""
    readings = run.read_json(os.path.join(run.run_dir(), "verification", "readings.json"), []) or []
    return next((r for r in reversed(readings) if r.get("measure") == entry.get("measure")
                 and r.get("n", 0) < entry.get("n", 0) and r.get("mean")), None)


def after_stage(returned: str) -> list[str]:
    lines = []
    for name in MEASURES:
        wait = waiting(name)
        if wait is None:
            continue
        if wait:
            lines.append(f"{name}: not measured until {', '.join(wait)} {'is' if len(wait) == 1 else 'are'} complete")
            continue
        entry = take(name, returned)
        if not entry["measured"]:
            lines.append(f"{name} reading {entry['n']}: not measured: {entry['reason']}")
            continue
        prev = previous(entry)
        was = f" (reading {prev['n']}: {_fmt(prev['mean'])})" if prev else ""
        floor = ""
        if name == "photometric":
            miss = misses(entry["mean"])
            floor = (f" Floors ({floors_text()}): " + ("met." if not miss else "MISSED: " + "; ".join(miss) + "."))
        lines.append(f"{name} reading {entry['n']}, mean over {entry['n_views']} views: {_fmt(entry['mean'])}{was}."
                     f"{floor} Every view: {entry['views']}")
        if name == "photometric" and misses(entry["mean"]):
            lines.append(judge_text(entry))
    return lines
