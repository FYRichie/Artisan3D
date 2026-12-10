"""After a stage agent returns to the planner (PostToolUse of its Agent call): what the planner
reads beside the stage's own report — the stage's completeness now (and whether its time ran
out), and the geometric and photometric readings once their stages are complete, measured now
(`verification/quality/measure.py`), with the photometric floors each reading misses and the judge's
text on each view when it misses one. A REPORT:
nothing here refuses anything; the floors hold the planner's stop (`run_stop.py`).
"""
from __future__ import annotations

import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from hookio import context, output_dir, read_input, stage_of  # noqa: E402


def lines_for(stage: str) -> list[str]:
    from artisan3d.lib import run
    from artisan3d.verification import completeness
    from artisan3d.verification.quality import measure

    owed = completeness.owed(stage)
    log = [e for e in run.read_json(os.path.join(output_dir(), "verification", "stage_log.json"), []) or []
           if e.get("stage") == stage]
    timing = ""
    if log:
        e = log[-1]
        timing = f" after {e.get('minutes')} of {e.get('limit')} min" + (", its time ran out" if e.get("time_up") else "")
    if owed:
        items = [f"{u} ({why})" for u, why in owed.items()]
        head = (f"[harness] {stage} returned INCOMPLETE{timing}: {len(items)} still owed — "
                + "; ".join(items[:12]) + (f"; and {len(items) - 12} more" if len(items) > 12 else ""))
    else:
        head = f"[harness] {stage} returned complete{timing}."
    return [head] + [f"[harness] {l}" for l in measure.after_stage(stage)]


def main() -> None:
    data = read_input()
    stage = stage_of((data.get("tool_input") or {}).get("subagent_type") or "")
    if not (stage and output_dir()):
        return
    try:
        text = "\n".join(lines_for(stage))
    except Exception:  # noqa: BLE001 — a report that fails says so; it never blocks the planner
        text = f"[harness] the readings after {stage} failed:\n{traceback.format_exc()[-1500:]}"
    context("PostToolUse", text)


if __name__ == "__main__":
    main()
