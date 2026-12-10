"""A stage agent leaves only COMPLETE, read from disk now (`verification/completeness.py`) — or when
its time is up (`clock.py`), with what it still owes in the stage log.

Runs at both ways a stage agent can leave: PreToolUse of `SubagentHandback` (its report reaches the
planner the moment that tool runs, so the call itself is refused) and SubagentStop (a plain end of
turn). Refused = exit 2, the reason goes back to the agent. Quality never holds a stage:
the readings are taken after it returns (`readings.py`).
On the way out (SubagentStop) one line is appended to verification/stage_log.json:
{stage, agent_id, ended, minutes, limit, complete, owed}.
"""
from __future__ import annotations

import os
import sys
import traceback
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import clock  # noqa: E402
from hookio import output_dir, read_input, stage_of  # noqa: E402

SHOWN = 12


def _owed(stage: str) -> dict:
    from artisan3d.verification import completeness
    return completeness.owed(stage)


def _log(entry: dict) -> None:
    from artisan3d.lib import run
    p = os.path.join(output_dir(), "verification", "stage_log.json")
    run.write_json(p, (run.read_json(p, []) or []) + [entry])


def decide(data: dict) -> tuple[int, str]:
    stage, agent_id = stage_of(data.get("agent_type") or ""), data.get("agent_id") or ""
    if not (stage and output_dir()):
        return 0, ""
    owed = _owed(stage)
    s = clock.status(agent_id)
    time_up = clock.expired(agent_id)
    if owed and not time_up:
        items = [f"{u} ({why})" for u, why in owed.items()]
        shown = "; ".join(items[:SHOWN]) + (f"; and {len(items) - SHOWN} more" if len(items) > SHOWN else "")
        left = f" {s['limit'] - s['elapsed']:.0f} of your {s['limit']:.0f} minutes are left." if s else ""
        handback = data.get("hook_event_name") == "PreToolUse"
        return 2, (f"Not finished: {stage} still owes {len(items)}: {shown}. Read from disk now.{left} "
                   f"Finish them, then stop." + (" Your hand-back did not run." if handback else ""))
    if data.get("hook_event_name") == "SubagentStop":
        _log({"stage": stage, "agent_id": agent_id, "ended": datetime.now(timezone.utc).isoformat(),
              "minutes": round(s.get("elapsed", 0.0), 1), "limit": s.get("limit"),
              "complete": not owed, "time_up": time_up, "owed": owed})
    return 0, ""


def main() -> None:
    data = read_input()
    try:
        code, msg = decide(data)
    except Exception:  # noqa: BLE001 — a hook bug lets the stage leave rather than trap it
        print(f"stage stop hook failed:\n{traceback.format_exc()[-2000:]}", file=sys.stderr)
        sys.exit(1)
    if msg:
        print(msg, file=sys.stderr)
    sys.exit(code)


if __name__ == "__main__":
    main()
