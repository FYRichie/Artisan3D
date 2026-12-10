"""The time limit of each stage agent run. SubagentStart starts its clock; PreToolUse refuses every
tool call it makes once the limit has passed, except `SubagentHandback` (its report). The stop
hook (`stage_stop.py`) lets an incomplete stage leave once its time is up.

    object_3d       60 min
    background      30 min
    transformation  10 min x the objects with a mesh
    texture         10 min x the units (each object, each room part)
    lighting        30 min + 10 min x the light sources lighting.json holds — read on every call,
                    so recording a source adds its 10 minutes (and owes its glow)

The limit is read again on every call, from disk. The numbers are config.yaml's `stage_minutes`
(AGENT_MINUTES_<NAME> in the environment). No turn limit: a run ended by one skips its stop hook. A new
dispatch is a new agent_id and a fresh clock. The planner (the main session) has no clock. The
clock is read between tool calls: a call already running finishes.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from hookio import deny, output_dir, read_input, stage_of  # noqa: E402


def _minutes(name: str, default: float) -> float:
    return float(os.getenv(f"AGENT_MINUTES_{name}") or default)


def limit_minutes(stage: str) -> float:
    from artisan3d.lib import run
    from artisan3d.verification import completeness as C
    if stage == "object_3d":
        return _minutes("OBJECT_3D", 60)
    if stage == "background":
        return _minutes("BACKGROUND", 30)
    if stage == "transformation":
        return _minutes("TRANSFORMATION_PER_OBJECT", 10) * max(1, len(C._meshed()))
    if stage == "texture":
        return _minutes("TEXTURE_PER_UNIT", 10) * max(1, len(C.texture_units()))
    if stage == "lighting":
        lj = run.read_json(run.path("lighting"), {}) or {}
        return _minutes("LIGHTING", 30) + _minutes("LIGHTING_PER_LIGHT_SOURCE", 10) * len(lj.get("light_sources") or [])
    return 0.0


def _path(agent_id: str) -> str:
    return os.path.join(output_dir(), ".agent_clock", f"{agent_id}.json")


def start(agent_id: str, stage: str) -> None:
    p = _path(agent_id)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump({"start": time.time(), "stage": stage}, f)


def status(agent_id: str) -> dict:
    """{stage, limit, elapsed} in minutes; {} for an agent with no clock."""
    try:
        with open(_path(agent_id)) as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return {}
    return {"stage": rec["stage"], "limit": limit_minutes(rec["stage"]),
            "elapsed": (time.time() - float(rec["start"])) / 60.0}


def expired(agent_id: str) -> bool:
    s = status(agent_id) if agent_id and output_dir() else {}
    return bool(s) and s["limit"] > 0 and s["elapsed"] > s["limit"]


def main() -> None:
    data = read_input()
    agent_id, stage = data.get("agent_id") or "", stage_of(data.get("agent_type") or "")
    if not (agent_id and stage and output_dir()):
        return
    if data.get("hook_event_name") == "SubagentStart":
        start(agent_id, stage)
        return
    if data.get("tool_name") == "SubagentHandback":
        return                                # the report itself; the stop hook still applies
    s = status(agent_id)
    if s and s["limit"] and s["elapsed"] > s["limit"]:
        deny(f"Time is up: the {stage} stage's {s['limit']:.0f}-minute limit ran out "
             f"{s['elapsed'] - s['limit']:.0f} min ago, so this {data.get('tool_name', 'tool')} call "
             f"did not run. Reply now with your stage report: what you made, and what is still owed.")


if __name__ == "__main__":
    main()
