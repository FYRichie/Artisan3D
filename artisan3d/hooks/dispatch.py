"""PreToolUse on Agent: a stage is dispatched only when it can run.

Refused (exit 2, the planner reads why):
  * an agent type that does not exist as written (a plugin agent starts only by its full type,
    `artisan3d:<name>`);
  * a stage not enabled for this run (input.json `enabled_stages`, from config.yaml's `skip_stages`);
  * a run with no frames (no input.json);
  * a stage whose inputs are not on disk, naming the stage that makes them:
      background      every `recessed_in` object (window, door) with its mesh and its pose, both
                      from object_3d: the room is cut to fit them
      transformation  a meshed object and the room
      texture         a meshed object
      lighting        an object both placed and textured
Allowed, the stage's time limit is added to its prompt. Every other Agent call passes untouched.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import clock  # noqa: E402
from hookio import STAGE_OF, deny, enabled_stages, output_dir, read_input  # noqa: E402

PLUGIN = "artisan3d"


def preconditions(stage: str) -> list[str]:
    from artisan3d.lib import run
    if stage not in ("background", "transformation", "texture", "lighting"):
        return []
    rows = run.instances()
    meshed = [r for r in rows if r.get("mesh_path") and os.path.exists(r["mesh_path"])]
    if stage == "background":
        rec = [r for r in rows if r.get("recessed_in")]
        owed = sorted(r["instance_id"] for r in rec if r not in meshed or r.get("transform") is None)
        if owed:
            return [f"{owed} are recessed_in — the room is cut to fit them — and have no mesh or no "
                    f"pose yet (object_3d makes both)"]
        return []
    missing = [] if meshed else ["no object with a mesh (object_3d makes them)"]
    if stage == "transformation" and not os.path.exists(run.path("room")):
        missing.append("no room (background makes room.obj)")
    if stage == "lighting" and meshed:
        if not any(r.get("placed") and os.path.exists(run.path("texture", r["instance_id"], "albedo.png"))
                   for r in meshed):
            missing.append("no object both placed and textured (transformation places, texture bakes)")
    return missing


def main() -> None:
    data = read_input()
    tool_input = dict(data.get("tool_input") or {})
    given = str(tool_input.get("subagent_type") or "").strip()
    name = given.rsplit(":", 1)[-1]
    if name not in STAGE_OF:
        return
    if given != f"{PLUGIN}:{name}":
        deny(f"Refused: agent type {given!r} does not exist, so this dispatch would not start. "
             f"Dispatch it as subagent_type={PLUGIN + ':' + name!r}.")
    if not output_dir():
        return
    stage = STAGE_OF[name]
    if stage not in enabled_stages():
        deny(f"Refused: {stage} is not enabled for this run (enabled: {', '.join(enabled_stages())}).")
    try:
        with open(os.path.join(output_dir(), "input.json")) as f:
            frames = json.load(f).get("frames")
    except (OSError, ValueError):
        frames = None
    if not frames:
        deny(f"Refused: no run input — {os.path.join(output_dir(), 'input.json')} is missing or names "
             f"no frames (prepare_run.py writes it).")
    missing = preconditions(stage)
    if missing:
        deny(f"Refused: {stage} cannot run yet — " + "; ".join(missing) + ".")
    tool_input["prompt"] = (str(tool_input.get("prompt") or "").rstrip()
                            + f"\n\n[harness] Your time limit: {clock.limit_minutes(stage):.0f} minutes.")
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow",
                                             "updatedInput": tool_input}}))


if __name__ == "__main__":
    main()
