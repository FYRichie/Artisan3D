"""What the hook scripts share: the hook input, the stage an agent type names, the replies."""
from __future__ import annotations

import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

#: agent name (frontmatter `name:`) -> stage
STAGE_OF = {"object-3d": "object_3d", "background": "background", "transformation": "transformation",
            "texture": "texture", "lighting": "lighting"}


def read_input() -> dict:
    try:
        data = json.load(sys.stdin)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def stage_of(agent_type: str) -> str:
    """`artisan3d:texture` -> `texture`; "" for the planner or any other agent."""
    return STAGE_OF.get(str(agent_type or "").rsplit(":", 1)[-1].strip(), "")


def output_dir() -> str:
    return os.getenv("OUTPUT_DIR", "")


STAGES = ("object_3d", "background", "transformation", "texture", "lighting")


def enabled_stages() -> tuple:
    """The stages this run may dispatch: input.json's `enabled_stages` (config.yaml's `skip_stages`), else all."""
    try:
        with open(os.path.join(output_dir(), "input.json")) as f:
            got = json.load(f).get("enabled_stages")
    except (OSError, ValueError, AttributeError):
        got = None
    return tuple(s for s in STAGES if s in (got or STAGES))


def deny(reason: str) -> None:
    """Refuse (a tool call, or a stop); the agent reads `reason`."""
    print(reason, file=sys.stderr)
    sys.exit(2)


def context(event: str, text: str) -> None:
    """Add `text` to what the agent reads back from this event."""
    print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}))
    sys.exit(0)
