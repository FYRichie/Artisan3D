"""How a forkable script reads its arguments and prints its result.

Every script under ``artisan3d/forkable/`` is a standalone program an agent may read,
copy into the run, edit, and run as ``python <path> --json '<args>'`` (a copy runs behind
``tools/shared/sandbox.py --``). The contract:

    \"\"\"<one-line purpose>

    args (--json): {<key>: <type/meaning>, ...}
    returns:       {<key>: <meaning>, ...}
    \"\"\"
    from artisan3d.forkable._io import main

    def run(args: dict) -> dict:
        ...
        return {...}

    if __name__ == "__main__":
        main(run)

The ``args (--json)`` line IS the argument schema: an example anywhere else uses exactly its
keys. The result is printed as ONE JSON line, the last on stdout; a failure prints
``{"error", "traceback"}`` and exits 1. Each run is its own process, so a script that loads a
model or owns a GPU context gives it back when it exits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Callable


def read_args() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", dest="json_arg", default="{}",
                    help="A single JSON object of arguments for run().")
    parsed = ap.parse_args()
    try:
        args = json.loads(parsed.json_arg or "{}")
    except json.JSONDecodeError as e:
        print(json.dumps({"error": f"bad --json: {e}"}))
        sys.exit(2)
    return args if isinstance(args, dict) else {"value": args}


def main(run: Callable[[dict], dict]) -> None:
    """Run `run(args)` and print its result dict as the LAST stdout line (JSON)."""
    args = read_args()
    os.environ["ARTISAN3D_IN_PROGRAM"] = "1"
    try:
        result = run(args)
    except Exception as e:  # noqa: BLE001 — surface any failure as a structured result
        print(json.dumps({"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}))
        sys.exit(1)
    if not isinstance(result, dict):
        result = {"value": result}
    print(json.dumps(result, default=str))
