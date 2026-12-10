"""`stage_status`: what a stage still owes before its stop is allowed, read from disk now.

    python artisan3d/tools/shared/stage_status.py --stage <stage>

The same check the stop hook holds your stop on (`verification/completeness.py`), so this is
what blocks you, unit by unit. Prints JSON: {stage, complete, owed: {unit: why}}.
Stages: object_3d, background, transformation, texture, lighting.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from artisan3d.verification import completeness  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=completeness.STAGES)
    stage = ap.parse_args().stage
    owed = completeness.owed(stage)
    print(json.dumps({"stage": stage, "complete": not owed, "owed": owed}, indent=1))


if __name__ == "__main__":
    main()
