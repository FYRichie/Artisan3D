"""Stop of the main session: the planner ends the run only when every enabled stage is complete,
read from disk now (`verification/completeness.py`), and the photometric reading reaches its floors
(`verification/quality/measure.py`: PSNR >= 18, SSIM >= 0.6, LPIPS <= 0.4),
measured from disk now.

Nothing else lets it through: a reading that fails or a check that crashes or
runs out of time refuses too, since Claude Code lets a stop through on a hook's exit 1 or timeout.
A run below its floors keeps going until someone ends it.
Off with STOP_GATE=0, or with no run in progress (OUTPUT_DIR unset or no input.json).
"""
from __future__ import annotations

import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from hookio import enabled_stages, output_dir, read_input  # noqa: E402

#: Under the hook's timeout in hooks.json (900 s): the refusal must be out before Claude Code kills it.
DEADLINE_S = 840


def decide() -> tuple[int, str]:
    if os.getenv("STOP_GATE", "1") == "0":
        return 0, "stop gate off (STOP_GATE=0)"
    if not (output_dir() and os.path.exists(os.path.join(output_dir(), "input.json"))):
        return 0, "no run in progress"
    from artisan3d.verification import completeness
    owed = {s: completeness.owed(s) for s in enabled_stages()}
    owed = {s: v for s, v in owed.items() if v}
    if not owed:
        return _quality()
    lines = [f"{s}: {len(v)} owed: " + "; ".join(f"{u} ({why})" for u, why in list(v.items())[:8])
             + (" ..." if len(v) > 8 else "") for s, v in owed.items()]
    return 2, ("Stop refused: the run is not complete, read from disk now.\n  " + "\n  ".join(lines)
               + "\nDispatch these stages.")


def _quality() -> tuple[int, str]:
    from artisan3d.verification.quality import measure
    if measure.waiting("photometric") is None:
        return 0, "every enabled stage is complete (no photometric reading in this run)"
    r = measure.take("photometric", "run stop")
    if not r.get("measured"):
        return 2, (f"Stop refused: every stage is complete, but the photometric reading failed: {r.get('reason')}. "
                   f"Stop again to measure again.")
    missed = measure.misses(r.get("mean"))
    if not missed:
        return 0, f"every enabled stage is complete and photometric reading {r['n']} meets its floors"
    return 2, (f"Stop refused: every stage is complete, but photometric reading {r['n']} (measured from disk "
               f"now) misses its floors: {'; '.join(missed)}. Floors: {measure.floors_text()}. Every view: "
               f"{r.get('views')}.\nDispatch the stage that makes what the views show.\n{measure.judge_text(r)}")


def _out_of_time(*_) -> None:
    raise TimeoutError(f"not finished after {DEADLINE_S} s")


def main() -> None:
    read_input()
    signal.signal(signal.SIGALRM, _out_of_time)
    signal.alarm(DEADLINE_S)
    try:
        code, msg = decide()
    except Exception as e:  # noqa: BLE001 — a stop that could not be checked is refused
        code, msg = 2, f"Stop refused: the check failed: {type(e).__name__}: {e}. Stop again to check again."
    print(msg, file=sys.stderr if code else sys.stdout)
    sys.exit(code)


if __name__ == "__main__":
    main()
