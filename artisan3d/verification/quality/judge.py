"""The judge: after a photometric reading that misses a floor, an agent with no history looks at each
view's photograph beside its render and lists the regions that differ, told nothing about the work.
What it owes is a text for every view, `<reading>/view_NNN/judge.txt`.

The harness calls it, never the planner, as a process of its own: no conversation, no session saved,
no settings, no plugin, no tools, and none of the environment of the session that started it. The
images come in its message, so what it sees is what is sent here. A call looks at as many views as it
does; each next call names only the views still without a text, up to TRIES calls in all. Views still
without one wait for the next reading. JUDGE_MODEL and JUDGE_EFFORT (sonnet, low) choose its model,
ARTISAN3D_CLAUDE (set by `claude_run.sh`) the claude it starts.

    finish(out_dir, cams) -> {missing, calls: [{views, written, seconds, cost}], reason}
    report(out_dir, cams) -> str     each view's text, or that it has none
"""
from __future__ import annotations

import base64
import io
import json
import os
import shlex
import subprocess
import tempfile
import time

from PIL import Image

from artisan3d.lib import run

HERE = os.path.dirname(os.path.realpath(__file__))
TRIES = 3
TIMEOUT_S = 180
#: All the judge's process takes from the environment that started it.
ENV_KEPT = ("HOME", "PATH", "LANG", "USER", "LOGNAME", "TMPDIR")
ENV_SET = {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}


def _text_path(out_dir: str, cam: str) -> str:
    return os.path.join(out_dir, cam, "judge.txt")


def _text(out_dir: str, cam: str) -> str:
    try:
        with open(_text_path(out_dir, cam)) as f:
            return f.read().strip()
    except OSError:
        return ""


def owed(out_dir: str, cams: list[str]) -> list[str]:
    """The views with no text on disk."""
    return [c for c in cams if not _text(out_dir, c)]


def _pair(out_dir: str, cam: str) -> bytes:
    """The view's photograph | its render at the photograph's size, as a JPEG."""
    photo = Image.open(run.views()[int(cam.split("_")[-1])]["rgb_path"]).convert("RGB")
    render = Image.open(os.path.join(out_dir, cam, "rgb.png")).convert("RGB").resize(photo.size)
    pair = Image.new("RGB", (photo.width * 2, photo.height))
    pair.paste(photo, (0, 0))
    pair.paste(render, (photo.width, 0))
    buf = io.BytesIO()
    pair.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _message(out_dir: str, cams: list[str]) -> str:
    content = []
    for cam in cams:
        data = base64.b64encode(_pair(out_dir, cam)).decode()
        content += [{"type": "text", "text": cam},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}]
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"


def _call(out_dir: str, cams: list[str]) -> dict:
    """One judge over `cams`: the last line of its output, which holds `structured_output`."""
    with open(os.path.join(HERE, "judge_prompt.md")) as f:
        prompt = f.read()
    schema = {"type": "object", "required": ["views"], "properties": {"views": {
        "type": "object", "additionalProperties": False, "properties": {c: {"type": "string"} for c in cams}}}}
    cmd = shlex.split(os.environ.get("ARTISAN3D_CLAUDE", "claude")) + [
        "-p", "--model", os.environ.get("JUDGE_MODEL", "sonnet"), "--effort", os.environ.get("JUDGE_EFFORT", "low"),
        "--system-prompt", prompt, "--tools", "", "--json-schema", json.dumps(schema),
        "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
        "--setting-sources", "", "--no-session-persistence"]
    env = {k: os.environ[k] for k in ENV_KEPT if k in os.environ} | ENV_SET
    with tempfile.TemporaryDirectory() as cwd:
        p = subprocess.run(cmd, input=_message(out_dir, cams), capture_output=True, text=True, cwd=cwd, env=env,
                           timeout=TIMEOUT_S)
    results = [r for r in map(json.loads, filter(None, p.stdout.splitlines())) if r.get("type") == "result"]
    if not results:
        raise RuntimeError(f"no result (exit {p.returncode}): {(p.stderr or p.stdout)[-800:]}")
    return results[-1]


def finish(out_dir: str, cams: list[str]) -> dict:
    calls, reason = [], None
    for _ in range(TRIES):
        left = owed(out_dir, cams)
        if not left:
            break
        t0 = time.time()
        call = {"views": left, "written": []}
        calls.append(call)
        try:
            r = _call(out_dir, left)
            reason = None if r.get("structured_output") else f"no views in its result: {str(r.get('result'))[:300]}"
            call["cost"] = r.get("total_cost_usd")
            for cam, text in ((r.get("structured_output") or {}).get("views") or {}).items():
                if cam in left and text.strip():
                    with open(_text_path(out_dir, cam), "w") as f:
                        f.write(text.strip() + "\n")
                    call["written"].append(cam)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as e:
            reason = f"{type(e).__name__}: {e}"[:800]
        call["seconds"] = round(time.time() - t0, 1)
    return {"missing": owed(out_dir, cams), "calls": calls, "reason": reason}


def report(out_dir: str, cams: list[str]) -> str:
    return "\n".join(f"{c}: {_text(out_dir, c) or f'no text after {TRIES} calls'}" for c in cams)
