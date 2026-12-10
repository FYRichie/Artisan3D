"""The `blender` MCP server of a run: headless Blender + the stock Blender MCP server, as one command.

    <artisan3d env python> artisan3d/blender_headless/start.py

Claude Code starts this from the plugin's `.mcp.json`. It
  1. starts Blender headless (`launcher.py`) on a free local port, with its output in
     `$OUTPUT_DIR/blender/blender.log` (else /tmp), tied to this process: Blender is sent SIGTERM
     when this process ends, so no Blender outlives the session;
  2. puts that Blender in the Landlock write sandbox when OUTPUT_DIR is set (code the agents run
     through `execute_blender_code` executes there and never passes the Bash guard): writes only
     under the run, /tmp and the GPU caches;
  3. waits for the add-on's socket, then runs the stock MCP server (third_party/blender-mcp, from
     source) in this process on stdio, pointed at that port.

The stock server's telemetry is always off here (DISABLE_TELEMETRY=1): it would otherwise send
prompts, code, screenshots and scene data to the project's own servers.

Environment:
  BLENDER_BIN   the Blender executable (default: ~/blender-5.1.0-linux-x64/blender)
  OUTPUT_DIR    the run; enables the write sandbox and the log location
  ARTISAN3D_BLENDER_SANDBOX=0   no write sandbox (maintainer tests only)
"""
from __future__ import annotations

import ctypes
import os
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
STOCK = os.path.join(REPO, "third_party", "blender-mcp")
DEFAULT_BLENDER = os.path.expanduser("~/blender-5.1.0-linux-x64/blender")
READY_TIMEOUT_S = 180
_PR_SET_PDEATHSIG = 1


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


def _child_setup(sandbox_roots):
    """Runs in the Blender child between fork and exec."""
    def setup():
        ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
        if sandbox_roots:
            from artisan3d.tools.shared import sandbox
            sandbox.restrict_writes_to(sandbox_roots)
    return setup


def _say(msg: str) -> None:
    print(f"[blender_headless] {msg}", file=sys.stderr, flush=True)


def start_blender() -> tuple[subprocess.Popen, int, str]:
    blender = os.environ.get("BLENDER_BIN") or DEFAULT_BLENDER
    if not os.access(blender, os.X_OK):
        raise SystemExit(f"[blender_headless] no Blender executable at {blender} (set BLENDER_BIN)")
    port = _free_port()
    out = os.environ.get("OUTPUT_DIR", "")
    log_dir = os.path.join(out, "blender") if out else "/tmp"
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "blender.log")

    roots = []
    if out and os.environ.get("ARTISAN3D_BLENDER_SANDBOX", "1").strip() not in ("0", "false", "no"):
        if REPO not in sys.path:
            sys.path.insert(0, REPO)
        from artisan3d.tools.shared import sandbox
        roots = sandbox.writable_roots()

    log = open(log_path, "ab")
    proc = subprocess.Popen(
        [blender, "-b", "--factory-startup", "--python", os.path.join(HERE, "launcher.py"),
         "--", os.path.join(STOCK, "addon.py"), str(port)],
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        env={**os.environ, "DISABLE_TELEMETRY": "1"}, preexec_fn=_child_setup(roots))
    t0 = time.time()
    while time.time() - t0 < READY_TIMEOUT_S:
        if proc.poll() is not None:
            raise SystemExit(f"[blender_headless] Blender exited ({proc.returncode}); see {log_path}")
        try:
            socket.create_connection(("localhost", port), timeout=1).close()
            break
        except OSError:
            time.sleep(0.5)
    else:
        proc.terminate()
        raise SystemExit(f"[blender_headless] Blender not ready after {READY_TIMEOUT_S}s; see {log_path}")
    sandbox_note = f"writes limited to {', '.join(roots)}" if roots else "no write sandbox"
    _say(f"Blender pid {proc.pid} ready on port {port} in {time.time() - t0:.1f}s; "
         f"{sandbox_note}; log {log_path}")
    return proc, port, log_path


def main() -> None:
    proc, port, _ = start_blender()
    os.environ["BLENDER_HOST"], os.environ["BLENDER_PORT"] = "localhost", str(port)
    os.environ["DISABLE_TELEMETRY"] = "1"
    sys.path.insert(0, os.path.join(STOCK, "src"))
    try:
        from blender_mcp.server import main as stock_main
        sys.argv = [sys.argv[0]]
        stock_main()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
