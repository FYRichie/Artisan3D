"""Run the stock Blender MCP add-on inside headless Blender.

    blender -b --factory-startup --python launcher.py -- <addon.py> <port>

The add-on (third_party/blender-mcp/addon.py, unchanged) executes every command on Blender's main
thread from a UI timer, and `blender -b` runs no timers, so its own `start()` refuses background
mode. This file does what `start()` does — register the add-on, open its socket, start its server
thread — and then drains the add-on's command queue from a plain loop on the main thread, which is
the job the timer had. The add-on's code paths are otherwise the ones it runs with a UI.

Blender's Python ignores PYTHONPATH, so its entries are put on `sys.path` here: under the read
allow-list that is the sandbox's import root (the repo root itself cannot be listed, so a package
under it cannot be imported from it), and `artisan3d` imports with no path setup.

Cycles is pointed at the GPU (OptiX, else CUDA) once here, so any render that sets
`scene.cycles.device = "GPU"` uses it. Runs until the process is killed (the start command ties it
to the MCP server's lifetime).
"""
import importlib.util
import os
import socket
import sys
import threading
import time

import bpy

sys.path[:0] = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p not in sys.path]

args = sys.argv[sys.argv.index("--") + 1:]
addon_path, port = args[0], int(args[1])

spec = importlib.util.spec_from_file_location("blendermcp_addon", addon_path)
addon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(addon)
addon.register()


def _gpu() -> str:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            devices = [d for d in prefs.devices if d.type == kind]
            if devices:
                for d in prefs.devices:
                    d.use = d.type == kind
                return f"{kind}: {', '.join(d.name for d in devices)}"
        except TypeError:
            continue
    return "none (Cycles falls back to CPU)"


gpu = _gpu()

server = addon.BlenderMCPServer(host="localhost", port=port)
server.running = True
server.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.socket.bind((server.host, server.port))
server.socket.listen(5)
server.server_thread = threading.Thread(target=server._server_loop, daemon=True)
server.server_thread.start()
print(f"BLENDER_HEADLESS_READY port={port} blender={bpy.app.version_string} gpu={gpu}", flush=True)

while server.running:
    server._drain_command_queue()
    time.sleep(0.01)
