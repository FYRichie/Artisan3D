"""Where a run's files are and how to read the common ones.

The run is ``OUTPUT_DIR``, read live. Every tool and check asks here for a path instead of joining
one by hand.

    input.json                    frames + camera_poses (c2w_matrix OpenGL, fov horizontal rad,
                                  width, height, depth_path planar metres, normal_path world-space)
    object_3d/instances.json      one row per object: mesh_path, transform (4x4 canonical→world),
                                  placed, recessed_in, ...
    background/room.obj           the room, every part's faces
    background/parts.json         {"parts": [{part_id, kind, faces, ...}]}
    background/openings.json      every see-through opening
    texture/<unit>/               a unit's maps (albedo.png, roughness.png, ...), built_on.json
    lighting/lighting.json        environment, sun, light sources
"""
from __future__ import annotations

import json
import os

PATHS = {
    "input": "input.json",
    "instances": "object_3d/instances.json",
    "room": "background/room.obj",
    "parts": "background/parts.json",
    "openings": "background/openings.json",
    "texture": "texture",
    "lighting": "lighting/lighting.json",
    "views": "views",
    "blender": "blender",
}


def run_dir() -> str:
    d = os.environ.get("OUTPUT_DIR", "")
    if not d:
        raise RuntimeError("OUTPUT_DIR is not set: no run to read")
    return os.path.abspath(d)


def path(key: str, *more: str) -> str:
    return os.path.join(run_dir(), PATHS[key], *more)


def read_json(p: str, default):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def views() -> list[dict]:
    """The input views, one pose dict each (input.json's camera_poses) with its frame as
    ``rgb_path``. [] before the run is prepared."""
    inp = read_json(path("input"), {}) or {}
    frames = inp.get("frames") or []
    out = []
    for i, pose in enumerate(inp.get("camera_poses") or []):
        v = dict(pose)
        v.setdefault("rgb_path", frames[i] if i < len(frames) else "")
        out.append(v)
    return out


def instances() -> list[dict]:
    rows = read_json(path("instances"), []) or []
    return [r for r in rows if isinstance(r, dict) and not r.get("deleted")]


def parts() -> list[dict]:
    return (read_json(path("parts"), {}) or {}).get("parts") or []


def openings() -> list:
    return read_json(path("openings"), []) or []


def file_sig(p: str) -> str:
    """"size:mtime_ns" of a file, "" when absent — the signature `built_on.json` records."""
    try:
        st = os.stat(p)
    except OSError:
        return ""
    return f"{st.st_size}:{st.st_mtime_ns}"


def write_json(p: str, data) -> None:
    """Write JSON atomically (a temp file renamed over), so a reader never sees half a file."""
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, p)
