"""The settings of a run, read from one YAML file (`config.yaml` at the repo root by default).

    load(path) -> dict          the settings, checked, with defaults and absolute paths
    environment(cfg) -> dict    the environment variables a run's session starts with
    session_settings(cfg) -> str    `settings.json` with this machine's repo and run directory

    python artisan3d/config.py [config.yaml]               prints those variables as `export` lines
    python artisan3d/config.py --settings [config.yaml]    prints the session's settings
"""
from __future__ import annotations

import json
import os
import shlex
import sys

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DEFAULT_PATH = os.path.join(REPO, "config.yaml")
STAGES = ("object_3d", "background", "transformation", "texture", "lighting")
REQUEST = "Reconstruct a photorealistic indoor scene"
STAGE_MINUTES = {
    "object_3d": 60,
    "background": 30,
    "transformation_per_object": 10,
    "texture_per_unit": 10,
    "lighting": 30,
    "lighting_per_light_source": 10,
}
DEFAULTS = {
    "output_dir": "",
    "data_root": "",
    "scene": "",
    "frames": [],
    "heldout": [],
    "heldout_dir": "",
    "skip_stages": [],
    "gpus": "0",
    "blender_bin": "~/blender-5.1.0-linux-x64/blender",
    "quality_floor_psnr": 16,
    "quality_floor_ssim": 0.4,
    "quality_floor_lpips": 0.45,
    "stage_minutes": STAGE_MINUTES,
    "stop_gate": True,
    "judge_model": "sonnet",
    "judge_effort": "low",
}
_PATHS = ("output_dir", "data_root", "heldout_dir", "blender_bin")


def load(path: str = "") -> dict:
    import yaml

    path = path or DEFAULT_PATH
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    unknown = sorted(set(raw) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"{path}: unknown setting(s) {unknown}; settings: {', '.join(DEFAULTS)}")
    cfg = {**DEFAULTS, **{k: v for k, v in raw.items() if v is not None}}
    for k in ("output_dir", "data_root", "scene"):
        if not cfg[k]:
            raise ValueError(f"{path}: `{k}` is not set")
    for k in _PATHS:
        if cfg[k]:
            cfg[k] = os.path.abspath(os.path.expanduser(str(cfg[k])))
    for k in ("frames", "heldout"):
        cfg[k] = [int(i) for i in cfg[k]]
    both = sorted(set(cfg["frames"]) & set(cfg["heldout"]))
    if both:
        raise ValueError(f"{path}: frame(s) {both} are in both `frames` and `heldout`")
    if cfg["heldout"] and not cfg["heldout_dir"]:
        raise ValueError(f"{path}: `heldout` is set, so `heldout_dir` must be too")
    bad = sorted(set(cfg["skip_stages"]) - set(STAGES))
    if bad:
        raise ValueError(f"{path}: unknown stage(s) {bad} in `skip_stages`; stages: {', '.join(STAGES)}")
    bad = sorted(set(cfg["stage_minutes"]) - set(STAGE_MINUTES))
    if bad:
        raise ValueError(f"{path}: unknown name(s) {bad} in `stage_minutes`; names: {', '.join(STAGE_MINUTES)}")
    cfg["stage_minutes"] = {**STAGE_MINUTES, **{str(k): float(v) for k, v in dict(cfg["stage_minutes"]).items()}}
    return cfg


def environment(cfg: dict) -> dict:
    env = {
        "OUTPUT_DIR": cfg["output_dir"],
        "CUDA_VISIBLE_DEVICES": str(cfg["gpus"]),
        "BLENDER_BIN": cfg["blender_bin"],
    }
    for name in ("psnr", "ssim", "lpips"):
        v = cfg[f"quality_floor_{name}"]
        env[f"QUALITY_FLOOR_{name.upper()}"] = "" if v in ("", None) else str(v)
    env["STOP_GATE"] = "1" if cfg["stop_gate"] else "0"
    env["JUDGE_MODEL"] = str(cfg["judge_model"])
    env["JUDGE_EFFORT"] = str(cfg["judge_effort"])
    for name, minutes in cfg["stage_minutes"].items():
        env[f"AGENT_MINUTES_{name.upper()}"] = str(minutes)
    return env


def session_settings(cfg: dict) -> str:
    with open(os.path.join(REPO, "artisan3d", "settings.json")) as f:
        text = f.read()
    return json.dumps(json.loads(text.replace("${REPO}", REPO).replace("${OUTPUT_DIR}", cfg["output_dir"])))


if __name__ == "__main__":
    paths = [a for a in sys.argv[1:] if a != "--settings"]
    try:
        cfg = load(paths[0] if paths else "")
    except (OSError, ValueError) as e:
        sys.exit(f"config: {e}")
    if "--settings" in sys.argv[1:]:
        print(session_settings(cfg))
    else:
        for key, value in environment(cfg).items():
            print(f"export {key}={shlex.quote(value)}")
