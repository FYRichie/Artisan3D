"""The lighting result on disk: `lighting/lighting.json` and each light source's glow. Every
lighting tool reads and writes through here; `load_run` and `mitsuba_scene` read the same file.

    lighting/lighting.json
        {"hdri_path": "<linear .exr>" | "",
         "env": {"rotation_deg": float, "intensity_scale": float, "method": str,
                 "sun": {"direction": [x, y, z] (the way the light travels, world +Z up),
                         "angular_diameter_deg": float, "irradiance": [r, g, b] W/m^2,
                         "elevation_deg", "azimuth_deg", "method", "note"}
                        | {"none": "<why>"}},
         "light_sources": [{"object_id": <unit>, "emission_map": <glow png>,
                            "emission_color": [r, g, b], "emission_scale": float, "group": str,
                            "solved": bool}]}
    lighting/<unit>/emission.png        RGB sRGB on the unit's atlas: the glow's pattern and
                                        colour, full scale (1.0) at its brightest
    lighting/<unit>/emission_mask.png   L on the same atlas, white = the texels that emit

A light source is a texture unit (an object's instance_id or a room part's part_id) and its glow
lives on that unit's UVs. Its absolute level is `emission_scale` (0.0 = measured off, the row is
kept); rows sharing a `group` share one solved intensity; `solved` is set by `set_scales` and
cleared when the row is put again, the map changes, or the sun moves. The file is written only by this module
(filelocked read-modify-write), never by hand.

    read()                       -> the record, with defaults for what is absent
    update(fn)                   fn(record) -> record, under the lock; returns what was stored
    sources() / source(uid)      the light_sources rows / one row or None
    put_source(row) / drop_source(uid)
    set_env(**fields) / set_sun(sun) / set_hdri(path, **env)   (sun and map re-open the solve)
    set_scales({uid: [r, g, b]}) the solved radiance per unit: colour = c / max(c), scale = max(c)
    glow_dir(uid), emission_path(uid), mask_path(uid)
    write_glow(uid, emission=None, mask=None) / read_glow(uid) -> (emission HxWx3, mask HxW bool)
    glow_problems(uid)           -> [str]: why a unit's glow is not a usable emitter ([] = usable)
    scene_context()              -> {views, instances, parts, openings, room}
"""
from __future__ import annotations

import os

import numpy as np

from artisan3d.lib import run

EMISSION, MASK = "emission.png", "emission_mask.png"
DEFAULT_ENV = {"rotation_deg": 0.0, "intensity_scale": 1.0, "method": ""}
#: A texel outside the mask may carry at most this much glow (8-bit).
OUTSIDE_MAX = 1


def path() -> str:
    return run.path("lighting")


def _normal(d) -> dict:
    d = d if isinstance(d, dict) else {}
    env = d.get("env") if isinstance(d.get("env"), dict) else {}
    rows = [r for r in d.get("light_sources") or [] if isinstance(r, dict) and r.get("object_id")]
    return {"hdri_path": str(d.get("hdri_path") or ""), "env": {**DEFAULT_ENV, **env},
            "light_sources": rows}


def read() -> dict:
    return _normal(run.read_json(path(), {}))


def update(fn) -> dict:
    from filelock import FileLock
    p = path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with FileLock(p + ".lock"):
        out = _normal(fn(_normal(run.read_json(p, {}))))
        run.write_json(p, out)
    return out


def sources() -> list[dict]:
    return read()["light_sources"]


def source(uid: str):
    return next((r for r in sources() if r["object_id"] == uid), None)


def put_source(row: dict) -> dict:
    uid = str(row["object_id"])
    row = {**row, "solved": False}

    def fn(d):
        d["light_sources"] = [r for r in d["light_sources"] if r["object_id"] != uid] + [row]
        return d
    return update(fn)


def drop_source(uid: str) -> dict:
    def fn(d):
        d["light_sources"] = [r for r in d["light_sources"] if r["object_id"] != uid]
        return d
    return update(fn)


def set_env(**fields) -> dict:
    def fn(d):
        d["env"] = {**d["env"], **fields}
        return d
    return update(fn)


def _unsolve(d: dict) -> None:
    for r in d["light_sources"]:
        r["solved"] = False


def set_sun(sun: dict) -> dict:
    """A new direction or disc size re-opens every solved intensity; a new irradiance does not."""
    def fn(d):
        was = d["env"].get("sun") or {}
        if any(was.get(k) != sun.get(k) for k in ("direction", "angular_diameter_deg", "none")):
            _unsolve(d)
        d["env"] = {**d["env"], "sun": dict(sun)}
        return d
    return update(fn)


def set_hdri(p: str, **env) -> dict:
    """A new environment map re-opens every solved intensity."""
    def fn(d):
        d["hdri_path"] = os.path.abspath(p) if p else ""
        d["env"] = {**d["env"], **env}
        _unsolve(d)
        return d
    return update(fn)


def set_scales(scales: dict) -> dict:
    def fn(d):
        for r in d["light_sources"]:
            c = scales.get(r["object_id"])
            if c is None:
                continue
            c = np.maximum(np.asarray(c, float)[:3], 0.0)
            mx = float(c.max())
            r["emission_color"] = (c / mx).tolist() if mx > 0 else [1.0, 1.0, 1.0]
            r["emission_scale"] = mx
            r["solved"] = True
        return d
    return update(fn)


# ── a light source's glow, on its unit's atlas ───────────────────────────────────────────────────

def glow_dir(uid: str) -> str:
    return os.path.join(os.path.dirname(path()), uid)


def emission_path(uid: str) -> str:
    return os.path.join(glow_dir(uid), EMISSION)


def mask_path(uid: str) -> str:
    return os.path.join(glow_dir(uid), MASK)


def write_glow(uid: str, emission=None, mask=None) -> dict:
    """Write either or both (emission float 0..1 / uint8 HxWx3; mask bool / uint8 HxW). The glow
    outside the mask is cleared so the pair stays consistent."""
    from PIL import Image
    os.makedirs(glow_dir(uid), exist_ok=True)
    if emission is None or mask is None:
        e0, m0 = read_glow(uid)
        emission = e0 if emission is None else emission
        mask = m0 if mask is None else mask
    e = np.asarray(emission)
    e = e.astype(np.float32) / 255.0 if e.dtype == np.uint8 else e.astype(np.float32)
    m = np.asarray(mask)
    m = (m > 127) if m.dtype == np.uint8 else m.astype(bool)
    e = np.where(m[..., None], np.clip(e, 0.0, 1.0), 0.0)
    Image.fromarray((e * 255.0 + 0.5).astype(np.uint8)).save(emission_path(uid))
    Image.fromarray((m * 255).astype(np.uint8)).save(mask_path(uid))
    return {"emission_map": emission_path(uid), "emission_mask": mask_path(uid),
            "texels": int(m.sum()), "share": float(m.mean())}


def read_glow(uid: str):
    from PIL import Image
    e = np.asarray(Image.open(emission_path(uid)).convert("RGB"), np.float32) / 255.0
    m = np.asarray(Image.open(mask_path(uid)).convert("L")) > 127
    return e, m


def glow_problems(uid: str) -> list[str]:
    """Why the unit's glow is not a usable emitter: a missing file, two atlases that disagree, an
    empty mask, glow outside the mask, or no UV mesh to put it on."""
    from PIL import Image

    from artisan3d.lib import texture
    out = []
    try:
        texture.kind(uid)
    except KeyError as e:
        return [str(e)]
    if texture.read_mesh(uid) is None:
        out.append(f"{uid} has no textured UV mesh to carry a glow ({texture.unit_dir(uid)})")
    for p in (emission_path(uid), mask_path(uid)):
        if not os.path.exists(p):
            out.append(f"no {os.path.basename(p)} ({p})")
    if out:
        return out
    e = np.asarray(Image.open(emission_path(uid)).convert("RGB"))
    m = np.asarray(Image.open(mask_path(uid)).convert("L")) > 127
    if e.shape[:2] != m.shape:
        out.append(f"emission.png is {e.shape[1]}x{e.shape[0]}, emission_mask.png {m.shape[1]}x{m.shape[0]}")
    elif not m.any():
        out.append("emission_mask.png marks no texel: the source emits nowhere")
    elif (~m).any() and int(e[~m].max()) > OUTSIDE_MAX:
        out.append(f"emission.png glows outside its mask (max {int(e[~m].max())}/255 there)")
    return out


def scene_context() -> dict:
    """What the lighting tools read about the reconstruction, live from disk."""
    return {"views": run.views(), "instances": run.instances(), "parts": run.parts(),
            "openings": run.openings(), "room": run.path("room")}
