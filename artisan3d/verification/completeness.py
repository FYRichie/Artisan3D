"""Completeness: what each stage still owes, read from disk now. The ONE definition — the stop
hooks hold a stage and the run on it, and `stage_status` shows it to the agent.

    owed(stage) -> {unit: why}       {} when the stage is complete

    object_3d       every object row has its mesh on disk, valid, and its pose: the canonical→world
                    transform (SAM 3D's estimate, or where the object was built in Blender)
    background      room.obj, parts.json and openings.json exist; every part is a valid closed mesh
    transformation  every meshed object is placed, on the mesh it carries now
    texture         every unit (each object, each room part) has its class's maps, built on its
                    current mesh
    lighting        lighting.json holds a light source or an environment; with openings, an
                    environment and a decided sun; every light source has a usable glow on its
                    unit (`lighting.glow_problems`) and an intensity the solve wrote
"""
from __future__ import annotations

import os

import numpy as np

from artisan3d.lib import mesh_check, run

STAGES = ("object_3d", "background", "transformation", "texture", "lighting")
MAPS = {"object": ("albedo", "roughness", "metallic", "transparency", "normal"),
        "surface": ("albedo", "roughness", "metallic", "normal")}


def _meshed() -> list[dict]:
    return [r for r in run.instances() if r.get("mesh_path") and os.path.exists(r["mesh_path"])]


def _pose(row: dict):
    t = row.get("transform")
    a = None if t is None else np.asarray(t, float).reshape(-1)
    return a.reshape(4, 4) if a is not None and a.size == 16 else None


def object_3d() -> dict:
    rows = run.instances()
    if not rows:
        return {"objects": "no object recorded yet"}
    owed = {}
    for r in rows:
        oid = r.get("instance_id", "?")
        mp = r.get("mesh_path") or ""
        if not (mp and os.path.exists(mp)):
            owed[oid] = "no mesh on disk"
            continue
        bad = mesh_check.problems(mp)
        if bad:
            owed[oid] = "mesh not valid: " + "; ".join(bad)
        elif _pose(r) is None:
            owed[oid] = "no pose: the row has no canonical→world transform"
    return owed


def _part_mesh(V, F, faces):
    import trimesh
    idx = np.asarray([i for i in faces if 0 <= i < len(F)], np.int64)
    vid, inv = np.unique(F[idx].reshape(-1), return_inverse=True)
    return trimesh.Trimesh(V[vid], inv.reshape(-1, 3), process=False)


def background() -> dict:
    owed = {}
    for key in ("room", "parts", "openings"):
        if not os.path.exists(run.path(key)):
            owed[run.PATHS[key]] = "not written yet"
    if owed:
        return owed
    import trimesh
    m = trimesh.load(run.path("room"), force="mesh", process=False)
    V, F = np.asarray(m.vertices), np.asarray(m.faces, np.int64)
    parts = run.parts()
    if not parts:
        return {"parts.json": "no parts listed"}
    for p in parts:
        bad = mesh_check.problems(_part_mesh(V, F, p.get("faces") or []))
        if bad:
            owed[p.get("part_id", "?")] = "part not a valid closed mesh: " + "; ".join(bad)
    return owed


def transformation() -> dict:
    meshed = _meshed()
    if not meshed:
        return {"objects": "no meshed object yet (object_3d)"}
    owed = {}
    for r in meshed:
        oid = r.get("instance_id", "?")
        if not r.get("placed") or _pose(r) is None:
            owed[oid] = "not placed"
        elif r.get("placed_on_mesh") and r["placed_on_mesh"] != run.file_sig(r["mesh_path"]):
            owed[oid] = "placed on a mesh that has since changed"
    return owed


def texture_units() -> list[tuple[str, str, str]]:
    """(unit id, class, the mesh its maps must be built on) for every unit."""
    units = [(r["instance_id"], "object", r["mesh_path"]) for r in _meshed()]
    units += [(p["part_id"], "surface", run.path("room")) for p in run.parts() if p.get("part_id")]
    return units


def texture() -> dict:
    units = texture_units()
    if not units:
        return {"units": "no unit yet (needs meshes or room parts)"}
    owed = {}
    for uid, kind, mesh in units:
        d = run.path("texture", uid)
        missing = [m for m in MAPS[kind] if not os.path.exists(os.path.join(d, f"{m}.png"))]
        built = run.read_json(os.path.join(d, "built_on.json"), {}) or {}
        if missing:
            owed[uid] = "maps missing: " + ", ".join(missing)
        elif built.get("mesh_path") and os.path.abspath(mesh) != built["mesh_path"]:
            owed[uid] = f"maps built on {os.path.basename(built['mesh_path'])}, mesh is now " \
                        f"{os.path.basename(mesh)}"
        elif built.get("mesh_sig") and built["mesh_sig"] != run.file_sig(mesh):
            owed[uid] = f"{os.path.basename(mesh)} changed after its maps were built"
    return owed


def lighting() -> dict:
    from artisan3d.lib import lighting as L
    lj = L.read()
    hdri, rows = lj["hdri_path"], lj["light_sources"]
    owed = {}
    if not (hdri or rows):
        owed["lighting.json"] = "no light source and no environment recorded"
    if run.openings():
        if not (hdri and os.path.exists(hdri)):
            owed["environment"] = "the room has openings, so it owes an environment"
        sun = lj["env"].get("sun")
        if not (isinstance(sun, dict) and (sun.get("direction") is not None or "none" in sun)):
            owed["sun"] = "the room has openings, so it owes a decided sun (or a recorded none)"
    for r in rows:
        uid = r["object_id"]
        problems = L.glow_problems(uid)
        if problems:
            owed[uid] = "glow: " + "; ".join(problems)
        elif not r.get("solved"):
            owed[uid] = "intensity not solved since the source was added"
    return owed


def owed(stage: str) -> dict:
    if stage not in STAGES:
        raise KeyError(f"unknown stage {stage!r}; stages: {', '.join(STAGES)}")
    return globals()[stage]()
