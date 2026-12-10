"""A room part's atlas (its plane, or a UV unwrap) and its OBSERVED REFERENCE: every inverse-rendered
frame backward-warped onto the atlas, with a coverage mask saying which texels a camera saw. The
observed reference is the material: the surface fill keeps every covered texel and generates only
the rest.

    prepare(part, res=None)  -> surface record: the atlas UVs (`texture.write_mesh`) + surface.json
    observe(part)            -> the warp, measured now (see below)
    write_reference(part, o) -> the record of observed/, with the recorded mask ops replayed
    replay(part)             -> the same from the rasters on disk (after a mask op)

The ATLAS. A flat part's atlas is the rectangle of its room-facing plane: row 0 is b_max, column 0
is a_min, with (a, b) metres along the plane's own axes u (horizontal for a wall) and v (up). A
closed part's edges are projected onto the same plane (they wear the texels at the rim) and its
back, which no camera inside sees, takes one texel on vertices of its own. A part that is
not one plane (a corner, a curved wall) is unwrapped with xatlas at one texel density. Either way
the UV mesh is `texture/<part>/prepared.npz`, and `surface.json` holds
{uv: planar|unwrap, shape [H, W], px_per_m [along W, along H], plane, notes}.

The COVERAGE. A texel is SEEN in a view when the part is the frontmost surface of the whole scene
at its pixel (`texture.view_raster`: the room parts and every posed object, rasterized), the pixel's
UV is the texel's own (another face of the same part is not this texel), and no instance mask
claims the pixel (an object the scene geometry misses). The reference is the mean over the views
that saw a texel. Cross-view disagreement (the spread of the albedo over those views) is MEASURED
and drawn magenta in the overlay, never acted on: which seen texels are not the surface is decided
by recorded mask ops, replayed on every rebuild. Ops subtract freely; an add takes only texels a
camera saw the part on before the instance masks.

texture/<part>/observed/
    reference_{albedo,roughness,metallic}.png   0 where no camera saw the texel
    seen.png  visible.png  on.png               seen (after instance masks), before them, the part
    n_views.png  disagreement.png               views per texel; spread, 127 = DISAGREE_TOL
    mask_ops.json  mask_ops/op_NNN.png          the recorded ops (a selection's texels, as recorded)
    coverage.png                                seen after the ops: what the fill keeps
    mask_overlay.png                            dimmed = unseen, magenta = disagree, red = removed,
                                                green = added
    observation.json                            fractions, the views used, the ops' notes
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
from PIL import Image

from artisan3d.lib import run, texture

ATLAS_PX_PER_M = 256            # ~4 mm texels
ATLAS_MAX_PX = 2048
UNWRAP_PACKING = 0.7            # the share of an unwrapped atlas xatlas's charts fill
#: Planarity of a part: its room-facing faces within PLANE_TOL_M of the plane, and its faces across
#: the plane (edges, the sides of a cut) no deeper than MAX_THICK_M along the normal.
PLANE_TOL_M = 0.05
MAX_THICK_M = 0.4
DISAGREE_TOL = 0.10             # cross-view albedo spread drawn magenta; a mark, not a drop
CHANNELS = (("albedo", 3), ("roughness", 1), ("metallic", 1))
MASK_OPS = ("remove_rect", "add_rect", "remove_select", "add_select", "remove_instance")
SURFACE, OBS = "surface.json", "observed"


def obs_path(part: str, *name: str) -> str:
    return os.path.join(texture.unit_dir(part), OBS, *name)


def record(part: str) -> dict:
    return run.read_json(os.path.join(texture.unit_dir(part), SURFACE), {}) or {}


def reference(part: str) -> dict:
    """observation.json, or {} when no reference is on disk."""
    rec = run.read_json(obs_path(part, "observation.json"), {}) or {}
    return rec if os.path.exists(obs_path(part, "coverage.png")) else {}


def load_mask(path: str, shape=None) -> np.ndarray:
    img = Image.open(path).convert("L")
    if shape is not None and img.size != (int(shape[1]), int(shape[0])):
        img = img.resize((int(shape[1]), int(shape[0])), Image.NEAREST)
    return np.asarray(img) > 127


def save_mask(path: str, m: np.ndarray) -> None:
    Image.fromarray(np.asarray(m, bool).astype(np.uint8) * 255).save(path)


# ── the atlas ────────────────────────────────────────────────────────────────────────────────

def _faces(V, F):
    e = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(e, axis=1) / 2.0
    n = e / np.maximum(2.0 * area, 1e-20)[:, None]
    return n, area, V[F].mean(1)


def room_plane(V, F) -> dict:
    """The part's room-facing plane: {origin, u, v, normal, a_min, a_max, b_min, b_max, planar,
    main (face indices on the plane), why}. The room side is the side the cameras are on; the
    plane is the largest group of faces facing it with one normal."""
    n, area, c = _faces(V, F)
    cams = np.array([np.asarray(p["c2w_matrix"], float).reshape(4, 4)[:3, 3] for p in run.views()])
    facing = ((cams.mean(0) - c) * n).sum(1) > 0 if len(cams) else np.ones(len(F), bool)
    if not facing.any():
        facing[:] = True
    cand = np.flatnonzero(facing)
    cand = cand[np.argsort(-area[cand])][:256]
    score = [(area * facing * (n @ n[k] > np.cos(np.radians(10)))).sum() for k in cand]
    k = cand[int(np.argmax(score))]
    main = np.flatnonzero(facing & (n @ n[k] > np.cos(np.radians(10))))
    N = (n[main] * area[main, None]).sum(0)
    N /= np.linalg.norm(N)
    up = np.array([0.0, 0.0, 1.0]) if abs(N[2]) < 0.5 else np.array([1.0, 0.0, 0.0])
    if abs(N[2]) < 0.5:                                      # a wall: u horizontal, v up
        v = up - (up @ N) * N
        v /= np.linalg.norm(v)
        u = np.cross(v, N)
    else:                                                    # a floor or ceiling: u along x
        u = up - (up @ N) * N
        u /= np.linalg.norm(u)
        v = np.cross(N, u)
    Vm = V[np.unique(F[main])]
    origin = np.median(Vm @ N) * N
    a, b = (Vm - origin) @ u, (Vm - origin) @ v
    # planarity: faces along the plane lie on it; the other faces the cameras see (a closed part's
    # edges, the sides of a cut) reach no farther from it than a wall is thick
    dist = lambda sel: float(np.abs((V[F[sel]].reshape(-1, 3) - origin) @ N).max()) if sel.any() else 0.0  # noqa: E731
    along = (n @ N) > np.cos(np.radians(30))
    off, deep = dist(along), dist(facing & ~along)
    planar = off <= PLANE_TOL_M and deep <= MAX_THICK_M
    why = f"faces along the plane within {off:.3f} m of it, the other seen faces within {deep:.2f} m"
    return {"origin": origin.tolist(), "u": u.tolist(), "v": v.tolist(), "normal": N.tolist(),
            "a_min": float(a.min()), "a_max": float(a.max()), "b_min": float(b.min()),
            "b_max": float(b.max()), "planar": bool(planar), "main": main.tolist(), "why": why}


def plane_ab(plane: dict, P: np.ndarray):
    o = np.asarray(plane["origin"])
    return (P - o) @ np.asarray(plane["u"]), (P - o) @ np.asarray(plane["v"])


def _pow2(n: float) -> int:
    return int(min(max(2 ** int(round(np.log2(max(n, 1.0)))), 64), ATLAS_MAX_PX))


def prepare(part: str, res: int | None = None) -> dict:
    """Make the part's atlas UVs from its faces in room.obj now, write the UV mesh and surface.json.
    `res`: texels on the atlas's long side (a power of two; default ATLAS_PX_PER_M, capped)."""
    V, F, _ = texture.source_mesh(part)
    plane = room_plane(V, F)
    area = float(_faces(V, F)[1].sum())
    if plane["planar"]:
        am, bm = max(plane["a_max"] - plane["a_min"], 1e-3), max(plane["b_max"] - plane["b_min"], 1e-3)
        s = (res or min(ATLAS_PX_PER_M * max(am, bm), ATLAS_MAX_PX)) / max(am, bm)
        H, W = _pow2(bm * s), _pow2(am * s)
        a, b = plane_ab(plane, V)
        UV = np.stack([(a - plane["a_min"]) / am, (b - plane["b_min"]) / bm], 1)
        # A closed part's back would land on the same texels as its front: its faces get their own
        # vertices, all at one UV, so every texel belongs to one surface (`texture.uv_raster`).
        back = _faces(V, F)[0] @ np.asarray(plane["normal"]) < -0.5
        bv = np.unique(F[back])
        remap = np.arange(len(V))
        remap[bv] = len(V) + np.arange(len(bv))
        Fu = F.copy()
        Fu[back] = remap[F[back]]
        Vu, UV = np.concatenate([V, V[bv]]), np.concatenate([UV, np.full((len(bv), 2), 0.5)])
        ppm = [W / am, H / bm]
    else:
        import xatlas
        side = _pow2(res or np.sqrt(area / UNWRAP_PACKING) * ATLAS_PX_PER_M)
        vmap, Fu, UV = xatlas.parametrize(V.astype(np.float32), F.astype(np.uint32))
        Vu, Fu, H, W = V[vmap], Fu.astype(np.int64), side, side
        ppm = [side * np.sqrt(UNWRAP_PACKING / max(area, 1e-6))] * 2
    # A new UV layout leaves the maps on disk on the old one: they go (each fill's copy stays).
    old = texture.read_mesh(part)
    if old is not None and not (old[2].shape == UV.shape and np.allclose(old[2], UV, atol=1e-6)):
        for m in texture.MAPS["surface"]:
            p = os.path.join(texture.unit_dir(part), f"{m}.png")
            if os.path.exists(p):
                os.remove(p)
    texture.write_mesh(part, texture.prepare(Vu)[0], Fu, UV)
    rec = {"uv": "planar" if plane["planar"] else "unwrap", "shape": [int(H), int(W)],
           "px_per_m": [round(float(x), 3) for x in ppm], "area_m2": round(area, 3),
           "plane": {k: plane[k] for k in ("origin", "u", "v", "normal", "a_min", "a_max", "b_min", "b_max")},
           "main_faces": plane["main"], "planarity": plane["why"]}
    run.write_json(os.path.join(texture.unit_dir(part), SURFACE), rec)
    return rec


def texels(part: str, rec: dict | None = None):
    """(on (H, W) bool, world (n, 3) of the on texels in row-major order): which atlas texels are
    the part and where they are in the room. A flat part's texels are on its plane; an unwrap's
    are read off its UV mesh (`texture.uv_raster`)."""
    rec = rec or record(part)
    H, W = rec["shape"]
    if rec["uv"] == "unwrap":
        r = texture.uv_raster(part, (H, W))
        return r["mask"], r["world"][r["mask"]]
    import cv2
    pl = rec["plane"]
    am, bm = pl["a_max"] - pl["a_min"], pl["b_max"] - pl["b_min"]
    V, F, _ = texture.source_mesh(part)
    a, b = plane_ab(pl, V)
    px = np.stack([(a - pl["a_min"]) / am * W, (pl["b_max"] - b) / bm * H], 1) - 0.5
    on = np.zeros((H, W), np.uint8)
    cv2.fillPoly(on, [np.round(px[f] * 16).astype(np.int32) for f in F[rec["main_faces"]]], 1, shift=4)
    on = on > 0
    r, c = np.nonzero(on)
    A = pl["a_min"] + (c + 0.5) * am / W
    B = pl["b_max"] - (r + 0.5) * bm / H
    return on, np.asarray(pl["origin"]) + A[:, None] * np.asarray(pl["u"]) + B[:, None] * np.asarray(pl["v"])


# ── the observation ──────────────────────────────────────────────────────────────────────────

def _pixels(P: np.ndarray, pose: dict, H: int, W: int):
    """(row, col, inside, depth) of world points in one input view (OpenGL camera), the pixel the
    rasterizer gives that point (floor of the projected coordinate)."""
    from artisan3d.forkable.shared import cross_view_ref as cvr
    K = cvr.intrinsics(pose, H, W)
    w2c = np.linalg.inv(cvr.c2w(pose))
    c = P @ w2c[:3, :3].T + w2c[:3, 3]
    d = -c[:, 2]
    ok = d > 1e-6
    ds = np.where(ok, d, 1.0)
    x, y = np.floor(K[0, 2] + K[0, 0] * c[:, 0] / ds), np.floor(K[1, 2] - K[1, 1] * c[:, 1] / ds)
    ok &= (x >= 0) & (x < W) & (y >= 0) & (y < H)
    return np.where(ok, y, 0).astype(np.int64), np.where(ok, x, 0).astype(np.int64), ok, d


def instance_masks(ids=None) -> dict:
    """{view: bool HxW}: the union of the instance masks (of `ids`, default every object), per view."""
    from artisan3d.forkable.shared import cross_view_ref as cvr
    out: dict = {}
    for r in run.instances():
        if ids is not None and r.get("instance_id") not in ids:
            continue
        for m in r.get("masks") or []:
            vi, mp = int(m.get("view_idx", -1)), str(m.get("mask_path") or "")
            if vi < 0 or not os.path.exists(mp):
                continue
            mk = cvr.load_mask(mp)
            out[vi] = mk if vi not in out or out[vi].shape != mk.shape else out[vi] | mk
    return out


def footprint(part: str, instance_id: str, rec: dict | None = None) -> np.ndarray:
    """The atlas texels one object's instance masks land on, over every view."""
    rec = rec or record(part)
    on, P = texels(part, rec)
    hit = np.zeros(len(P), bool)
    views = run.views()
    for vi, mk in instance_masks({instance_id}).items():
        if vi < len(views):
            y, x, ok, _ = _pixels(P, views[vi], *mk.shape)
            hit |= ok & mk[y, x]
    out = np.zeros(on.shape, bool)
    out[on] = hit
    return out


def observe(part: str) -> dict:
    """Warp every inverse-rendered frame onto the part's atlas, measured now. Returns {maps: {name:
    (H, W[, 3]) float}, seen, visible, on, n_views, disagreement, views: [{view, texels}]}."""
    from artisan3d.forkable.shared import cross_view_ref as cvr
    from artisan3d.lib import inverse
    rec = record(part)
    H, W = rec["shape"]
    on, P = texels(part, rec)
    uv_t = np.stack([(np.nonzero(on)[1] + 0.5) / W, 1.0 - (np.nonzero(on)[0] + 0.5) / H], 1)
    cache = inverse.cached(run.run_dir())
    fg = instance_masks()
    n = len(P)
    acc = {name: np.zeros((n, k)) for name, k in CHANNELS}
    sq, cnt, vis_any = np.zeros((n, 3)), np.zeros(n), np.zeros(n, bool)
    used = []
    for i, pose in enumerate(run.views()):
        maps = cache.get(pose.get("rgb_path", ""))
        if not maps:
            continue
        vr = texture.view_raster(part, i)
        h, w = vr["mask"].shape
        y, x, ok, d = _pixels(P, pose, h, w)
        # the pixel shows this texel: the part frontmost there, at (about) the texel's own UV
        tol = np.maximum(3.0, 4.0 * d / cvr.intrinsics(pose, h, w)[0, 0] * max(rec["px_per_m"]))
        duv = np.abs(vr["uv"][y, x] - uv_t) * [W, H]
        part_px = ok & vr["mask"][y, x] & (duv.max(1) <= tol)
        vis_any |= part_px
        m = fg.get(i)
        sees = part_px & ~m[y, x] if m is not None and m.shape == (h, w) else part_px   # no mask: no object covers it
        if not sees.any():
            continue
        for name, k in CHANNELS:
            if not maps.get(name):
                continue
            img = np.asarray(Image.open(maps[name]).convert("RGB" if k == 3 else "L"), np.float64) / 255.0
            got = img.reshape(h, w, k)[y[sees], x[sees]]
            acc[name][sees] += got
            if name == "albedo":
                sq[sees] += got * got
        cnt += sees
        used.append({"view": i, "texels": int(sees.sum())})
    c = np.maximum(cnt, 1)[:, None]
    spread = np.sqrt(np.maximum(sq / c - (acc["albedo"] / c) ** 2, 0).mean(1))

    def atlas(vals, k=None, fill=0.0):
        out = np.full((H, W) if k is None else (H, W, k), fill, np.float64)
        out[on] = vals
        return out
    return {"maps": {name: atlas(acc[name] / c, k) if k == 3 else atlas(acc[name][:, 0] / c[:, 0])
                     for name, k in CHANNELS},
            "seen": atlas(cnt > 0) > 0, "visible": atlas(vis_any) > 0, "on": on,
            "n_views": atlas(np.minimum(cnt, 255)).astype(np.uint8),
            "disagreement": atlas(spread), "views": used}


# ── the reference on disk and its mask ops ───────────────────────────────────────────────────

def read_ops(part: str) -> list:
    ops = run.read_json(obs_path(part, "mask_ops.json"), [])
    return [o for o in ops if isinstance(o, dict) and o.get("op") in MASK_OPS] if isinstance(ops, list) else []


def _rect(op: dict, shape) -> np.ndarray:
    """A NORMALIZED 0..1 box (x0, y0, x1, y1; x across the atlas, y down it) as a texel mask."""
    H, W = shape
    m = np.zeros((H, W), bool)
    c0, c1 = sorted((int(round(float(op["x0"]) * W)), int(round(float(op["x1"]) * W))))
    r0, r1 = sorted((int(round(float(op["y0"]) * H)), int(round(float(op["y1"]) * H))))
    m[max(r0, 0):max(r1, r0 + 1), max(c0, 0):max(c1, c0 + 1)] = True
    return m


def apply_ops(seen: np.ndarray, visible: np.ndarray, ops: list, part: str = ""):
    """The seen set after the ops, in order: (coverage, removed, added, notes)."""
    import cv2
    cov, removed, added, notes = seen.copy(), np.zeros(seen.shape, bool), np.zeros(seen.shape, bool), []
    for op in ops:
        kind = op["op"]
        if kind.endswith("_rect"):
            m = _rect(op, seen.shape)
        elif kind.endswith("_select"):
            m = load_mask(op["mask"], seen.shape) if os.path.exists(op.get("mask", "")) else np.zeros(seen.shape, bool)
        else:
            m = footprint(part, op["instance_id"])
            k = int(op.get("dilate_px") or 0)
            if k > 0 and m.any():
                m = cv2.dilate(m.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
        if kind.startswith("add"):
            m &= visible
            added |= m & ~cov
            cov |= m
            notes.append(f"{kind}: {int((m & ~seen).sum())} texels added")
        else:
            removed |= m & cov
            notes.append(f"{kind}{' ' + op['instance_id'] if 'instance_id' in op else ''}: "
                         f"{int((m & cov).sum())} texels removed")
            cov &= ~m
    return cov, removed, added, notes


def _overlay(albedo, cov, disagreeing, removed, added, path):
    img = np.asarray(albedo, np.float32).copy()
    img[~cov] *= 0.35
    for m, col in ((disagreeing, (255, 0, 255)), (removed, (255, 40, 40)), (added, (40, 220, 40))):
        img[m] = 0.4 * img[m] + 0.6 * np.asarray(col, np.float32)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)


def replay(part: str) -> dict:
    """Re-derive coverage.png and the overlay from the rasters on disk and the recorded ops; update
    observation.json. {} when no reference is on disk."""
    rec = run.read_json(obs_path(part, "observation.json"), {}) or {}
    if not (rec and os.path.exists(obs_path(part, "seen.png"))):
        return {}
    seen, on = load_mask(obs_path(part, "seen.png")), load_mask(obs_path(part, "on.png"))
    visible = load_mask(obs_path(part, "visible.png"))
    dis = np.asarray(Image.open(obs_path(part, "disagreement.png")), np.float32) / 127.0 * DISAGREE_TOL
    ops = read_ops(part)
    cov, removed, added, notes = apply_ops(seen, visible, ops, part)
    save_mask(obs_path(part, "coverage.png"), cov)
    albedo = np.asarray(Image.open(obs_path(part, "reference_albedo.png")).convert("RGB"))
    _overlay(albedo, cov, seen & (dis > DISAGREE_TOL), removed, added, obs_path(part, "mask_overlay.png"))
    frac = lambda m: round(float(m[on].mean()) if on.any() else 0.0, 4)  # noqa: E731
    rec.update({"covered_fraction": frac(cov), "seen_fraction": frac(seen), "mask_ops": len(ops),
                "mask_ops_notes": notes, "removed_fraction": frac(removed), "added_fraction": frac(added)})
    run.write_json(obs_path(part, "observation.json"), rec)
    return rec


def write_reference(part: str, o: dict) -> dict:
    """Persist an `observe` result under observed/ and replay the recorded ops over it."""
    os.makedirs(obs_path(part), exist_ok=True)
    u8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)  # noqa: E731
    for name, _ in CHANNELS:
        Image.fromarray(u8(o["maps"][name])).save(obs_path(part, f"reference_{name}.png"))
    for name in ("seen", "visible", "on"):
        save_mask(obs_path(part, f"{name}.png"), o[name])
    Image.fromarray(o["n_views"]).save(obs_path(part, "n_views.png"))
    Image.fromarray(np.clip(o["disagreement"] / DISAGREE_TOL * 127, 0, 255).astype(np.uint8)).save(
        obs_path(part, "disagreement.png"))
    seen, on = o["seen"], o["on"]
    run.write_json(obs_path(part, "observation.json"), {
        "shape": list(seen.shape), "views": o["views"], "n_views_used": len(o["views"]),
        "visible_fraction": round(float(o["visible"][on].mean()) if on.any() else 0.0, 4),
        "disagreeing_fraction": round(float((seen & (o["disagreement"] > DISAGREE_TOL))[on].mean())
                                      if on.any() else 0.0, 4),
        "single_view_fraction": round(float((o["n_views"] == 1)[on].mean()) if on.any() else 0.0, 4),
        "roughness_median": round(float(np.median(o["maps"]["roughness"][seen])) if seen.any() else 0.0, 4),
        "metallic_median": round(float(np.median(o["maps"]["metallic"][seen])) if seen.any() else 0.0, 4)})
    return replay(part)


def record_ops(part: str, ops: list, reset: bool = False) -> dict:
    """Append ops (a selection's mask copied beside them, so a replay never depends on the file it
    came from) and replay. Returns the updated observation record."""
    prev = [] if reset else read_ops(part)
    d = obs_path(part, "mask_ops")
    os.makedirs(d, exist_ok=True)
    for k, op in enumerate(ops):
        if op["op"].endswith("_select"):
            dst = os.path.join(d, f"op_{len(prev) + k:03d}.png")
            shutil.copyfile(op["mask"], dst)
            op["mask"] = dst
    run.write_json(obs_path(part, "mask_ops.json"), prev + ops)
    return replay(part)
