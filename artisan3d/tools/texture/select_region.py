"""`select_region`: a region of one texture unit, picked in an input view and carried onto its atlas.

    select_region.py --unit sofa --name cushion --view 3 --sam3 --text "seat cushion"
    select_region.py --unit sofa --name cushion --view 3 --sam3 --box 410 220 690 610
    select_region.py --unit sofa --name cushion --view 3 --sam3 --point 552 431 [--point ...]
    select_region.py --unit wall_2 --name stain --view 5 --mask <a view-space mask png>
    ... [--grow-px 4] [--op add|subtract|intersect|replace] [--segments clip|whole]

A REGION is a UV mask: an L png at the unit's atlas size (its albedo's), white = in, at
texture/<unit>/regions/<name>.png. It holds every texel whose surface the masked pixels of view
--view see: each texel's world point (`texture.uv_raster`) is projected into the view and taken
when the unit is the frontmost surface there (`texture.view_raster`) at that texel's depth
(within --tol-m) and the pixel is in the mask. Texels finer than the pixels all take their pixel,
so a region is solid; --close-px (default 2) then closes pinholes on the atlas. What the view does
not see is not in the region: pick it again from another view with --op add.

--mask: a view-space png at the frame's size (white = in). --sam3: SAM 3 in that view (--text,
--box, --point as in tools/shared/sam3.py); every returned mask is used unless --keep best. The
view mask used is written beside the region (regions/views/<name>_view<V>.png) to look at.
--grow-px dilates the VIEW mask by that many pixels before it is carried over.
--op combines with an existing region of that name: add (default; a new name is just the pick),
subtract, intersect, replace.
--segments bounds the pick by the mesh's segments (faces joined across edges sharper than
--crease-deg, default 30, split): clip = keep the pick inside the segments it covers at least half
of (or the one holding most of it), whole = take those segments entire.

Prints JSON: {unit, region, region_path, texels, share_of_unit, view, view_px_masked,
view_px_on_unit, texels_seen_in_view, op, segments?, view_mask_path} or {error}. Nothing else in
the unit changes; `fill_region` fills a region.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import run, texture  # noqa: E402

#: A segment is taken by a pick that covers at least this share of it (`--segments`).
SEGMENT_TAKE_SHARE = 0.5


# ── shared by the texture tools and forkables: the atlas, regions, view -> atlas ─────────────────

def atlas_shape(uid: str) -> tuple[int, int]:
    """(H, W) of the unit's atlas: its albedo's size, else (a room part before its first fill) the
    atlas `prepare_surface` recorded in surface.json."""
    from PIL import Image
    p = os.path.join(texture.unit_dir(uid), "albedo.png")
    if os.path.exists(p):
        w, h = Image.open(p).size
        return h, w
    rec = run.read_json(os.path.join(texture.unit_dir(uid), "surface.json"), {}) or {}
    if rec.get("shape"):
        return int(rec["shape"][0]), int(rec["shape"][1])
    raise FileNotFoundError(f"{uid} has no albedo.png and no surface.json yet ({texture.unit_dir(uid)})")


_UVR: dict = {}


def texels(uid: str) -> dict:
    """`texture.uv_raster` at the unit's atlas size, once per process."""
    if uid not in _UVR:
        _UVR[uid] = texture.uv_raster(uid, atlas_shape(uid))
    return _UVR[uid]


def region_path(uid: str, name: str) -> str:
    return os.path.join(texture.unit_dir(uid), "regions", f"{name}.png")


#: The region every tool reads as the whole atlas (gutter included); no pick may take its name.
ALL = "all"


def read_region(uid: str, name: str) -> np.ndarray | None:
    from PIL import Image
    if name == ALL:
        return np.ones(atlas_shape(uid), bool)
    p = region_path(uid, name)
    if not os.path.exists(p):
        return None
    m = np.asarray(Image.open(p).convert("L")) >= 128
    if m.shape != atlas_shape(uid):
        raise ValueError(f"region {name!r} is {m.shape[::-1]}, the atlas is {atlas_shape(uid)[::-1]}")
    return m


def write_region(uid: str, name: str, mask: np.ndarray) -> str:
    from PIL import Image
    if name == ALL:
        raise ValueError(f"{ALL!r} is the whole atlas; give the region another name")
    p = region_path(uid, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(p)
    return p


def regions(uid: str) -> list:
    d = os.path.join(texture.unit_dir(uid), "regions")
    return sorted(f[:-4] for f in os.listdir(d) if f.endswith(".png")) if os.path.isdir(d) else []


def texels_in_view(uid: str, view: int, tol_m: float = 0.02):
    """Which texels view `view` sees, and at which pixel: (seen (H, W) bool, row (H, W), col (H, W))
    with -1 where unseen. A texel is seen when its world point projects onto a pixel where the
    unit is frontmost (`texture.view_raster`) and that pixel's surface is the texel's own: the same
    face, or a face whose plane meets the texel's ray within `tol_m` of the texel."""
    from artisan3d.forkable.shared import cross_view_ref as cvr

    uvr = texels(uid)
    V, F, _ = texture.world_mesh(uid)
    vr = texture.view_raster(uid, view, tol_m=tol_m)
    p = run.views()[view]
    Wv, Hv = int(p["width"]), int(p["height"])
    K = cvr.intrinsics(p, Hv, Wv)
    c2w = cvr.c2w(p)
    w2c = np.linalg.inv(c2w)
    H, W = uvr["mask"].shape
    seen = np.zeros((H, W), bool)
    row = np.full((H, W), -1, np.int64)
    col = np.full((H, W), -1, np.int64)
    ys, xs = np.nonzero(uvr["mask"])
    X = uvr["world"][ys, xs]
    c = X @ w2c[:3, :3].T + w2c[:3, 3]
    w = -c[:, 2]
    ok = w > 1e-4
    w_ = np.where(ok, w, 1.0)
    u = K[0, 0] * c[:, 0] / w_ + K[0, 2]           # the pixel convention of view_raster's clip
    v = -K[1, 1] * c[:, 1] / w_ + K[1, 2]
    ok &= (u >= 0) & (u < Wv) & (v >= 0) & (v < Hv)
    ys, xs, X, w, u, v = ys[ok], xs[ok], X[ok], w[ok], u[ok], v[ok]
    pr, pc = v.astype(np.int64), u.astype(np.int64)
    fp = vr["face"][pr, pc]
    ok = fp >= 0
    ys, xs, X, w, pr, pc, fp = ys[ok], xs[ok], X[ok], w[ok], pr[ok], pc[ok], fp[ok]
    ft = uvr["face"][ys, xs]
    a, b, cc = V[F[fp, 0]], V[F[fp, 1]], V[F[fp, 2]]
    n = np.cross(b - a, cc - a)
    C = c2w[:3, 3]
    d = X - C
    nd = np.einsum("ij,ij->i", n, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.einsum("ij,ij->i", n, a - C) / nd
    near = np.isfinite(t) & (np.abs(t - 1.0) * w <= tol_m)
    ok = (fp == ft) | near
    seen[ys[ok], xs[ok]] = True
    row[ys[ok], xs[ok]] = pr[ok]
    col[ys[ok], xs[ok]] = pc[ok]
    return seen, row, col


def view_mask_to_atlas(uid: str, view: int, mask: np.ndarray, tol_m: float = 0.02):
    """A view-space bool mask -> (the texels its pixels see, the texels the view sees at all)."""
    seen, row, col = texels_in_view(uid, view, tol_m)
    out = np.zeros_like(seen)
    out[seen] = mask[row[seen], col[seen]]
    return out, seen


def segment_labels(uid: str, crease_deg: float = 30.0) -> np.ndarray:
    """Per face of the unit's UV mesh: its segment (faces joined across edges bent less than
    `crease_deg`; vertices welded by position first, so a UV seam does not split a segment)."""
    import trimesh
    V, F, _ = texture.world_mesh(uid)
    scale = max(float(np.ptp(V, axis=0).max()), 1e-9)
    _, inv = np.unique(np.round(V / (scale * 1e-6)).astype(np.int64), axis=0, return_inverse=True)
    m = trimesh.Trimesh(V, inv.reshape(-1)[F], process=False)
    adj, ang = m.face_adjacency, m.face_adjacency_angles
    keep = adj[ang < np.radians(crease_deg)]
    return trimesh.graph.connected_component_labels(keep, node_count=len(F))


def bound_by_segments(uid: str, pick: np.ndarray, mode: str, crease_deg: float = 30.0):
    """The pick kept inside (clip) or extended to (whole) the segments it anchors in; and those
    segments as [(segment, texels in it)]."""
    uvr = texels(uid)
    seg_f = segment_labels(uid, crease_deg)
    seg = np.where(uvr["mask"], seg_f[np.clip(uvr["face"], 0, None)], -1)
    n = int(seg.max()) + 1
    total = np.bincount(seg[seg >= 0], minlength=n)
    picked = np.bincount(seg[(seg >= 0) & pick], minlength=n)
    share = np.where(total > 0, picked / np.maximum(total, 1), 0.0)
    take = share >= SEGMENT_TAKE_SHARE
    if not take.any() and picked.any():
        take[int(picked.argmax())] = True
    bound = (seg >= 0) & take[np.clip(seg, 0, None)]
    out = bound if mode == "whole" else pick & bound
    ids = np.nonzero(take)[0]
    return out, sorted(((int(i), int(total[i])) for i in ids), key=lambda x: -x[1])


# ── the tool ──────────────────────────────────────────────────────────────────────────────────

def _view_mask(view: int, mask_path: str, sam3: bool, text: str, box, point, conf: float,
               keep: str) -> np.ndarray:
    from PIL import Image
    p = run.views()[view]
    Hv, Wv = int(p["height"]), int(p["width"])
    if mask_path:
        im = Image.open(mask_path).convert("L")
        if im.size != (Wv, Hv):
            im = im.resize((Wv, Hv), Image.NEAREST)
        return np.asarray(im) >= 128
    if not sam3:
        raise ValueError("give --mask or --sam3")
    from artisan3d.lib import models
    found = models.sam3_masks(p["rgb_path"], text=text or None, boxes=box or None,
                              points=point or None, conf=conf)
    if not found:
        raise ValueError("SAM 3 found nothing for that prompt in this view")
    if keep == "best":
        found = [max(found, key=lambda c: c[2])]
    m = np.zeros((Hv, Wv), bool)
    for mk, _, _ in found:
        m |= np.asarray(mk, bool)
    return m


def select_region(unit: str, name: str, view: int, mask: str = "", sam3: bool = False,
                  text: str = "", box=None, point=None, conf: float = 0.3, keep: str = "all",
                  grow_px: int = 0, close_px: int = 2, op: str = "add", segments: str = "",
                  crease_deg: float = 30.0, tol_m: float = 0.02) -> dict:
    from PIL import Image
    from scipy import ndimage

    texture.kind(unit)
    views = run.views()
    if not 0 <= view < len(views):
        return {"error": f"no view {view}: the run has views 0..{len(views) - 1}"}
    if not name or any(ch in name for ch in "/\\ "):
        return {"error": f"region name {name!r}: one word, no slash or space"}
    try:
        vm = _view_mask(view, mask, sam3, text, box, point, conf, keep)
    except (ValueError, OSError) as e:
        return {"error": str(e)}
    if grow_px > 0:
        vm = ndimage.binary_dilation(vm, np.ones((3, 3), bool), iterations=int(grow_px))
    vdir = os.path.join(texture.unit_dir(unit), "regions", "views")
    os.makedirs(vdir, exist_ok=True)
    vpath = os.path.join(vdir, f"{name}_view{view:03d}.png")
    Image.fromarray(np.where(vm, 255, 0).astype(np.uint8)).save(vpath)

    pick, seen = view_mask_to_atlas(unit, view, vm, tol_m)
    cover = texels(unit)["mask"]
    if close_px > 0 and pick.any():
        pick = ndimage.binary_closing(pick, np.ones((3, 3), bool), iterations=int(close_px)) & cover
    out = {}
    if segments in ("clip", "whole") and pick.any():
        pick, segs = bound_by_segments(unit, pick, segments, crease_deg)
        out["segments"] = segs[:20]
    vr = texture.view_raster(unit, view, tol_m=tol_m)
    old = read_region(unit, name)
    if old is None or op == "replace":
        new = pick
    elif op == "add":
        new = old | pick
    elif op == "subtract":
        new = old & ~pick
    elif op == "intersect":
        new = old & pick
    else:
        return {"error": f"op must be add, subtract, intersect or replace, got {op!r}"}
    if not new.any():
        return {"error": f"the region would hold no texel of {unit} (the pick took {int(pick.sum())} "
                         f"texels; the view sees {int(seen.sum())}); nothing was written",
                "view_mask_path": vpath}
    path = write_region(unit, name, new)
    return {"unit": unit, "region": name, "region_path": path, "texels": int(new.sum()),
            "share_of_unit": round(float(new.sum()) / max(int(cover.sum()), 1), 4), "view": view,
            "view_px_masked": int(vm.sum()), "view_px_on_unit": int((vm & vr["mask"]).sum()),
            "texels_seen_in_view": int(seen.sum()), "op": op if old is not None else "new",
            **out, "view_mask_path": vpath}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unit", required=True, help="an object's instance_id or a room part's part_id")
    ap.add_argument("--name", required=True, help="the region's name")
    ap.add_argument("--view", type=int, required=True, help="the input view the pick is made in")
    ap.add_argument("--mask", default="", help="a view-space mask png (white = in)")
    ap.add_argument("--sam3", action="store_true", help="SAM 3 in that view (--text / --box / --point)")
    ap.add_argument("--text", default="")
    ap.add_argument("--box", type=float, nargs=4, action="append", metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--point", type=float, nargs=2, action="append", metavar=("X", "Y"))
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--keep", choices=["all", "best"], default="all")
    ap.add_argument("--grow-px", type=int, default=0, help="dilate the view mask first (pixels)")
    ap.add_argument("--close-px", type=int, default=2, help="close pinholes on the atlas (texels)")
    ap.add_argument("--op", choices=["add", "subtract", "intersect", "replace"], default="add")
    ap.add_argument("--segments", choices=["", "clip", "whole"], default="")
    ap.add_argument("--crease-deg", type=float, default=30.0)
    ap.add_argument("--tol-m", type=float, default=0.02)
    a = ap.parse_args()
    if not a.mask and not (a.sam3 and (a.text or a.box or a.point)):
        ap.error("give --mask, or --sam3 with --text, --box or --point")
    print(json.dumps(select_region(a.unit, a.name, a.view, a.mask, a.sam3, a.text, a.box, a.point,
                                   a.conf, a.keep, a.grow_px, a.close_px, a.op, a.segments,
                                   a.crease_deg, a.tol_m)))


if __name__ == "__main__":
    main()
