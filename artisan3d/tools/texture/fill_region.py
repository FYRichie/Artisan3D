"""`fill_region`: give a region of one texture unit its reflectance maps (or its glow) from a source
that exists.

    fill_region.py --unit sofa --region stain --source clone --params '{"from": "clean_seat"}'
    fill_region.py --unit wall_2 --region seam --source soften --params '{"sigma": 2.0}'
    fill_region.py --unit lamp --region shade --source maps --params '{"dir": "<a maps directory>"}'
    fill_region.py --unit sofa --region seat --source keep
    fill_region.py --unit lamp --channel glow --region base --source unlit
    fill_region.py --unit lamp --channel glow --region bulb --source emission --params '{"color": [1, 0.9, 0.7]}'
    fill_region.py --unit lamp --channel glow --region shade --source maps --params '{"dir": "<dir>"}'

A region is a UV mask made by `select_region` (texture/<unit>/regions/<name>.png); `all` is the
whole atlas. Only texels inside it change; nothing is typed, every value comes from the unit or from maps on disk.

  clone   another region of this unit onto this one (params {"from": <region name>}; the source's
          texels inside the target are not used). On a planar room part whose atlas IS its plane
          (UV an affine map of the plane) it is copy-paste: the source patch's top-left on the
          target's top-left, repeated where the target is larger (`snap_to_period` sizes the patch
          to whole repeats of a pattern). Anywhere else each target texel takes the source texel
          nearest on the surface. All the unit's maps are copied.
  soften  blur inside the region (params {"sigma": texels, default 2.0}) — albedo, roughness,
          metallic; only the unit's own texels are averaged (the gutter between charts is not).
  maps    copy the region from a directory of maps laid out on THIS unit's atlas (params
          {"dir": str, "maps": [names] (default every map the directory holds)}), e.g. a
          procedural material Blender baked onto this unit's UVs into a scratch dir. A map of
          another size is resized to the atlas.
  keep    nothing changes; the region keeps its maps (it is still a named region).

Before a fill writes, the unit's current maps are copied to texture/<unit>/history/<n>/ (n counts
up) with fill.json saying what came next. To go back: --region all --source maps --params
'{"dir": "texture/<unit>/history/<n>"}'.

--channel glow (the default is material): the region's GLOW on a light source (`add_light_source`), its
lighting/<unit>/emission.png (sRGB pattern and colour) and emission_mask.png (the texels that emit);
the reflectance maps are untouched. A light source starts emitting over its whole unit.
  unlit     the region stops emitting: mask off, emission 0.
  emission  the region emits: mask on, emission.png = params {"color": [r, g, b]} (0..1, as stored
            in the sRGB png; default white).
  maps      emission.png from a directory laid out on THIS unit's atlas (params {"dir": str}), e.g.
            a procedural glow `export_material` baked into a scratch dir; the region's texels where
            that map glows emit, the rest of the region stops. Resized to the atlas.
  keep      nothing changes.
The glow it replaces is copied to lighting/<unit>/history/<n>/ first, with fill.json; to go back,
--region all --source maps --params '{"dir": "<that history dir>"}'. A glow change re-opens
the source's solved intensity.
Prints JSON: {unit, region, source, texels, maps_written, changed_texels, history} (the glow channel
adds channel and emitting_texels) or {error}.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

import numpy as np  # noqa: E402

from artisan3d.lib import lighting, texture  # noqa: E402
from artisan3d.tools.texture import select_region as sr  # noqa: E402

SOURCES = ("clone", "soften", "maps", "keep")
GLOW_SOURCES = ("unlit", "emission", "maps", "keep")
CHANNELS = ("material", "glow")


def snapshot(uid: str, note: dict) -> str:
    """Copy the unit's current maps to history/<n>/ (n = one past the highest) with `note`."""
    root = os.path.join(texture.unit_dir(uid), "history")
    os.makedirs(root, exist_ok=True)
    n = 1 + max([int(d) for d in os.listdir(root) if d.isdigit()] or [0])
    d = os.path.join(root, str(n))
    os.makedirs(d)
    for name in texture.MAPS[texture.kind(uid)]:
        p = os.path.join(texture.unit_dir(uid), f"{name}.png")
        if os.path.exists(p):
            shutil.copy2(p, d)
    with open(os.path.join(d, "fill.json"), "w") as f:
        json.dump(note, f, indent=1)
    return d


def glow_snapshot(uid: str, note: dict) -> str:
    """Copy the light source's current glow to lighting/<unit>/history/<n>/ with `note`."""
    root = os.path.join(lighting.glow_dir(uid), "history")
    os.makedirs(root, exist_ok=True)
    n = 1 + max([int(d) for d in os.listdir(root) if d.isdigit()] or [0])
    d = os.path.join(root, str(n))
    os.makedirs(d)
    for p in (lighting.emission_path(uid), lighting.mask_path(uid)):
        if os.path.exists(p):
            shutil.copy2(p, d)
    with open(os.path.join(d, "fill.json"), "w") as f:
        json.dump(note, f, indent=1)
    return d


def plane_of_atlas(uid: str, tol: float = 1e-3):
    """When the unit's atlas IS a plane (a room part whose UVs are an affine map of its flat
    surface): M (3x3) with world = [u, v, 1] @ M. Else None."""
    if texture.kind(uid) != "surface":
        return None
    V, F, UV = texture.world_mesh(uid)
    A = np.c_[UV, np.ones(len(UV))]
    M, *_ = np.linalg.lstsq(A, V, rcond=None)
    ext = max(float(np.ptp(V, axis=0).max()), 1e-9)
    return M if float(np.abs(A @ M - V).max()) <= tol * ext else None


def _pasted(src: np.ndarray, dst: np.ndarray):
    """Copy-paste on an atlas that is its plane: each target texel takes the source texel at the
    same offset inside the source's box (top-left on top-left), the patch repeated; a texel that
    lands outside the source takes the nearest source texel."""
    from scipy.spatial import cKDTree
    sy, sx = np.nonzero(src)
    dy, dx = np.nonzero(dst)
    r0, c0 = int(sy.min()), int(sx.min())
    ph, pw = int(sy.max()) - r0 + 1, int(sx.max()) - c0 + 1
    py = r0 + (dy - int(dy.min())) % ph
    px = c0 + (dx - int(dx.min())) % pw
    off = ~src[py, px]
    if off.any():
        _, i = cKDTree(np.c_[sy, sx]).query(np.c_[py[off], px[off]], k=1)
        py[off], px[off] = sy[i], sx[i]
    return py, px


def _nearest(uid: str, src: np.ndarray, dst: np.ndarray):
    """Each target texel's nearest source texel on the surface (texel world points)."""
    from scipy.spatial import cKDTree
    world = sr.texels(uid)["world"]
    sy, sx = np.nonzero(src)
    dy, dx = np.nonzero(dst)
    _, i = cKDTree(world[sy, sx]).query(world[dy, dx], k=1)
    return sy[i], sx[i]


def fill_glow(unit: str, region: str, source: str, params: dict | None = None) -> dict:
    """The glow channel: see the module docstring."""
    from PIL import Image

    params = params or {}
    if source not in GLOW_SOURCES:
        return {"error": f"the glow channel's sources are {GLOW_SOURCES}, got {source!r}"}
    if lighting.source(unit) is None:
        return {"error": f"{unit} is not a light source (light sources: "
                         f"{[r['object_id'] for r in lighting.sources()] or 'none'}); add_light_source first"}
    if not (os.path.exists(lighting.emission_path(unit)) and os.path.exists(lighting.mask_path(unit))):
        return {"error": f"{unit} has no glow files under {lighting.glow_dir(unit)}; add_light_source "
                         "writes them"}
    dst = sr.read_region(unit, region)
    if dst is None:
        return {"error": f"no region {region!r} on {unit}; regions: {sr.regions(unit) or 'none'}"}
    dst = dst & sr.texels(unit)["mask"]
    if not dst.any():
        return {"error": f"region {region!r} holds no texel of {unit}'s mesh"}
    out = {"unit": unit, "region": region, "source": source, "channel": "glow", "texels": int(dst.sum())}
    if source == "keep":
        return {**out, "maps_written": [], "changed_texels": 0, "history": None}
    e0, m0 = lighting.read_glow(unit)
    if e0.shape[:2] != dst.shape or m0.shape != dst.shape:
        return {"error": f"{unit}'s glow is {e0.shape[1]}x{e0.shape[0]}, its atlas "
                         f"{dst.shape[1]}x{dst.shape[0]}; add_light_source writes it again at the atlas size"}
    e, m = e0.copy(), m0.copy()
    if source == "unlit":
        m[dst] = False
        e[dst] = 0.0
    elif source == "emission":
        c = params.get("color", [1.0, 1.0, 1.0])
        try:
            c = np.asarray(c, np.float32).reshape(3)
        except (TypeError, ValueError):
            return {"error": f"emission's params {{\"color\": [r, g, b]}} in 0..1, got {c!r}"}
        if not (np.isfinite(c).all() and (c >= 0).all() and (c <= 1).all()
                and int((c * 255 + 0.5).max()) > lighting.OUTSIDE_MAX):
            return {"error": f"emission's color is [r, g, b] in 0..1 that glows (some channel above "
                             f"{lighting.OUTSIDE_MAX}/255), got {c.tolist()}"}
        m[dst] = True
        e[dst] = c
    elif source == "maps":
        d = params.get("dir", "")
        p = os.path.join(d, lighting.EMISSION) if d else ""
        if not (p and os.path.exists(p)):
            return {"error": "maps on the glow channel needs params {\"dir\": <a directory holding "
                             f"{lighting.EMISSION}>}}" + (f"; {p} does not exist" if p else "")}
        im = Image.open(p).convert("RGB")
        H, W = dst.shape
        if im.size != (W, H):
            im = im.resize((W, H), Image.BILINEAR)
        b = np.asarray(im, np.float32) / 255.0
        glows = (b * 255.0 + 0.5).astype(np.int32).max(-1) > lighting.OUTSIDE_MAX
        m[dst] = glows[dst]
        e[dst] = np.where(glows[dst][:, None], b[dst], 0.0)
    q = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)  # noqa: E731
    changed = (q(e) != q(e0)).any(-1) | (m != m0)
    hist = glow_snapshot(unit, {"source": source, "region": region, "params": params})
    glow = lighting.write_glow(unit, emission=e, mask=m)
    if changed.any():
        def unsolve(rec):
            for r in rec["light_sources"]:
                if r["object_id"] == unit:
                    r["solved"] = False
            return rec
        lighting.update(unsolve)
    return {**out, "maps_written": [lighting.EMISSION, lighting.MASK], "changed_texels": int(changed.sum()),
            "emitting_texels": glow["texels"], "history": hist}


def fill_region(unit: str, region: str, source: str, params: dict | None = None,
                channel: str = "material") -> dict:
    from PIL import Image
    from scipy import ndimage

    params = params or {}
    try:
        texture.kind(unit)
    except KeyError as e:
        return {"error": str(e)}
    if channel not in CHANNELS:
        return {"error": f"channel must be one of {CHANNELS}, got {channel!r}"}
    if channel == "glow":
        return fill_glow(unit, region, source, params)
    if source not in SOURCES:
        return {"error": f"source must be one of {SOURCES}, got {source!r}"}
    dst = sr.read_region(unit, region)
    if dst is None:
        return {"error": f"no region {region!r} on {unit}; regions: {sr.regions(unit) or 'none'}"}
    cover = sr.texels(unit)["mask"]
    dst = dst & cover
    if not dst.any():
        return {"error": f"region {region!r} holds no texel of {unit}'s mesh"}
    out = {"unit": unit, "region": region, "source": source, "texels": int(dst.sum())}
    if source == "keep":
        return {**out, "maps_written": [], "changed_texels": 0, "history": None}
    maps = texture.read_maps(unit)
    new: dict = {}
    if source == "clone":
        name = params.get("from", "")
        src = sr.read_region(unit, name) if name else None
        if src is None:
            return {"error": f"clone needs params {{\"from\": <region name>}}; regions: {sr.regions(unit)}"}
        src = src & cover & ~dst
        if not src.any():
            return {"error": f"region {name!r} holds no texel of {unit} outside {region!r}"}
        planar = plane_of_atlas(unit) is not None
        sy, sx = _pasted(src, dst) if planar else _nearest(unit, src, dst)
        dy, dx = np.nonzero(dst)
        for k, a in maps.items():
            b = a.copy()
            b[dy, dx] = a[sy, sx]
            new[k] = b
        out["clone"] = "copy-paste (the atlas is the plane)" if planar else "nearest on the surface"
    elif source == "soften":
        sigma = float(params.get("sigma", 2.0))
        w = ndimage.gaussian_filter(cover.astype(np.float32), sigma)
        for k in ("albedo", "roughness", "metallic"):
            if k not in maps:
                continue
            a = maps[k]
            chans = a[..., None] if a.ndim == 2 else a
            blur = np.stack([ndimage.gaussian_filter(chans[..., c] * cover, sigma) for c in range(chans.shape[-1])], -1)
            blur = blur / np.maximum(w, 1e-6)[..., None]
            blur = blur[..., 0] if a.ndim == 2 else blur
            m = dst[..., None] if a.ndim == 3 else dst
            new[k] = np.where(m, blur, a)
    elif source == "maps":
        d = params.get("dir", "")
        if not d or not os.path.isdir(d):
            return {"error": "maps needs params {\"dir\": <an existing directory of maps>}"}
        H, W = dst.shape
        names = params.get("maps") or list(texture.MAPS[texture.kind(unit)])
        for k in names:
            p = os.path.join(d, f"{k}.png")
            if k not in texture.MAPS[texture.kind(unit)] or not os.path.exists(p):
                continue
            im = Image.open(p).convert("L" if k in texture.GRAY else "RGB")
            if im.size != (W, H):
                im = im.resize((W, H), Image.BILINEAR)
            b = np.asarray(im, np.float32) / 255.0
            a = maps.get(k)
            if a is None:
                a = np.zeros_like(b)
            m = dst[..., None] if b.ndim == 3 else dst
            new[k] = np.where(m, b, a)
        if not new:
            return {"error": f"{d} holds none of {names} as <name>.png"}
    changed = np.zeros(dst.shape, bool)
    for k, b in new.items():
        a = maps.get(k)
        q = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)  # noqa: E731
        diff = q(b) != (q(a) if a is not None else q(np.zeros_like(b)))
        changed |= diff.any(-1) if diff.ndim == 3 else diff
    hist = snapshot(unit, {"source": source, "region": region, "params": params})
    texture.write_maps(unit, new)
    return {**out, "maps_written": sorted(new), "changed_texels": int(changed.sum()), "history": hist}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unit", required=True, help="an object's instance_id or a room part's part_id")
    ap.add_argument("--region", required=True, help="a region made by select_region")
    ap.add_argument("--source", required=True, choices=sorted(set(SOURCES) | set(GLOW_SOURCES)),
                    help=f"material: {', '.join(SOURCES)}; glow: {', '.join(GLOW_SOURCES)}")
    ap.add_argument("--params", default="{}", help="the source's parameters as JSON")
    ap.add_argument("--channel", default="material", choices=CHANNELS,
                    help="material (the reflectance maps, default) or glow (a light source's emission)")
    a = ap.parse_args()
    try:
        params = json.loads(a.params or "{}")
    except ValueError as e:
        print(json.dumps({"error": f"--params is not JSON: {e}"}))
        return
    print(json.dumps(fill_region(a.unit, a.region, a.source, params, a.channel)))


if __name__ == "__main__":
    main()
