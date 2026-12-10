"""Snap a copy-paste patch on a planar room part to whole repeats of its pattern — run or fork it
before `fill_region --source clone` on a tiled floor or wall.

On a part whose atlas IS its plane, `clone` is copy-paste: the source patch repeated across the
target, one repeat the patch's own size. A patch picked by eye is never a whole number of pattern
periods, so every repeat shifts the pattern by the remainder (a seam at each patch width); and the
paste continues the pattern AROUND the target only when the target sits a whole number of periods
from the source. Measuring the period and snapping both boxes fixes the two.

How: the source region's bounding box on the map; the period along each atlas axis is the first
strong peak of the patch's autocorrelation (the shift at which the pattern best matches itself);
when a target is given, the source box starts later inside the source region by the remainder so
the target sits whole periods from it (move "source", default: the target is what must be covered
and stays), or the target box moves by up to half a period (move "target"); the source box is then
trimmed to whole periods along each axis the paste repeats on. Fork it when the pattern repeats
along a slant (a lattice turned on the atlas has no period along its axes), holds two periods at
once, or reads better on another map.

args (--json): {unit: str, source: str (a region name), target: str (optional, a region name),
                move: "source" (default) | "target",
                map: "albedo" (default) | "roughness" | ..., min_period_m: float (default 0.02),
                min_strength: float (default 0.3, the weakest repeat that is snapped),
                write: bool (default true: write the snapped boxes as regions),
                source_out: str (default "<source>_snapped"), target_out: str (default
                "<target>_snapped", written only when the target moves)}
returns:       {period_m: [along the atlas width, along its height] (null: no clear repeat),
                period_texels: [...], strength: [...] (peak prominence, 0..2),
                source_box: [row0, col0, row1, col1] (atlas texels, end exclusive),
                target_box: [...] (when a target is given), regions: {name: path}, note}
A written region is the snapped box, on the unit's texels only. Then:
fill_region --unit U --region <target> --source clone --params '{"from": "<source>_snapped"}'.
"""
import numpy as np

from artisan3d.forkable._io import main


def _period(profile, lo):
    """(lag, strength) of the first autocorrelation peak past `lo` within 80% of the most prominent
    one; strength = the peak's prominence over the deepest trough before it (0..2). A pattern
    constant along an axis matches itself at every shift: no trough, no period there."""
    if len(profile) - lo < 3:
        return None, 0.0
    peaks = [i for i in range(max(lo, 1), len(profile) - 1)
             if profile[i] >= profile[i - 1] and profile[i] >= profile[i + 1]]
    prom = {i: float(profile[i] - profile[:i + 1].min()) for i in peaks}
    if not prom or max(prom.values()) <= 0:
        return None, 0.0
    best = max(prom.values())
    lag = next(i for i in peaks if prom[i] >= 0.8 * best)
    return lag, prom[lag]


def _autocorrelation(patch):
    """Normalised autocorrelation of a zero-mean patch, each lag divided by its overlap."""
    h, w = patch.shape
    x = patch - patch.mean()
    F = np.fft.rfft2(x, s=(2 * h, 2 * w))
    ac = np.fft.irfft2(F * np.conj(F), s=(2 * h, 2 * w))[:h, :w]
    ac = ac / np.outer(np.arange(h, 0, -1), np.arange(w, 0, -1))
    return ac / max(ac[0, 0], 1e-12)


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    return [int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1]


def run(args: dict) -> dict:
    from artisan3d.lib import texture
    from artisan3d.tools.texture import fill_region as fr
    from artisan3d.tools.texture import select_region as sr

    uid = args["unit"]
    M = fr.plane_of_atlas(uid)
    if M is None:
        return {"error": f"{uid} is not a planar room part whose atlas is its plane; clone there is "
                         f"nearest-on-surface, which has no patch to snap"}
    src = sr.read_region(uid, args["source"])
    if src is None:
        return {"error": f"no region {args['source']!r} on {uid}; regions: {sr.regions(uid)}"}
    cover = sr.texels(uid)["mask"]
    src &= cover
    if not src.any():
        return {"error": f"region {args['source']!r} holds no texel of {uid}"}
    H, W = src.shape
    arr = texture.read_maps(uid, [args.get("map", "albedo")]).get(args.get("map", "albedo"))
    if arr is None:
        return {"error": f"{uid} has no {args.get('map', 'albedo')} map"}
    lum = arr.mean(-1) if arr.ndim == 3 else arr
    r0, c0, r1, c1 = _bbox(src)
    ac = _autocorrelation(lum[r0:r1, c0:c1].astype(np.float64))
    # world metres per texel: u runs along the width (W texels), v up the height (H texels)
    ppm_w, ppm_h = W / max(np.linalg.norm(M[0]), 1e-9), H / max(np.linalg.norm(M[1]), 1e-9)
    m = float(args.get("min_period_m", 0.02))
    weakest = float(args.get("min_strength", 0.3))
    lag_c, s_c = _period(ac[0, :max(2, (c1 - c0) // 2)], max(2, int(m * ppm_w)))
    lag_r, s_r = _period(ac[:max(2, (r1 - r0) // 2), 0], max(2, int(m * ppm_h)))
    lag_c = lag_c if lag_c and s_c >= weakest else None
    lag_r = lag_r if lag_r and s_r >= weakest else None

    tb = None
    if args.get("target"):
        dst = sr.read_region(uid, args["target"])
        if dst is None:
            return {"error": f"no region {args['target']!r} on {uid}; regions: {sr.regions(uid)}"}
        dst &= cover
        tb = _bbox(dst) if dst.any() else None
    # trim an axis only where the paste repeats along it (the target is longer there): a band
    # repeated along its length has no period across it. With no target both axes are trimmed.
    rep_r = tb is None or (tb[2] - tb[0]) > (r1 - r0)
    rep_c = tb is None or (tb[3] - tb[1]) > (c1 - c0)

    def trim(lo, hi, lag, repeats):
        return hi if lag is None or not repeats else lo + max(1, (hi - lo) // lag) * lag

    move = args.get("move", "source")
    notes = []
    s0, sc0 = r0, c0
    if tb is not None and move == "source":
        # the target stays (it is what must be covered): the source box starts later inside the
        # source region by the remainder, so the target sits whole periods from it
        for axis, lag, lo, hi, t in (("rows", lag_r, r0, r1, tb[0]), ("cols", lag_c, c0, c1, tb[1])):
            if lag is None:
                continue
            delta = (t - lo) % lag
            if hi - (lo + delta) < min(lag, 8):
                notes.append(f"the source is too short along its {axis} to move {delta} texels into "
                             f"phase: left as drawn there")
                continue
            if axis == "rows":
                s0 = lo + delta
            else:
                sc0 = lo + delta
        notes.append(f"source moved {sc0 - c0} x {s0 - r0} texels so the paste is in phase with the "
                     f"pattern around the target")
    sbox = [s0, sc0, trim(s0, r1, lag_r, rep_r), trim(sc0, c1, lag_c, rep_c)]
    out = {"period_m": [round(lag_c / ppm_w, 4) if lag_c else None, round(lag_r / ppm_h, 4) if lag_r else None],
           "period_texels": [lag_c, lag_r], "strength": [round(s_c, 3), round(s_r, 3)],
           "source_box": sbox, "regions": {}}
    notes.insert(0, f"source {c1 - c0}x{r1 - r0} texels kept as {sbox[3] - sbox[1]}x{sbox[2] - sbox[0]}")
    boxes = {args.get("source_out") or f"{args['source']}_snapped": sbox}
    if tb is not None and move == "source":
        out["target_box"] = tb
    elif tb is not None:
        t0, u0, t1, u1 = tb
        dr = 0 if lag_r is None else int(round((t0 - r0) / lag_r)) * lag_r - (t0 - r0)
        dc = 0 if lag_c is None else int(round((u0 - c0) / lag_c)) * lag_c - (u0 - c0)
        tbox = [min(max(t0 + dr, 0), H - 1), min(max(u0 + dc, 0), W - 1), min(max(t1 + dr, 1), H),
                min(max(u1 + dc, 1), W)]
        out["target_box"] = tbox
        boxes[args.get("target_out") or f"{args['target']}_snapped"] = tbox
        notes.append(f"target moved {dc} x {dr} texels so the paste is in phase with the pattern around it")
    if lag_c is None or lag_r is None:
        notes.append("no clear repeat along " + " and ".join(
            n for n, lag in (("the width", lag_c), ("the height", lag_r)) if lag is None) + ": left as drawn")
    if args.get("write", True):
        for name, (a, b, c, d) in boxes.items():
            mk = np.zeros((H, W), bool)
            mk[a:c, b:d] = True
            out["regions"][name] = sr.write_region(uid, name, mk & cover)
    out["note"] = "; ".join(notes) + "."
    return out


if __name__ == "__main__":
    main(run)
