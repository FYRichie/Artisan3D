"""Read a room part's repeating pattern off ONE photograph — before you author its material.

The part's room-facing plane is rectified out of one input view at a metric scale: a texel of the
plane is taken where the scene on disk is frontmost at the texel's point (the rasterized depth meets
the plane there) and no instance mask covers its pixel, so a niche, an opening or an object in front
is left out. One view, never a mean over views: the views land the same pattern centimetres apart,
and a mean blurs it. The default view is the one that resolves the most of the region (each texel
counted by how much of a texel its photo pixel covers, at most one).

With its slow shading divided out (each texel over the local mean brightness), it measures the
REPEAT along the plane's u (across) and v (up): autocorrelation peaks of the pattern's detail and
whole multiples of the shortest (tiles whose colours repeat every few tiles), the one whose mean
cell best predicts held-out repeats, refined to sub-texel. Then the MEAN CELL (every repeat in the
region averaged: the noise goes, the pattern stays sharp, colours that differ from tile to tile
average out), the two shortest repeats in any direction (a diamond or hex lattice repeats along
slants), the region's main colours, and the heights where the pattern changes (a dado, a frieze, a
field). Colours are the photograph's: they hold the room's light, so read them as relative; `fit`
measures values under the solved light. A sun patch or a cast shadow is light, not pattern: keep
it out of box_m.

Positions are metres on the plane: x along u from the part's left edge, y along v from its bottom
edge, as photo.png is labelled and as `box_m` takes them. `mapping` turns a world position P into
the cell's coordinates: s = (P·u_axis - u_offset_m) / cell_m[0], t = (P·v_axis - v_offset_m) /
cell_m[1], repeating every 1 (s right, t up). Fork it when a pattern needs another measure (a
repeat that drifts, a pattern on a curved part).

args (--json): {part: str, view: int (default: the view that resolves the most of the region),
                box_m: [x_lo, y_lo, x_hi, y_hi] (default the whole plane; a null keeps that edge),
                repeat_m: [along u, along v] (default measured; a null = no repeat that way),
                min_period_m: float (default 0.03), max_period_m: float (default 1.5),
                px_per_m: float (default 256, lowered so the region's long side is at most 2048),
                colors: int (default 5), out: str (default texture/<part>/period/)}
returns:       {part, view, views: [{view, resolved}], box_m (the region cut to what the view
                saw), px_per_m, seen_fraction (of that box),
                repeat_m: [w, h] (null: no repeat that way, the cell spans the region),
                explained (share of the region's colour variance the mean cell explains on
                held-out repeats: the cell of every other repeat predicting the rest; null with
                no repeat), candidates: [{repeat_m, explained}],
                lattice_m: [[du, dv], [du, dv]] (the two shortest repeats, any direction; null
                when none), cell_m: [w, h], origin_m: [x, y] (the cell's lower-left on the plane),
                palette: [{srgb, share}], bands: [{y_m: [lo, hi], srgb}],
                mapping: {u_axis, v_axis, u_offset_m, v_offset_m, cell_m},
                files: {photo, cell, cell_2x2, check}, note}
photo.png     the rectified region (grey: not seen in that view), a 0.1 m grid labelled every 0.5 m
cell.png      the mean cell at the region's scale (left to right = +u, the top row is the cell's top)
cell_2x2.png  the cell tiled 2 x 2 and enlarged: a seam inside it means the repeat is off
check.png     the photo (shading divided out), the mean cell tiled over it, and their difference x3:
              where the repeat does not explain the photo (another band, an object, light)
"""
import os

import numpy as np

from artisan3d.forkable._io import main

MAX_SIDE = 2048
SAMPLE = 200_000                # texels the repeat is chosen on


# ── the rectified photo ──────────────────────────────────────────────────────────────────────

def _plane(part, turn_deg=0.0):
    """The part's room-facing plane (`surface.room_plane`). On a floor or ceiling u is turned to the
    main direction of the plane's outline edges (the walls'), the way tiles are laid; a wall keeps u
    horizontal along it. Then u and v turn by turn_deg (counter-clockwise, u toward v)."""
    from artisan3d.lib import surface, texture
    V, F, _ = texture.source_mesh(part)
    rec = surface.record(part)
    pl = dict(rec["plane"]) if rec.get("plane") else surface.room_plane(V, F)
    o, u, v, n = (np.asarray(pl[k], float) for k in ("origin", "u", "v", "normal"))
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    main = F[(fn / np.maximum(np.linalg.norm(fn, axis=1), 1e-20)[:, None]) @ n > np.cos(np.radians(10))]
    if abs(n[2]) >= 0.5 and len(main):
        e = np.sort(np.concatenate([main[:, [0, 1]], main[:, [1, 2]], main[:, [2, 0]]]), 1)
        e, k = np.unique(e, axis=0, return_counts=True)
        d = V[e[k == 1, 1]] - V[e[k == 1, 0]]                      # the outline's edges
        ang = np.degrees(np.arctan2(d @ v, d @ u)) % 90.0
        hist = np.bincount(np.round(ang).astype(int) % 90, np.linalg.norm(d, axis=1), 90)
        th = np.radians(float(np.argmax(np.convolve(np.r_[hist[-2:], hist, hist[:2]], np.ones(5), "valid"))))
        u = np.cos(th) * u + np.sin(th) * v
        v = np.cross(n, u)
    if turn_deg:
        t = np.radians(turn_deg)
        u, v = np.cos(t) * u + np.sin(t) * v, -np.sin(t) * u + np.cos(t) * v
    P = V[np.unique(main)] if len(main) else V
    a, b = (P - o) @ u, (P - o) @ v
    pl.update(u=u.tolist(), v=v.tolist(), a_min=float(a.min()), a_max=float(a.max()),
              b_min=float(b.min()), b_max=float(b.max()))
    return pl


def _bilinear(img, x, y):
    """img sampled at continuous pixel coordinates (pixel i spans [i, i + 1))."""
    H, W = img.shape[:2]
    x, y = np.clip(x - 0.5, 0, W - 1), np.clip(y - 0.5, 0, H - 1)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy)
            + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy)


def _look(P, normal, pose, depth, fg, ppm):
    """(seen (n,), x, y (continuous pixel coordinates), resolved (n,) in 0..1) of plane points P (a
    CUDA tensor) in one view: in front of the camera, inside the frame, the scene's depth there
    meeting the point (2 cm or two pixels), no instance mask on the pixel."""
    import torch

    from artisan3d.forkable.shared import cross_view_ref as cvr
    H, W = depth.shape
    K, c2w = cvr.intrinsics(pose, H, W), cvr.c2w(pose)
    w2c = torch.tensor(np.linalg.inv(c2w), dtype=P.dtype, device=P.device)
    c = P @ w2c[:3, :3].T + w2c[:3, 3]
    d = -c[:, 2]
    ds = torch.where(d > 1e-6, d, torch.ones_like(d))
    x, y = K[0, 2] + K[0, 0] * c[:, 0] / ds, K[1, 2] - K[1, 1] * c[:, 1] / ds
    ok = (d > 1e-6) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    xi = torch.where(ok, x, torch.zeros_like(x)).long()
    yi = torch.where(ok, y, torch.zeros_like(y)).long()
    sd = torch.tensor(depth, dtype=P.dtype, device=P.device)[yi, xi]
    seen = ok & torch.isfinite(sd) & ((sd - d).abs() <= torch.clamp(2.0 * d / K[0, 0], min=0.02))
    if fg is not None and fg.shape == depth.shape:
        seen &= ~torch.tensor(fg, device=P.device)[yi, xi]
    ray = P - torch.tensor(c2w[:3, 3], dtype=P.dtype, device=P.device)
    r = torch.clamp(ray.norm(dim=1), min=1e-9)
    cos = (ray @ torch.tensor(normal, dtype=P.dtype, device=P.device)).abs() / r
    res = torch.clamp(K[0, 0] * cos / (r * ppm), max=1.0) * seen
    return seen.cpu().numpy(), x.cpu().numpy(), y.cpu().numpy(), res.cpu().numpy()


# ── the repeat ───────────────────────────────────────────────────────────────────────────────

def _detail(img, m, sigma):
    """Luminance minus its local mean over the seen texels (shading gone, the pattern kept)."""
    import cv2
    lum = (img.mean(-1) * m).astype(np.float32)
    wm = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)
    blur = cv2.GaussianBlur(lum, (0, 0), sigma) / np.maximum(wm, 1e-6)
    return np.where(m, lum - blur, 0.0).astype(np.float64)


def _autocorrelation(x, m):
    """Normalised autocorrelation of x over the mask m at every shift, zero shift at [h, w]; each
    shift divided by its overlap, NaN where the overlap is under a fifth of the mask."""
    h, w = x.shape
    s = (2 * h, 2 * w)
    import torch
    t = lambda a: torch.tensor(a, dtype=torch.float64, device="cuda")            # noqa: E731
    F, Fm = torch.fft.rfft2(t(x * m), s), torch.fft.rfft2(t(m.astype(np.float64)), s)
    num = torch.fft.fftshift(torch.fft.irfft2(F * F.conj(), s)).cpu().numpy()
    cnt = torch.fft.fftshift(torch.fft.irfft2(Fm * Fm.conj(), s)).cpu().numpy()
    ac = np.where(cnt > max(0.2 * m.sum(), 1.0), num / np.maximum(cnt, 1.0), np.nan)
    return ac / max(ac[h, w], 1e-12)


def _peaks(profile, lo, hi, k=3):
    """[(shift, prominence)] of the k most prominent autocorrelation peaks between lo and hi texels,
    the shift refined to sub-texel by a parabola; prominence = the peak over the deepest trough
    before it."""
    p = np.nan_to_num(np.asarray(profile, float), nan=-1.0)
    out = []
    for i in range(max(lo, 1), min(hi, len(p) - 2) + 1):
        if p[i] >= p[i - 1] and p[i] >= p[i + 1] and p[i] > 0.1:
            prom = float(p[i] - p[:i + 1].min())
            den = p[i - 1] - 2 * p[i] + p[i + 1]
            off = 0.5 * (p[i - 1] - p[i + 1]) / den if den < 0 else 0.0
            if prom >= 0.15:
                out.append((i + float(np.clip(off, -0.5, 0.5)), prom))
    return sorted(out, key=lambda t: -t[1])[:k]


def _lattice(ac, lo, hi):
    """The two shortest strong repeats in any direction, as (d_col, d_row) texel shifts refined to
    sub-texel by a parabola along each axis, or None."""
    from scipy.ndimage import maximum_filter
    h, w = ac.shape[0] // 2, ac.shape[1] // 2
    r0, c0 = max(h - hi - 3, 0), max(w - hi - 3, 0)
    a = np.nan_to_num(ac[r0:h + hi + 4, c0:w + hi + 4], nan=-1.0)          # the shifts up to hi
    rr, cc = np.nonzero((a == maximum_filter(a, size=5)) & (a > 0.2))
    dr, dc = rr + r0 - h, cc + c0 - w
    L = np.hypot(dr, dc)
    keep = (L >= lo) & (L <= hi) & ((dr < 0) | ((dr == 0) & (dc > 0)))     # one of each ± pair
    keep &= (rr > 0) & (cc > 0) & (rr < a.shape[0] - 1) & (cc < a.shape[1] - 1)
    if not keep.any():
        return None
    rr, cc, L = rr[keep], cc[keep], L[keep]
    val = a[rr, cc]
    strong = val >= 0.6 * val.max()
    rr, cc, L = rr[strong], cc[strong], L[strong]

    def sub(j):
        r, c = rr[j], cc[j]
        off = []
        for m1, mid, p1 in ((a[r, c - 1], a[r, c], a[r, c + 1]), (a[r - 1, c], a[r, c], a[r + 1, c])):
            den = m1 - 2 * mid + p1
            off.append(float(np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5)) if den < 0 else 0.0)
        return (float(c + c0 - w) + off[0], float(r + r0 - h) + off[1])

    order = np.argsort(L)
    v1 = sub(order[0])
    for j in order[1:]:
        v2 = sub(j)
        if abs(v1[0] * v2[1] - v1[1] * v2[0]) > 0.5 * np.hypot(*v1) * np.hypot(*v2):
            return [v1, v2]
    return [v1, None]


def _tilt(lattice_m):
    """Degrees the pattern's own axes are turned from u (counter-clockwise, toward v): of the lattice
    vectors, their sum and their difference (a diamond lattice's axes), the one closest to an axis."""
    if not lattice_m or lattice_m[0] is None:
        return 0.0
    vs = [np.asarray(t, float) for t in lattice_m if t is not None]
    if len(vs) == 2:
        vs += [vs[0] + vs[1], vs[0] - vs[1]]
    angs = [((np.degrees(np.arctan2(t[1], t[0])) + 45.0) % 90.0) - 45.0 for t in vs]
    return float(min(angs, key=abs))


def _cell_index(r, c, shape, w, h):
    """Per texel at rows r, columns c of a region of `shape`: its four cell bins and bilinear weights
    (cell row 0 = the top; a texel lands between bins, so a repeat that is not a whole number of
    texels is not blurred by rounding), which half of the repeats it is in (a checkerboard over
    whole repeats), and the cell's size in bins. The cell's lower-left is the region's lower-left;
    w or h None = no repeat that way (the cell spans the region)."""
    H, W = shape
    nw = max(1, int(round(w))) if w else W
    nh = max(1, int(round(h))) if h else H
    x, up = c + 0.5, (H - r) - 0.5                             # texels right and up from the corner

    def axis(t, rep, n):
        f = ((t % rep) / rep * n if rep else t) - 0.5          # in bins, bin centres at integers
        i0 = np.floor(f)
        a = f - i0
        i0 = i0.astype(np.int64)
        if rep:
            return i0 % n, (i0 + 1) % n, a                     # the cell repeats: wrap
        return np.clip(i0, 0, n - 1), np.clip(i0 + 1, 0, n - 1), a

    cx0, cx1, ax = axis(x, w, nw)
    cy0, cy1, ay = axis(up, h, nh)
    row = lambda cy: nh - 1 - cy                               # noqa: E731  (bins count up, rows down)
    idx = [row(cy0) * nw + cx0, row(cy0) * nw + cx1, row(cy1) * nw + cx0, row(cy1) * nw + cx1]
    wts = [(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay]
    half = (np.floor(x / w) if w else 0 * x) + (np.floor(up / h) if h else 0 * x)
    return (idx, wts), half.astype(np.int64) % 2, nw, nh


def _splat(vals, iw, sel, n):
    """(mean (n, 3), weight (n,)) of the selected texels' colours splatted into the n bins with
    their bilinear weights."""
    idx, wts = iw
    acc, wsum = np.zeros((n, 3)), np.zeros(n)
    v = vals[sel]
    for i, wt in zip(idx, wts):
        ii, ww = i[sel], wt[sel]
        wsum += np.bincount(ii, ww, n)
        for k in range(3):
            acc[:, k] += np.bincount(ii, ww * v[:, k], n)
    return acc / np.maximum(wsum, 1e-9)[:, None], wsum


def _predict(mean, iw, sel):
    idx, wts = iw
    return sum(mean[i[sel]] * wt[sel][:, None] for i, wt in zip(idx, wts))


def _mean_cell(t, w, h, cell=False):
    """(cell (nh, nw, 3) with NaN in empty bins, or None unless `cell`; explained) over texels
    t = (vals, rows, cols, shape): every repeat averaged. explained is measured on held-out repeats: the mean cell of one
    half of the repeats predicts the texels of the other half, both ways, as 1 - residual / total
    colour variance. A cell as large as the region has no other repeat to predict: NaN."""
    vals, r, c, shape = t
    iw, hh, nw, nh = _cell_index(r, c, shape, w, h)
    n = nw * nh
    tot = float(((vals - vals.mean(0)) ** 2).sum())
    res, tested = 0.0, 0
    for k in (0, 1):
        tr, te = hh == k, hh != k
        if not tr.any() or not te.any():
            continue
        mk, wk = _splat(vals, iw, tr, n)
        mk = np.where((wk > 1e-6)[:, None], mk, vals[tr].mean(0))
        res += float(((vals[te] - _predict(mk, iw, te)) ** 2).sum())
        tested += int(te.sum())
    explained = 1.0 - res / max(tot, 1e-12) if tested == len(vals) else float("nan")
    if not cell:
        return None, explained
    mean, wsum = _splat(vals, iw, np.ones(len(vals), bool), n)
    return np.where((wsum > 1e-6)[:, None], mean, np.nan).reshape(nh, nw, 3), explained


def _texels(img, m, n=None):
    """(vals, rows, cols, shape) of the seen texels, at most n of them (a fixed random sample)."""
    r, c = np.nonzero(m)
    if n is not None and len(r) > n:
        k = np.sort(np.random.default_rng(0).choice(len(r), n, replace=False))
        r, c = r[k], c[k]
    return img[r, c], r, c, m.shape


def _refine(t, w, h):
    """The repeat within a texel of (w, h) that the mean cell explains best: each axis searched in
    quarter-texel steps, then twentieths around the best."""
    best = _mean_cell(t, w, h)[1]
    if np.isnan(best):
        return w, h, best
    for axis in (0, 1):
        for span, step in ((1.0, 0.25), (0.2, 0.05)):
            cur = (w, h)[axis]
            if not cur:
                continue
            for x in np.arange(cur - span, cur + span + 1e-9, step):
                cand = (x, h) if axis == 0 else (w, x)
                e = _mean_cell(t, *cand)[1]
                if e > best + 1e-6:
                    best, (w, h) = e, cand
    return w, h, best


def _axis_candidates(profile, lo, hi):
    """Repeats to try along one axis: the strongest autocorrelation peaks and whole multiples of the
    shortest strong one (tiles whose colours repeat every few tiles), then None (no repeat)."""
    pk = _peaks(profile, lo, hi, k=6)
    vals = [p for p, _ in pk]
    if pk:
        base = min(p for p, s in pk if s >= 0.6 * pk[0][1])
        vals += [base * k for k in range(2, 5) if base * k <= hi]
    out = []
    for t in sorted(vals):
        if all(abs(t - o) > 0.02 * o for o in out):
            out.append(t)
    return out + [None]


def flatten(img, m, sigma):
    """The photo with its slow shading divided out: each texel over the local mean luminance."""
    import cv2
    lum = (img.mean(-1) * m).astype(np.float32)
    wm = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)
    loc = cv2.GaussianBlur(lum, (0, 0), sigma) / np.maximum(wm, 1e-6)
    g = float(img.mean(-1)[m].mean()) if m.any() else 0.5
    return np.where(m[..., None], img * (g / np.maximum(loc, 1e-3))[..., None], 0.0)


def choose_repeat(img, m, ac, lo, hi, given=None):
    """(w, h, explained, candidates) on a rectified photo img (H, W, 3) over its seen mask m, with
    ac the autocorrelation of its detail: the repeat in texels along the columns and up the rows
    (None: none that way)."""
    H, W = m.shape
    if given is not None:
        cands = [tuple(given)]
    else:
        us = _axis_candidates(ac[H, W:], lo, min(hi, W // 2))
        vs = _axis_candidates(ac[H:, W], lo, min(hi, H // 2))
        cands = [(u, v) for u in us for v in vs]
    t = _texels(img, m, SAMPLE)
    scored = [(u, v, _mean_cell(t, u, v)[1]) for u, v in cands]
    scored = [s for s in scored if not np.isnan(s[2])]
    if not scored:
        return None, None, float("nan"), []
    top = max(e for _, _, e in scored)
    area = lambda u, v: (u or W) * (v or H)                                       # noqa: E731
    u, v, _ = min((s for s in scored if s[2] >= top - 0.02), key=lambda s: area(s[0], s[1]))
    u, v, e = _refine(t, u, v)
    return u, v, e, sorted(scored, key=lambda s: -s[2])


# ── colours and bands ────────────────────────────────────────────────────────────────────────

def _hex(c):
    return "#" + "".join(f"{int(round(float(np.clip(x, 0, 1)) * 255)):02x}" for x in c)


def _palette(X, k):
    """[{srgb, share}] of the k main colours of the texels X (n, 3): k-means, largest share first."""
    rng = np.random.default_rng(0)
    X = X[rng.choice(len(X), min(len(X), 40000), replace=False)]
    wt = np.ones(len(X))
    k = max(1, min(k, len(X)))
    C = [X[int(np.argmax(wt))]]
    for _ in range(k - 1):                                       # k-means++ seeds
        d = np.min([((X - c) ** 2).sum(1) for c in C], 0) * wt
        C.append(X[rng.choice(len(X), p=d / d.sum())] if d.sum() > 0 else X[0])
    C = np.array(C)
    for _ in range(25):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        C = np.array([np.average(X[lab == j], 0, wt[lab == j]) if (lab == j).any() else C[j] for j in range(k)])
    share = np.array([wt[lab == j].sum() for j in range(k)]) / wt.sum()
    return [{"srgb": _hex(C[j]), "share": round(float(share[j]), 3)} for j in np.argsort(-share) if share[j] > 0]


def _bands(img, m, ppm, y_lo, win_m):
    """[{y_m, srgb}] from the bottom up: stretches of rows whose mean colour stays together."""
    H = m.shape[0]
    cnt = m.sum(1)
    rows = np.where(cnt[:, None] > 0, (img * m[..., None]).sum(1) / np.maximum(cnt, 1)[:, None], np.nan)[::-1]
    ok = cnt[::-1] >= 0.2 * m.shape[1]
    win = max(1, int(round(win_m * ppm)))
    filled = np.where(ok[:, None], rows, 0.0)
    ker = np.ones(win)
    sm = np.stack([np.convolve(filled[:, k], ker, "same") for k in range(3)], 1)
    n = np.convolve(ok.astype(float), ker, "same")
    sm = np.where((n > 0)[:, None], sm / np.maximum(n, 1)[:, None], np.nan)
    for tol in (0.06, 0.09, 0.12, 0.18):
        segs, start, acc = [], None, None
        for i in range(H):
            if not ok[i] or np.isnan(sm[i]).any():
                if start is not None:
                    segs.append((start, i, acc / (i - start)))
                start = None
                continue
            if start is None or np.abs(sm[i] - acc / (i - start)).max() > tol:
                if start is not None:
                    segs.append((start, i, acc / (i - start)))
                start, acc = i, np.zeros(3)
            acc = acc + sm[i]
        if start is not None:
            segs.append((start, H, acc / (H - start)))
        segs = [s for s in segs if s[1] - s[0] >= win] or segs
        if len(segs) <= 12:
            break
    return [{"y_m": [round(y_lo + a / ppm, 3), round(y_lo + b / ppm, 3)], "srgb": _hex(c)} for a, b, c in segs]


# ── pictures ─────────────────────────────────────────────────────────────────────────────────

def _png(arr, path):
    from PIL import Image
    Image.fromarray((np.clip(np.nan_to_num(arr, nan=0.5), 0, 1) * 255).round().astype(np.uint8)).save(path)
    return path


def _photo_png(img, m, ppm, x_lo, y_lo, path):
    from PIL import Image, ImageDraw
    H, W = m.shape
    a = np.where(m[..., None], img, 0.35 + 0.3 * img)
    im = Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for axis, n, lo in ((0, W, x_lo), (1, H, y_lo)):
        first, last = int(np.ceil(lo * 10 - 1e-9)), int(np.floor((lo + n / ppm) * 10 + 1e-9))
        for k in range(first, last + 1):            # 0.5 m lines, labelled; 0.1 m ticks at the edges
            p = (k / 10.0 - lo) * ppm
            major = k % 5 == 0
            col = (255, 255, 0)
            if axis == 0:
                dr.line([(p, 0), (p, H)] if major else [(p, 0), (p, 6)], fill=col, width=1)
                if not major:
                    dr.line([(p, H - 6), (p, H)], fill=col, width=1)
                else:
                    dr.text((p + 2, 2), f"x {k / 10:.1f}", fill=col)
            else:
                q = H - p
                dr.line([(0, q), (W, q)] if major else [(0, q), (6, q)], fill=col, width=1)
                if not major:
                    dr.line([(W - 6, q), (W, q)], fill=col, width=1)
                else:
                    dr.text((8, q - 12), f"y {k / 10:.1f}", fill=col)
    im.save(path)
    return path


def _world(pl, x, y):
    """The world point at plane metres (x, y)."""
    return (np.asarray(pl["origin"]) + (pl["a_min"] + x) * np.asarray(pl["u"])
            + (pl["b_min"] + y) * np.asarray(pl["v"]))


def _metres(lat, ppm):
    """Lattice texel shifts (d_col, d_row) as plane metres (du, dv), dv up."""
    if lat is None:
        return None
    return [None if t is None else [round(t[0] / ppm, 4), round(-t[1] / ppm, 4)] for t in lat]


def _rectify(pl, box, ppm, view=None):
    """{img (H, W, 3), m (H, W), box (cut to what the view saw), view, views} or {error, views}: the
    plane's box out of one view (`view`, or the one that resolves the most of it)."""
    import torch
    from PIL import Image

    from artisan3d.lib import run as runlib
    from artisan3d.lib import surface
    from artisan3d.verification.quality import geometry
    x_lo, y_lo, x_hi, y_hi = box
    W, H = max(8, int(round((x_hi - x_lo) * ppm))), max(8, int(round((y_hi - y_lo) * ppm)))
    X, Y = np.meshgrid(x_lo + (np.arange(W) + 0.5) / ppm, y_hi - (np.arange(H) + 0.5) / ppm)
    P = _world(pl, X.reshape(-1)[:, None], Y.reshape(-1)[:, None])
    Pt = torch.tensor(P, dtype=torch.float64, device="cuda")
    views = runlib.views()
    fg = surface.instance_masks()
    score, best = [], None
    for i, depth, _ in geometry.rasterize(None if view is None else [view]):
        lk = _look(Pt, pl["normal"], views[i], depth, fg.get(i), ppm)
        score.append({"view": i, "resolved": round(float(lk[3].sum()) / len(P), 3)})
        if best is None or lk[3].sum() > best[1][3].sum():
            best = (i, lk)
    vi, (seen, x, y, _) = best
    if seen.sum() < 1000:
        return {"error": f"view {vi} sees {int(seen.sum())} texels in box_m {[round(b, 3) for b in box]}",
                "views": score}
    photo = np.asarray(Image.open(views[vi]["rgb_path"]).convert("RGB"), np.float64) / 255.0
    img = np.zeros((len(P), 3))
    img[seen] = _bilinear(photo, x[seen], y[seen])
    img, m = img.reshape(H, W, 3), seen.reshape(H, W)
    rows, cols = np.nonzero(m)                         # the region is cut to what the view saw
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    return {"img": img[r0:r1, c0:c1], "m": m[r0:r1, c0:c1], "view": vi, "views": score,
            "box": [x_lo + c0 / ppm, y_hi - r1 / ppm, x_lo + c1 / ppm, y_hi - r0 / ppm]}


def _measure(rect, lo, hi):
    """(the photo with its shading divided out, the autocorrelation of its detail, the lattice)."""
    sigma = max(hi / 2.0, 4.0)
    flat = flatten(rect["img"], rect["m"], sigma)
    ac = _autocorrelation(_detail(flat, rect["m"], sigma), rect["m"])
    return flat, ac, _lattice(ac, lo, hi)


# ── the tool ─────────────────────────────────────────────────────────────────────────────────

def run(args: dict) -> dict:
    from artisan3d.lib import texture

    part = args["part"]
    try:
        if texture.kind(part) != "surface":
            return {"error": f"{part} is an object; this reads room parts (parts.json)"}
    except KeyError as e:
        return {"error": str(e)}
    turn = args.get("angle_deg")
    pl = _plane(part, float(turn or 0.0))
    full = [0.0, 0.0, pl["a_max"] - pl["a_min"], pl["b_max"] - pl["b_min"]]
    box = [full[i] if b is None else float(b) for i, b in enumerate((list(args.get("box_m") or full) + [None] * 4)[:4])]
    box = [max(box[0], 0.0), max(box[1], 0.0), min(box[2], full[2]), min(box[3], full[3])]
    if box[2] - box[0] < 0.05 or box[3] - box[1] < 0.05:
        return {"error": f"box_m {box} leaves no region on the plane (x 0..{full[2]:.2f}, y 0..{full[3]:.2f} m)"}
    ppm = min(float(args.get("px_per_m", 256)), MAX_SIDE / max(box[2] - box[0], box[3] - box[1]))
    lo = max(2, int(round(float(args.get("min_period_m", 0.03)) * ppm)))
    hi = max(lo + 2, int(round(float(args.get("max_period_m", 1.5)) * ppm)))
    view = None if args.get("view") is None else int(args["view"])
    rect = _rectify(pl, box, ppm, view)
    if "error" in rect:
        return {"error": f"{part}: {rect['error']}", "views": rect.get("views")}
    flat, ac, lat = _measure(rect, lo, hi)
    tilt = 0.0 if turn is not None else _tilt(_metres(lat, ppm))
    if 0.3 <= abs(tilt) <= 10.0:            # the pattern is laid a little off the mesh: follow it
        pl2 = _plane(part, tilt)
        b0 = rect["box"]
        P = [_world(pl, x, y) for x in (b0[0], b0[2]) for y in (b0[1], b0[3])]
        xs = [float((p - np.asarray(pl2["origin"])) @ np.asarray(pl2["u"])) - pl2["a_min"] for p in P]
        ys = [float((p - np.asarray(pl2["origin"])) @ np.asarray(pl2["v"])) - pl2["b_min"] for p in P]
        rect2 = _rectify(pl2, [min(xs), min(ys), max(xs), max(ys)], ppm, rect["view"])
        if "error" not in rect2:
            pl, rect, turn = pl2, rect2, tilt
            flat, ac, lat = _measure(rect, lo, hi)
    origin, u, v = (np.asarray(pl[k], float) for k in ("origin", "u", "v"))
    img, m, vi, score = rect["img"], rect["m"], rect["view"], rect["views"]
    x_lo, y_lo = rect["box"][0], rect["box"][1]
    H, W = m.shape

    given = None
    if args.get("repeat_m") is not None:
        given = [None if r is None else float(r) * ppm for r in args["repeat_m"]]
    w, h, explained, scored = choose_repeat(flat, m, ac, lo, hi, given)
    cell, _ = _mean_cell(_texels(flat, m), w, h, cell=True)
    rr, cc = np.mgrid[0:H, 0:W]
    iw = _cell_index(rr.reshape(-1), cc.reshape(-1), (H, W), w, h)[0]
    nh, nw = cell.shape[:2]
    cw_m, ch_m = (w or W) / ppm, (h or H) / ppm
    filled = np.where(np.isnan(cell), np.nanmean(cell.reshape(-1, 3), 0), cell)

    out_dir = args.get("out") or os.path.join(texture.unit_dir(part), "period")
    os.makedirs(out_dir, exist_ok=True)
    files = {"photo": _photo_png(img, m, ppm, x_lo, y_lo, os.path.join(out_dir, "photo.png"))}
    from PIL import Image as Im
    cell_img = Im.fromarray((np.clip(filled, 0, 1) * 255).round().astype(np.uint8))
    cell_img = cell_img.resize((max(1, int(round(cw_m * ppm))), max(1, int(round(ch_m * ppm)))), Im.LANCZOS)
    files["cell"] = os.path.join(out_dir, "cell.png")
    cell_img.save(files["cell"])
    tile2 = np.tile(np.asarray(cell_img), (2, 2, 1))
    f = max(1, int(np.ceil(512 / max(tile2.shape[:2]))))
    files["cell_2x2"] = os.path.join(out_dir, "cell_2x2.png")
    Im.fromarray(tile2).resize((tile2.shape[1] * f, tile2.shape[0] * f), Im.NEAREST).save(files["cell_2x2"])
    tiled = _predict(filled.reshape(-1, 3), iw, np.ones(H * W, bool)).reshape(H, W, 3)
    diff = np.where(m[..., None], np.clip(np.abs(flat - tiled) * 3, 0, 1), 0.5)
    shown = np.where(m[..., None], flat, 0.5)
    check = np.concatenate([shown, tiled, diff], 0 if W >= H else 1)
    s = MAX_SIDE / max(check.shape[:2])
    files["check"] = os.path.join(out_dir, "check.png")
    ci = Im.fromarray((np.clip(check, 0, 1) * 255).round().astype(np.uint8))
    if s < 1:
        ci = ci.resize((int(check.shape[1] * s), int(check.shape[0] * s)), Im.LANCZOS)
    ci.save(files["check"])

    lattice = _metres(lat, ppm)
    win = max([abs(t[1]) for t in (lattice or []) if t] + [0.1])
    notes = [f"view {vi}: {int(m.sum())} of {m.size} texels seen at {ppm:.0f} px/m"]
    if w is None or h is None:
        notes.append("no repeat along " + " and ".join(n for n, r in (("u", w), ("v", h)) if r is None)
                     + ": the cell spans the region that way")
    if not np.isnan(explained) and explained < 0.5:
        notes.append(f"the repeat explains {explained:.2f} of the colour variance: the region holds "
                     f"more than one pattern (see bands, check.png) or no clear repeat")
    return {
        "part": part, "view": vi, "views": score,
        "box_m": [round(x_lo, 3), round(y_lo, 3), round(x_lo + W / ppm, 3), round(y_lo + H / ppm, 3)],
        "angle_deg": round(float(turn or 0.0), 2),
        "px_per_m": round(ppm, 2), "seen_fraction": round(float(m.mean()), 3),
        "repeat_m": [None if w is None else round(w / ppm, 4), None if h is None else round(h / ppm, 4)],
        "explained": None if np.isnan(explained) else round(float(explained), 3),
        "candidates": [{"repeat_m": [None if a is None else round(a / ppm, 4), None if b is None else round(b / ppm, 4)],
                        "explained": round(float(e), 3)} for a, b, e in scored[:6]],
        "lattice_m": lattice, "cell_m": [round(cw_m, 4), round(ch_m, 4)], "cell_px": [nw, nh],
        "origin_m": [round(x_lo, 4), round(y_lo, 4)],
        "palette": _palette(flat[m], int(args.get("colors", 5))),
        "bands": _bands(img, m, ppm, y_lo, win),
        "mapping": {"u_axis": [round(float(t), 6) for t in u], "v_axis": [round(float(t), 6) for t in v],
                    "u_offset_m": round(float(origin @ u + pl["a_min"] + x_lo), 5),
                    "v_offset_m": round(float(origin @ v + pl["b_min"] + y_lo), 5),
                    "cell_m": [round(cw_m, 5), round(ch_m, 5)]},
        "files": files, "note": "; ".join(notes) + ".",
    }


if __name__ == "__main__":
    main(run)
