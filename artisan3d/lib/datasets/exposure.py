"""One exposure for every view of a phone capture whose camera adapted its exposure, white balance
and tone curve frame by frame.  Run after the real-video prep's preliminary steps
(data/real_scene/preprocess/run_all.sh):

    python -m artisan3d.lib.datasets.exposure <work dir>

reads <work>/linear.npy (scene-linear BT.709 frames), prelim.npz (preliminary VGGT-Omega poses +
depth of the candidate frames), prelim.json and split.json (the selected views); writes
<work>/final_png/f<frame>.png (the corrected views), exposure.json and grids.pt.

The model is a per-view bilateral grid: a 3x4 affine colour transform per cell over (x, y, guide),
trilinear slicing, TV on the grid.  No radiance field is fitted, so:
  1. per-view per-channel gains (exposure + white balance), mean log gain zero, are fitted so that
     two views' corrected colours of the same surface point agree;
  2. each view's grid, started at its gain, maps its observed colour onto the OTHER views'
     gain-corrected colours at the same points - fixed targets (a correction fitted only to make
     the views agree with each other collapses contrast);
  3. above each view's top fitted guide value (99th percentile over its correspondences) the
     grid's own gain at that value continues as a pure exposure scale.
Correspondences come from the preliminary depth + poses (depth-consistency checked; near-clip,
dark and high-gradient samples dropped).  Colours are scene-linear BT.709 (from HLG); the guide is
the HLG-encoded luma; the loss is Charbonnier on sRGB-encoded colours (unclipped curve, at a fixed
viewing exposure).  Grid size and TV weight are chosen on a SPATIAL block hold-out (8x8
checkerboard of image blocks per view, phase shifted per view; fit on correspondences whose two
ends fall in fitting blocks, score on those whose two ends fall in held-out blocks): the simplest
model within 10% of the best held-out median.  It is refitted on every correspondence and applied
to the selected views; one global k encodes them to sRGB with the clip, as the pipeline encodes its
renders: the 90th percentile of luminance over the selected views maps to 0.8 sRGB (the HyperSim
tonemap rule, one k for the set), and a channel clipped in the source stays clipped.
kclip_*.png: the k that puts every view's source clip level at or above white, written for
comparison."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

W, H = 576, 1024                      # the prepared frames: width x height (portrait)


def load(path):
    with open(path) as f:
        return json.load(f)


def dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def to_u8(srgb):
    return np.rint(np.clip(srgb, 0, 1) * 255).astype(np.uint8)


dev = "cuda"
_A, _B, _C = 0.17883277, 0.28466892, 0.55991073
LUMA = torch.tensor([0.2126, 0.7152, 0.0722], device=dev)
STRIDE = 4
DEPTH_TOL = 0.02
MIN_OVERLAP = 0.30
MAX_PER_PAIR = 1500
NB = 8                # hold-out checkerboard: NB x NB image blocks per view
TOL = 0.10            # choose the simplest model within 10% of the best held-out median
CLIP_LIN = 0.97       # drop samples with any channel above this (HLG peak = 1.0; clipped = 0.98+)
DARK_LIN = 0.003      # drop samples darker than this luma
GRAD_PCT = 80         # drop samples above this percentile of guide gradient (misregistration)
DELTA = 0.01          # Charbonnier
SEED = 0


def hlg_t(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 1 / 12, torch.sqrt(3 * x), _A * torch.log((12 * x - _B).clamp_min(1e-12)) + _C)


def hlg_inv_t(e):
    e = e.clamp(0, 1)
    return torch.where(e <= 0.5, e * e / 3, (torch.exp((e - _C) / _A) + _B) / 12)


def srgb_t(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-12) ** (1 / 2.4) - 0.055)


def gauss_blur(img, sigma=1.0):
    r = 2
    k = torch.exp(-torch.arange(-r, r + 1, device=img.device, dtype=img.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    C = img.shape[1]
    img = F.conv2d(F.pad(img, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    return F.conv2d(F.pad(img, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)


def correspondences(z):
    """[(i, j, uv_i (n,2) normalised [-1,1], uv_j)] for candidate pairs i<j with overlap."""
    ext = torch.tensor(z["ext"], device=dev, dtype=torch.float32)
    depth = torch.tensor(z["depth"], device=dev)
    conf = torch.tensor(z["conf"], device=dev)
    S, h, w = depth.shape
    fx = (w / 2) / torch.tan(torch.tensor(z["fov_w"], device=dev) / 2)
    fy = (h / 2) / torch.tan(torch.tensor(z["fov_h"], device=dev) / 2)
    thr = torch.quantile(conf.flatten()[::97].float(), 0.30)
    R, t = ext[:, :, :3], ext[:, :, 3]
    vs, us = torch.meshgrid(torch.arange(2, h, STRIDE, device=dev), torch.arange(2, w, STRIDE, device=dev), indexing="ij")
    us, vs = us.flatten().float(), vs.flatten().float()
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    pairs, overlap = [], np.zeros((S, S), np.float32)
    for i in range(S):
        d = depth[i, vs.long(), us.long()]
        ok = (d > 0) & (conf[i, vs.long(), us.long()] >= thr)
        u, v, d = us[ok], vs[ok], d[ok]
        Xc = torch.stack([(u - w / 2) / fx[i] * d, (v - h / 2) / fy[i] * d, d], -1)
        Xw = (Xc - t[i]) @ R[i]                                   # R^T (Xc - t)
        Xj = torch.einsum("sab,nb->sna", R, Xw) + t[:, None]      # (S, n, 3)
        Z = Xj[..., 2]
        uj = fx[:, None] * Xj[..., 0] / Z.clamp_min(1e-6) + w / 2
        vj = fy[:, None] * Xj[..., 1] / Z.clamp_min(1e-6) + h / 2
        inb = (Z > 0) & (uj >= 1) & (uj <= w - 2) & (vj >= 1) & (vj <= h - 2)
        ui, vi = uj.round().long().clamp(0, w - 1), vj.round().long().clamp(0, h - 1)
        sidx = torch.arange(S, device=dev)[:, None].expand_as(ui)
        dj, cj = depth[sidx, vi, ui], conf[sidx, vi, ui]
        good = inb & ((Z - dj).abs() <= DEPTH_TOL * dj) & (cj >= thr)
        frac = good.float().mean(1)
        overlap[i] = frac.cpu().numpy()
        for j in range(i + 1, S):
            if frac[j] < MIN_OVERLAP:
                continue
            m = good[j].nonzero().flatten()
            if len(m) > MAX_PER_PAIR:
                m = m[torch.randperm(len(m), generator=gen)[:MAX_PER_PAIR].to(dev)]
            a = torch.stack([(u[m] + 0.5) / w * 2 - 1, (v[m] + 0.5) / h * 2 - 1], -1)
            b = torch.stack([(uj[j, m] + 0.5) / w * 2 - 1, (vj[j, m] + 0.5) / h * 2 - 1], -1)
            pairs.append((i, j, a, b))
    return pairs, overlap


def sample(img, uv):
    """img (1,C,H,W), uv (n,2) in [-1,1] -> (n,C)"""
    return F.grid_sample(img, uv.view(1, 1, -1, 2), mode="bilinear", align_corners=False)[0, :, 0].T


class Grids(torch.nn.Module):
    def __init__(self, V, gx, gy, gz):
        super().__init__()
        self.P = torch.nn.Parameter(torch.zeros(V, gz, gy, gx, 12, device=dev))
        self.g = (gx, gy, gz)
        self.register_buffer("I", torch.tensor([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.], device=dev))

    def offsets(self):
        return self.P

    def forward(self, v, u, w, g, c, D=None):
        D = self.offsets() if D is None else D
        gx, gy, gz = self.g
        A = (D + self.I).reshape(-1, 12)
        x, y, zz = u.clamp(0, 1) * (gx - 1), w.clamp(0, 1) * (gy - 1), g.clamp(0, 1) * (gz - 1)
        x0 = x.floor().clamp(0, max(gx - 2, 0))
        y0 = y.floor().clamp(0, max(gy - 2, 0))
        z0 = zz.floor().clamp(0, max(gz - 2, 0))
        fx_, fy_, fz_ = x - x0, y - y0, zz - z0
        x0, y0, z0 = x0.long(), y0.long(), z0.long()
        out = 0
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    wgt = ((fx_ if dx else 1 - fx_) * (fy_ if dy else 1 - fy_) * (fz_ if dz else 1 - fz_))
                    idx = (((v * gz + (z0 + dz).clamp(max=gz - 1)) * gy + (y0 + dy).clamp(max=gy - 1)) * gx
                           + (x0 + dx).clamp(max=gx - 1))
                    out = out + wgt[:, None] * A[idx]
        M = out[:, [0, 1, 2, 4, 5, 6, 8, 9, 10]].view(-1, 3, 3)
        return torch.einsum("nab,nb->na", M, c) + out[:, [3, 7, 11]]

    def tv(self):
        D = self.offsets()
        t = torch.zeros((), device=dev)
        for ax in (1, 2, 3):
            if D.shape[ax] > 1:
                t = t + (torch.diff(D, dim=ax) ** 2).mean()
        return t


class Affine(torch.nn.Module):
    # one 3x4 affine colour transform per view (the grid without its x, y, guide axes)

    def __init__(self, V):
        super().__init__()
        self.P = torch.nn.Parameter(torch.zeros(V, 12, device=dev))
        self.register_buffer("I", torch.tensor([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0.], device=dev))

    def offsets(self):
        return self.P

    def forward(self, v, u, w, g, c, D=None):
        A = (self.offsets() + self.I)[v]
        M = A[:, [0, 1, 2, 4, 5, 6, 8, 9, 10]].view(-1, 3, 3)
        return torch.einsum("nab,nb->na", M, c) + A[:, [3, 7, 11]]

    def tv(self):
        return torch.zeros((), device=dev)


class Gains(torch.nn.Module):
    def __init__(self, V):
        super().__init__()
        self.s = torch.nn.Parameter(torch.zeros(V, 3, device=dev))

    def forward(self, v, u, w, g, c, D=None):
        return torch.exp(self.s - self.s.mean(0, keepdim=True))[v] * c

    def tv(self):
        return torch.zeros((), device=dev)


ENC_K = 1.0   # viewing exposure of the loss encoding (set in main)


def enc(x):
    # sRGB curve without the clip at 1, at the viewing exposure
    x = (ENC_K * x).clamp_min(0)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-12) ** (1 / 2.4) - 0.055)


class Continued(torch.nn.Module):
    # the model up to each view's top guide value (99th percentile of the guide over that view's
    # correspondences); above it, the model's own gain at that guide value continues as a pure
    # exposure scale, so the brightest pixels never meet the grid's unconstrained corners

    def __init__(self, model, gtop):
        super().__init__()
        self.m, self.gtop = model, gtop

    def forward(self, v, u, w, g, c, D=None):
        top = self.gtop[v]
        over = g > top
        out = self.m(v, u, w, g, c, D)
        if bool(over.any()):
            s = (hlg_inv_t(top[over]) / (c[over] @ LUMA).clamp_min(1e-6))[:, None]
            out = out.clone()
            out[over] = self.m(v[over], u[over], w[over], top[over], c[over] * s, D) / s
        return out


def charb(a, b):
    r = enc(a) - enc(b)
    return (torch.sqrt(r * r + DELTA ** 2) - DELTA).mean()


def fit_to(model, gains, data, lam, iters=2000, lr=5e-3, batch=400_000):
    # each end of a correspondence is mapped onto the OTHER end's gain-corrected colour (fixed targets:
    # the gains cannot change contrast, so the targets cannot collapse)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.05 * lr)
    n = data["vi"].shape[0]
    gen = torch.Generator(device=dev).manual_seed(SEED)
    for it in range(iters):
        b = torch.randint(0, n, (min(batch, n),), device=dev, generator=gen)
        with torch.no_grad():
            ti = gains(data["vi"][b], *data["si"][b].T, data["ci"][b])
            tj = gains(data["vj"][b], *data["sj"][b].T, data["cj"][b])
        ci = model(data["vi"][b], *data["si"][b].T, data["ci"][b])
        cj = model(data["vj"][b], *data["sj"][b].T, data["cj"][b])
        loss = charb(ci, tj) + charb(cj, ti) + lam * model.tv()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return model


def fit(model, data, lam, iters=3000, lr=5e-3, batch=400_000):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=0.05 * lr)
    n = data["vi"].shape[0]
    gen = torch.Generator(device=dev).manual_seed(SEED)
    for it in range(iters):
        b = torch.randint(0, n, (min(batch, n),), device=dev, generator=gen)
        ci = model(data["vi"][b], *data["si"][b].T, data["ci"][b])
        cj = model(data["vj"][b], *data["sj"][b].T, data["cj"][b])
        loss = charb(ci, cj) + lam * model.tv()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return model


@torch.no_grad()
def err8(model, data, k0):
    """|enc(c_i') - enc(c_j')| in 8-bit levels (sRGB curve at the viewing exposure, NOT clipped, so
    bright samples count), mean over channels: (median, p90)."""
    out = []
    for s in range(0, data["vi"].shape[0], 500_000):
        sl = slice(s, s + 500_000)
        if model is None:
            ci, cj = data["ci"][sl], data["cj"][sl]
        else:
            ci = model(data["vi"][sl], *data["si"][sl].T, data["ci"][sl])
            cj = model(data["vj"][sl], *data["sj"][sl].T, data["cj"][sl])
        out.append(((enc(ci) - enc(cj)).abs().mean(1) * 255))
    e = torch.cat(out)
    return round(float(e.median()), 3), round(float(torch.quantile(e[::7], 0.9)), 3)


def main(work):
    t0 = time.time()
    torch.manual_seed(SEED)
    z = np.load(f"{work}/prelim.npz")
    cand = z["cand"]
    S = len(cand)
    L = np.load(f"{work}/linear.npy", mmap_mode="r")
    sp = load(f"{work}/split.json")
    k0 = load(f"{work}/prelim.json")["view_exposure"]
    global ENC_K
    ENC_K = k0

    pairs, overlap = correspondences(z)
    print(f"{len(pairs)} pairs with overlap >= {MIN_OVERLAP}  ({time.time() - t0:.0f}s)", flush=True)

    # colours, guide and gradient at every correspondence, view by view
    by_view = {}
    for p, (i, j, a, b) in enumerate(pairs):
        by_view.setdefault(i, []).append((p, "i", a))
        by_view.setdefault(j, []).append((p, "j", b))
    got = {}
    for v in range(S):
        if v not in by_view:
            continue
        img = torch.tensor(np.asarray(L[cand[v]], np.float32), device=dev).permute(2, 0, 1)[None]
        img = gauss_blur(img)
        guide = hlg_t((img * LUMA.view(1, 3, 1, 1)).sum(1, keepdim=True))
        gx = guide[..., :, 2:] - guide[..., :, :-2]
        gy = guide[..., 2:, :] - guide[..., :-2, :]
        grad = torch.sqrt(F.pad(gx, (1, 1, 0, 0)) ** 2 + F.pad(gy, (0, 0, 1, 1)) ** 2)
        for p, s, uv in by_view[v]:
            col = sample(img, uv)
            gd = sample(guide, uv)[:, 0]
            gr = sample(grad, uv)[:, 0]
            got[(p, s)] = (col, gd, gr, uv)
    vi, vj, si, sj, ci, cj, gri, grj, pid = [], [], [], [], [], [], [], [], []
    for p, (i, j, a, b) in enumerate(pairs):
        (c1, g1, r1, uv1), (c2, g2, r2, uv2) = got[(p, "i")], got[(p, "j")]
        n = len(c1)
        vi.append(torch.full((n,), i, device=dev)); vj.append(torch.full((n,), j, device=dev))
        si.append(torch.stack([(uv1[:, 0] + 1) / 2, (uv1[:, 1] + 1) / 2, g1], -1))
        sj.append(torch.stack([(uv2[:, 0] + 1) / 2, (uv2[:, 1] + 1) / 2, g2], -1))
        ci.append(c1); cj.append(c2); gri.append(r1); grj.append(r2)
        pid.append(torch.full((n,), p, device=dev))
    data = {k: torch.cat(x) for k, x in (("vi", vi), ("vj", vj), ("si", si), ("sj", sj), ("ci", ci), ("cj", cj),
                                          ("gri", gri), ("grj", grj), ("pid", pid))}
    lum_i, lum_j = data["ci"] @ LUMA, data["cj"] @ LUMA
    gthr = torch.quantile(torch.cat([data["gri"], data["grj"]])[::11], GRAD_PCT / 100)
    keep = ((data["ci"].max(1).values < CLIP_LIN) & (data["cj"].max(1).values < CLIP_LIN)
            & (lum_i > DARK_LIN) & (lum_j > DARK_LIN) & (data["gri"] < gthr) & (data["grj"] < gthr))
    data = {k: v[keep] for k, v in data.items()}
    n_raw = int(keep.numel())

    def parity(v, st):        # 8x8 checkerboard of image blocks, phase shifted by the view index
        bx = (st[:, 0] * NB).long().clamp(max=NB - 1)
        by = (st[:, 1] * NB).long().clamp(max=NB - 1)
        return (bx + by + v) % 2

    gall, vall = torch.cat([data["si"][:, 2], data["sj"][:, 2]]), torch.cat([data["vi"], data["vj"]])
    gtop = torch.stack([torch.quantile(gall[vall == vv][::3], 0.99) for vv in range(S)])
    pi, pj = parity(data["vi"], data["si"]), parity(data["vj"], data["sj"])
    tr = {k: v[(pi == 0) & (pj == 0)] for k, v in data.items()}
    va = {k: v[(pi == 1) & (pj == 1)] for k, v in data.items()}
    print(f"correspondences: {n_raw} sampled, {data['vi'].shape[0]} kept; block hold-out: fit {tr['vi'].shape[0]}, "
          f"held-out {va['vi'].shape[0]}  ({time.time() - t0:.0f}s)", flush=True)

    def from_gains(m, gains):
        with torch.no_grad():                    # start every model at the gain solution
            sc = torch.exp(gains.s - gains.s.mean(0, keepdim=True)) - 1
            P0 = torch.zeros_like(m.P)
            P0[..., 0], P0[..., 5], P0[..., 10] = (sc[:, k].view(-1, *([1] * (m.P.dim() - 2))) for k in range(3))
            m.P.copy_(P0)
        return m

    def build(spec, d, gains):
        if spec == "gain":
            return gains
        if spec == "affine":
            return fit_to(from_gains(Affine(S), gains), gains, d, 0.0, iters=2000, lr=1e-2)
        return fit_to(from_gains(Grids(S, *spec[:3]), gains), gains, d, spec[3])

    @torch.no_grad()
    def contrast(m, gains, d):
        # per view: std of the encoded corrected colour / std of the encoded gain-corrected colour
        r = []
        for vv in range(S):
            sel_ = d["vi"] == vv
            if int(sel_.sum()) < 200:
                continue
            a = enc(m(d["vi"][sel_], *d["si"][sel_].T, d["ci"][sel_])) @ LUMA
            b = enc(gains(d["vi"][sel_], *d["si"][sel_].T, d["ci"][sel_])) @ LUMA
            r.append(float(a.std() / b.std().clamp_min(1e-6)))
        return round(min(r), 3), round(float(np.median(r)), 3), round(max(r), 3)

    gy_, gx_ = torch.meshgrid(torch.linspace(0.01, 0.99, 56, device=dev), torch.linspace(0.01, 0.99, 32, device=dev),
                              indexing="ij")
    pu, pw = gx_.flatten(), gy_.flatten()

    @torch.no_grad()
    def white_range(m):
        # (min, max) over views of the 1st / 99th percentile over positions of the canonical value of a
        # clip-level white (min channel)
        lo, hi = [], []
        white = torch.full((pu.numel(), 3), 0.98, device=dev)
        gw = hlg_t(white @ LUMA)
        for vv in range(S):
            o = m(torch.full((pu.numel(),), vv, device=dev), pu, pw, gw, white).min(1).values
            lo.append(float(torch.quantile(o, 0.01)))
            hi.append(float(torch.quantile(o, 0.99)))
        return round(min(lo), 4), round(max(hi), 4)

    def label(spec):
        return spec if isinstance(spec, str) else f"grid{spec[0]}x{spec[1]}x{spec[2]}_tv{spec[3]:g}"

    specs = ["gain", "affine", (1, 1, 4, 1.0), (1, 1, 8, 10.0), (8, 8, 4, 10.0), (8, 8, 4, 1.0)]
    results = {"identity": {"heldout_err8": err8(None, va, k0), "fit_err8": err8(None, tr, k0)}}
    print("identity", results["identity"], flush=True)
    gains = fit(Gains(S), tr, 0.0, iters=1500, lr=1e-2)
    for spec in specs:
        m = Continued(build(spec, tr, gains), gtop)
        results[label(spec)] = {"heldout_err8": err8(m, va, k0), "fit_err8": err8(m, tr, k0),
                                "contrast_ratio_min_med_max": contrast(m, gains, tr),
                                "white_canonical_range": white_range(m)}
        print(label(spec), results[label(spec)], f"({time.time() - t0:.0f}s)", flush=True)
    top = min(results[label(sp_)]["heldout_err8"][0] for sp_ in specs)
    best = next(sp_ for sp_ in specs if results[label(sp_)]["heldout_err8"][0] <= top * (1 + TOL))
    print("best:", label(best), "- refitting on every correspondence", flush=True)
    gains = fit(Gains(S), data, 0.0, iters=1500, lr=1e-2)
    model = Continued(build(best, data, gains), gtop)
    best = label(best)
    results["chosen_refit_on_all"] = {"all_err8": err8(model, data, k0), "identity_all_err8": err8(None, data, k0),
                                      "contrast_ratio_min_med_max": contrast(model, gains, data)}
    print(results["chosen_refit_on_all"], flush=True)

    # apply to the 30 selected views
    sel = sp["train_frames"] + sp["test_frames"]
    pos = {int(f): k for k, f in enumerate(cand)}
    canon = {}
    with torch.no_grad():
        D = model.m.offsets() if isinstance(model.m, Grids) else None
        ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
        u, w = ((xs.flatten() + 0.5) / W), ((ys.flatten() + 0.5) / H)
        for f in sel:
            c = torch.tensor(np.asarray(L[f], np.float32), device=dev).reshape(-1, 3)
            g = hlg_t(c @ LUMA)
            v = torch.full((c.shape[0],), pos[f], device=dev)
            out = model(v, u, w, g, c, D)
            canon[f] = (out.clamp_min(0), c >= 0.98)     # per channel: clipped in the source
    lum = torch.cat([canon[f][0] @ LUMA for f in sel])
    p90 = float(torch.quantile(lum[::13], 0.90))
    k_p90 = float((0.8 + 0.055) / 1.055) ** 2.4 / p90
    with torch.no_grad():                       # canonical value of a source clip-level white, per view
        white = torch.full((H * W, 3), 0.98, device=dev)
        gw = hlg_t(white @ LUMA)
        clip_level = {}
        for f in sel:
            v = torch.full((H * W,), pos[f], device=dev)
            o = model(v, u, w, gw, white, D)
            clip_level[f] = float(torch.quantile(o.min(1).values[::7], 0.01))
    k_clip = 1.0 / min(clip_level.values())
    k = k_p90
    print(f"k: p90 rule {k_p90:.4f}, clip rule {k_clip:.4f}; clip levels of the 30 views "
          f"{sorted(round(c, 3) for c in clip_level.values())}", flush=True)
    odir = f"{work}/final_png"
    os.makedirs(odir, exist_ok=True)
    clip_lost = []
    for f in sel:
        out, src_clip = canon[f]
        x = k * out
        clip_lost.append(float(((x < 0.99) & src_clip).float().sum() / max(int(src_clip.sum()), 1)))
        x = torch.where(src_clip, x.clamp_min(1.0), x)       # a channel clipped in the source stays clipped
        img = srgb_t(x).reshape(H, W, 3).cpu().numpy()
        Image.fromarray(to_u8(img)).save(f"{odir}/f{f:04d}.png")
        xc = torch.where(src_clip, (k_clip * out).clamp_min(1.0), k_clip * out)        # the clip-rule alternative
        Image.fromarray(to_u8(srgb_t(xc).reshape(H, W, 3).cpu().numpy())).save(f"{odir}/kclip_f{f:04d}.png")
        raw = srgb_t(k0 * torch.tensor(np.asarray(L[f], np.float32), device=dev)).cpu().numpy()
        Image.fromarray(to_u8(raw)).save(f"{odir}/raw_f{f:04d}.png")
    gain_stops = (gains.s - gains.s.mean(0, keepdim=True)).detach().cpu().numpy() @ np.array([0.2126, 0.7152, 0.0722]) / np.log(2)
    rec = {"method": "per-view bilateral grid (3x4 affine colour transform per cell over x, y and HLG luma; TV on the grid), fitted so each view's corrected colours match the OTHER views' gain-corrected colours at the same surface points (correspondences from a preliminary VGGT-Omega pass); per-channel gains fitted first, mean log gain zero (canonical exposure = the views' average); above each view's top fitted luma the grid's own gain continues; grid size and TV chosen on a spatial block hold-out",
           "results": results, "chosen": best, "k_final": k, "k_p90_rule": k_p90, "k_clip_rule": k_clip,
           "p90_canonical_luma": p90, "canonical_clip_level": {int(f): round(c, 4) for f, c in clip_level.items()},
           "n_pairs": len(pairs), "n_correspondences": {"sampled": n_raw, "kept": int(data["vi"].shape[0]),
                                                        "fit_blocks": int(tr["vi"].shape[0]),
                                                        "heldout_blocks": int(va["vi"].shape[0])},
           "settings": {"stride": STRIDE, "depth_tol": DEPTH_TOL, "min_overlap": MIN_OVERLAP,
                        "max_per_pair": MAX_PER_PAIR, "holdout_blocks": NB, "clip_lin": CLIP_LIN,
                        "dark_lin": DARK_LIN, "grad_pct": GRAD_PCT, "charbonnier_delta": DELTA},
           "gain_model_stops_per_candidate": {int(cand[i]): round(float(gain_stops[i]), 4) for i in range(S)},
           "source_clipped_channels_below_white_before_reclip": {int(f): round(c, 5) for f, c in zip(sel, clip_lost)},
           "seconds": round(time.time() - t0, 1)}
    dump(f"{work}/exposure.json", rec)
    if isinstance(model.m, Grids):
        torch.save({"P": model.m.P.detach().cpu(), "grid": model.m.g, "gtop": gtop.cpu(), "cand": cand},
                   f"{work}/grids.pt")
    print(f"k_final {k:.4f}; done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1])
