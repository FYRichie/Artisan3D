"""Solve every light's intensity against the input frames: render one unit-strength linear image per
light column in Blender, fit the coefficients, write them to lighting.json, and return the
reconstruction and residual per view to look at.

args (--json): {views: [int] the input views to fit against, or int a count of views spread over
                       the room (default 3) — name views that show the surfaces the fit must get
                       right, shaded and lit,
                samples: int Cycles samples per basis render (default 128),
                scale: float render resolution as a factor of the input's (default 0.25),
                columns: [str] the columns in the fit (default every column); a column left out
                         is not modelled (its light is treated as absent) and its row is untouched,
                fix: [str] columns held at their current lighting.json value: rendered and added
                     as known light, not solved (e.g. ["env"]),
                denoise: bool OIDN on each basis render (default true; why, and when not: basis_render.py),
                write: bool write the solved values through lib/lighting (default true)}
returns:       {columns: {id: {coeff: [r, g, b], members: [unit], fixed, written}},
                residual_linear, residual_srgb, views: [{view, residual_linear, residual_srgb,
                frame, recon, residual, compare}], pixels: {fitted, clipped}, out_dir,
                render_seconds: {id: [s per view]}, notes: [str]}
residual_*: mean |render - frame| over the whole view, linear and sRGB, the render (sum of basis x
coefficient) clipped to 1 as the frame is. Images under lighting/solve/<n>/view_NNN/: frame.png and
recon.png at the render's size, residual.png (red where the render is brighter, blue where darker,
full colour at 0.25 sRGB), compare.png = [frame | recon | residual]; the basis EXRs under
lighting/solve/<n>/basis/, the result as lighting/solve/<n>/result.json.

A COLUMN is one light that gets one coefficient: a light source (rows of lighting.json sharing a
`group` share a column, named by the group; a row with no group is a column named by its unit),
`env` (the environment map at intensity_scale 1, when lighting.json has one on disk) and `sun`
(a sun of irradiance 1 along env.sun.direction, when a direction is recorded). The coefficient is
the value lighting.json stores (a column that lights nothing in the chosen views is left out and
named in `notes`): a source's emission_color x emission_scale (RGB), the env's
intensity_scale and the sun's irradiance (each one white strength: their colour is the map's and
the frames' clipped sunlit pixels say little about the sun's).

THIS SCRIPT IS THE POLICY — fork it and change it (which views, which columns, how the fit is
weighted, what is written). `basis_render.py` beside it is the Blender side and forks with it: the
program runs the copy next to itself when there is one. A fork runs as
`python artisan3d/tools/shared/sandbox.py -- python <fork> --json '<args>'`.

THE FIT. Light transport is linear in each source's radiance, so with geometry and materials fixed,
frame ~ sum_k c_k * T_k over every pixel and channel, T_k the column's unit render. The frames are
8-bit sRGB PNGs that clip at 1, so it is fitted in two steps:
  1. a linear start: non-negative least squares on the linearised frames over the pixels no
     channel of which is clipped (a clipped pixel only says "at least this bright");
  2. the frames' own space: from that start, every free coefficient refined jointly (L-BFGS-B,
     non-negative) on the mean squared sRGB error of the composite CLIPPED to 1 against the PNG,
     over every pixel some free column lights, clipped ones included (there the render only has
     to clip too). Before it, the sun's strength alone is found by a ladder over log s: the frames
     clip most of what the sun lights, so its linear start can be far off and the error need not
     be unimodal in s.
The residual images are for your eye: what is left where, and what it looks like. Bright left over
on a surface no column lights is a source the fit does not have; a column priced near zero lights
nothing the frames show.

THE ENVIRONMENT MAP is not estimated here (estimate_hdri is its own tool): a new map, then this
program again, is the alternation, run by whoever sequences the step.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

from artisan3d.forkable._io import main

BLENDER = os.environ.get("BLENDER_BIN") or os.path.expanduser("~/blender-5.1.0-linux-x64/blender")
ENV, SUN = "env", "sun"
#: A linear value at or above this is clipped in an 8-bit sRGB frame (250/255 is 0.955).
CLIP_LINEAR = 0.95
#: Fitted pixels across all views (a deterministic subsample beyond it).
MAX_PIXELS = 400_000
#: Full colour in the residual heatmap at this sRGB difference.
HEAT_RANGE = 0.25


def srgb_to_linear(u8: np.ndarray) -> np.ndarray:
    s = np.asarray(u8, np.float32) / 255.0
    return np.where(s > 0.04045, ((s + 0.055) / 1.055) ** 2.4, s / 12.92).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """Linear -> sRGB in [0, 1], clipped at 1 as an 8-bit frame is."""
    x = np.clip(np.asarray(x, np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def srgb_slope(x: np.ndarray) -> np.ndarray:
    """d sRGB / d linear of the CLIPPED encode: zero outside [0, 1], so a clipped pixel cannot move."""
    x = np.asarray(x, np.float32)
    xp = np.clip(x, 1e-4, 1.0)
    s = np.where(xp <= 0.0031308, 12.92, (1.055 / 2.4) * np.power(xp, 1.0 / 2.4 - 1.0))
    return np.where((x >= 0.0) & (x <= 1.0), s, 0.0).astype(np.float32)


def read_exr(path: str) -> np.ndarray:
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    import cv2
    bgr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise RuntimeError(f"cannot read {path}")
    bgr = np.stack([bgr] * 3, -1) if bgr.ndim == 2 else bgr
    return np.ascontiguousarray(bgr[..., :3][..., ::-1].astype(np.float32))


def read_frame(path: str, hw: tuple) -> np.ndarray:
    """The frame as linear RGB at the render's size (linearised first, then area-averaged)."""
    import cv2
    from PIL import Image
    lin = srgb_to_linear(np.asarray(Image.open(path).convert("RGB")))
    if lin.shape[:2] != tuple(hw):
        lin = cv2.resize(lin, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    return lin


# ── the columns ──────────────────────────────────────────────────────────────────────────────

def light_columns(rec: dict) -> dict:
    """{column id: {kind, members, current [r, g, b], render spec}} from lighting.json."""
    from artisan3d.lib import lighting
    cols: dict = {}
    for r in rec["light_sources"]:
        uid = r["object_id"]
        cid = str(r.get("group") or "") or uid
        col = cols.setdefault(cid, {"kind": "emit", "members": [], "units": {},
                                    "current": [float(x) * float(r.get("emission_scale") or 0.0)
                                                for x in (r.get("emission_color") or [1, 1, 1])[:3]]})
        col["members"].append(uid)
        col["units"][uid] = str(r.get("emission_map") or "") or lighting.emission_path(uid)
    if {ENV, SUN} & set(cols):
        raise ValueError(f"a light source or group is named {sorted({ENV, SUN} & set(cols))}: "
                         "those names are the environment's and the sun's columns")
    hdri = rec.get("hdri_path") or ""
    if hdri and os.path.exists(hdri):
        cols[ENV] = {"kind": "env", "members": [], "current": [float(rec["env"].get("intensity_scale", 1.0))] * 3}
    sun = rec["env"].get("sun")
    if isinstance(sun, dict) and sun.get("direction") is not None:
        irr = [float(v) for v in (sun.get("irradiance") or [0, 0, 0])][:3]
        cols[SUN] = {"kind": "sun", "members": [], "current": irr, "direction": sun["direction"],
                     "angular_diameter_deg": sun.get("angular_diameter_deg")}
    return cols


def pick_views(arg) -> list:
    from artisan3d.lib import run
    n = len(run.views())
    if isinstance(arg, list):
        bad = [v for v in arg if not 0 <= int(v) < n]
        if bad:
            raise ValueError(f"views {bad} are outside this scene (views 0..{n - 1})")
        return list(dict.fromkeys(int(v) for v in arg))
    from artisan3d.tools.shared import select_views
    return [int(v) for v in select_views.spread_views(int(arg or 3))]


def render_basis(cols: dict, views: list, out_dir: str, samples: int, scale: float, denoise: bool) -> dict:
    """Run basis_render.py (the copy beside this file when there is one) in a Blender of its own."""
    from artisan3d.lib import run
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "basis_render.py")
    if not os.path.exists(script):
        import artisan3d
        script = os.path.join(os.path.dirname(artisan3d.__file__), "forkable", "lighting", "basis_render.py")
    spec = {"run_dir": run.run_dir(), "out_dir": os.path.join(out_dir, "basis"), "views": views,
            "scale": scale, "samples": samples, "denoise": denoise, "columns": []}
    for i, (cid, c) in enumerate(cols.items()):
        col = {"id": cid, "dir": f"{i:02d}_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in cid),
               "kind": c["kind"]}
        if c["kind"] == "emit":
            col["units"] = c["units"]
        elif c["kind"] == "sun":
            col.update(direction=c["direction"], angular_diameter_deg=c["angular_diameter_deg"])
        spec["columns"].append(col)
    spec_path = os.path.join(out_dir, "basis_spec.json")
    json.dump(spec, open(spec_path, "w"), indent=1)
    import artisan3d
    root = os.path.dirname(os.path.dirname(os.path.abspath(artisan3d.__file__)))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([root] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])}
    p = subprocess.run([BLENDER, "-b", "--factory-startup", "--python", script, "--", spec_path],
                       capture_output=True, text=True, env=env, timeout=6000)
    line = next((l for l in p.stdout.splitlines() if l.startswith("RENDERED ")), "")
    if not line:
        raise RuntimeError(f"the basis render did not finish (exit {p.returncode}): {(p.stderr or p.stdout)[-1500:]}")
    return json.loads(line[len("RENDERED "):])


# ── the fit ──────────────────────────────────────────────────────────────────────────────────

def param_index(cols: dict, free: list) -> tuple:
    """idx[c][k]: the parameter of free column k in channel c (one shared by all channels for env
    and sun, three otherwise), and the parameter count."""
    idx, n = np.zeros((3, len(free)), int), 0
    for k, cid in enumerate(free):
        if cols[cid]["kind"] in ("env", "sun"):
            idx[:, k] = n
            n += 1
        else:
            idx[:, k] = np.arange(n, n + 3)
            n += 3
    return idx, n


def fit(M: list, off: list, P_lin: list, idx: np.ndarray, n: int, sun_k) -> np.ndarray:
    """The two-step fit. M[c]: (rows, K) free basis values of channel c; off[c]: (rows,) the fixed
    columns' light; P_lin[c]: (rows,) the frame, linear. Returns the parameter vector."""
    from scipy.optimize import minimize, minimize_scalar, nnls

    def design(c):           # (rows, n): channel c's render = design(c) @ x + off[c]
        D = np.zeros((len(off[c]), n), np.float32)
        for k in range(idx.shape[1]):
            D[:, idx[c, k]] += M[c][:, k]
        return D

    D = [design(c) for c in range(3)]
    # 1. the linear start, over pixels no channel of which is clipped
    keep = (P_lin[0] < CLIP_LINEAR) & (P_lin[1] < CLIP_LINEAR) & (P_lin[2] < CLIP_LINEAR)
    A = np.concatenate([D[c][keep] for c in range(3)]).astype(np.float64)
    b = np.concatenate([(P_lin[c] - off[c])[keep] for c in range(3)]).astype(np.float64)
    x = np.zeros(n)
    if len(b) >= n:
        Q, R = np.linalg.qr(A)                       # same minimiser, an (n, n) problem
        x, _ = nnls(R, Q.T @ b)
    # 2. the frames' own space
    # (in 8-bit levels, so the optimiser's tolerances mean something: an sRGB error is ~1e-3)
    P = [255.0 * linear_to_srgb(P_lin[c]) for c in range(3)]
    rows = sum(len(p) for p in P)

    def err(xv):
        val, g = 0.0, np.zeros(n)
        for c in range(3):
            F = D[c] @ xv.astype(np.float32) + off[c]
            d = 255.0 * linear_to_srgb(F) - P[c]
            val += float(d @ d)
            g += (D[c].T @ (2.0 * 255.0 * d * srgb_slope(F))).astype(np.float64)
        return val / rows, g / rows

    if sun_k is not None:
        j = int(idx[0, sun_k])

        def sun_err(log_s):
            xv = x.copy()
            xv[j] = np.exp(log_s)
            return err(xv)[0]
        grid = np.linspace(np.log(1e-3), np.log(1e5), 60)
        i = int(np.argmin([sun_err(g) for g in grid]))
        r = minimize_scalar(sun_err, bounds=(float(grid[max(0, i - 1)]), float(grid[min(59, i + 1)])),
                            method="bounded", options={"xatol": 1e-3})
        x[j] = float(np.exp(r.x))
    # each parameter in units of its start, so one step size suits a lamp at 20 and an env at 0.8
    u0 = np.maximum(x, 1e-3 * max(float(x.max()), 1e-3))

    def err_u(u):
        val, g = err(u * u0)
        return val, g * u0
    r = minimize(err_u, np.where(x > 0, 1.0, 0.0), jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * n,
                 options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-9})
    return r.x * u0


def heat(d: np.ndarray) -> np.ndarray:
    """Signed sRGB difference (render - frame, mean over channels) -> uint8 RGB: red where the
    render is brighter, blue where darker, black where they agree; full colour at HEAT_RANGE."""
    t = np.clip(d.mean(-1) / HEAT_RANGE, -1.0, 1.0)
    out = np.zeros(d.shape[:2] + (3,), np.float32)
    out[..., 0], out[..., 2] = np.maximum(t, 0), np.maximum(-t, 0)
    out[..., 1] = 0.25 * np.abs(t)
    return (out * 255 + 0.5).astype(np.uint8)


def run(args: dict) -> dict:
    from PIL import Image

    from artisan3d.lib import lighting, run as runlib

    rec = lighting.read()
    cols = light_columns(rec)
    if not cols:
        return {"error": "no light column: lighting.json has no light source, no environment map on disk "
                         "and no sun direction"}
    want = [str(c) for c in (args.get("columns") or list(cols))]
    fixed = [str(c) for c in (args.get("fix") or [])]
    unknown = sorted(set(want + fixed) - set(cols))
    if unknown:
        return {"error": f"unknown columns {unknown}; the columns are {sorted(cols)}"}
    cols = {cid: c for cid, c in cols.items() if cid in want or cid in fixed}
    views = pick_views(args.get("views", 3))
    if not views:
        return {"error": "no views to fit against"}
    samples, scale = int(args.get("samples", 128)), float(args.get("scale", 0.25))
    write = bool(args.get("write", True))

    root = os.path.join(os.path.dirname(lighting.path()), "solve")
    os.makedirs(root, exist_ok=True)
    n_dir = 1 + max([int(d) for d in os.listdir(root) if d.isdigit()] or [0])
    out_dir = os.path.join(root, str(n_dir))
    os.makedirs(out_dir)

    t0 = time.time()
    rendered = render_basis(cols, views, out_dir, samples, scale, bool(args.get("denoise", True)))
    notes = list(rendered["notes"])
    cols = {cid: c for cid, c in cols.items() if cid in rendered["columns"]}

    frames = runlib.views()
    T, F_lin, used = {}, {}, []
    for v in views:
        key = f"view_{v:03d}"
        if not all(key in rendered["columns"][cid] for cid in cols):
            continue
        fp = frames[v].get("rgb_path") or ""
        if not os.path.exists(fp):
            notes.append(f"view {v}: no frame at {fp!r}")
            continue
        T[v] = {cid: read_exr(rendered["columns"][cid][key]) for cid in cols}
        F_lin[v] = read_frame(fp, next(iter(T[v].values())).shape[:2])
        used.append(v)
    if not used:
        return {"error": "no view with both a frame and every basis render", "notes": notes}
    # a column that lights nothing in these views has no coefficient to measure: out, not written
    for cid in list(cols):
        if max(float(T[v][cid].max()) for v in used) <= 1e-6:
            notes.append(f"column {cid} lights nothing in views {used}: left out, not written")
            del cols[cid]
    free = [cid for cid in cols if cid not in fixed]
    if not free:
        return {"error": "no free column lights these views", "notes": notes}

    # rows: every pixel some free column lights, a deterministic subsample past MAX_PIXELS
    M, off, P = [[], [], []], [[], [], []], [[], [], []]
    for v in used:
        lit = sum(T[v][cid].sum(-1) for cid in free) > 1e-6
        ix = np.flatnonzero(lit.ravel())
        cap = MAX_PIXELS // len(used)
        if ix.size > cap:
            ix = np.sort(np.random.default_rng(v).choice(ix, cap, replace=False))
        for c in range(3):
            M[c].append(np.stack([T[v][cid][..., c].ravel()[ix] for cid in free], 1))
            fx = np.zeros(ix.size, np.float32)
            for cid in cols:
                if cid in fixed:
                    fx += T[v][cid][..., c].ravel()[ix] * cols[cid]["current"][c]
            off[c].append(fx)
            P[c].append(F_lin[v][..., c].ravel()[ix])
    M, off, P = ([np.concatenate(a[c]) for c in range(3)] for a in (M, off, P))
    idx, n = param_index(cols, free)
    clipped = int(((P[0] >= CLIP_LINEAR) | (P[1] >= CLIP_LINEAR) | (P[2] >= CLIP_LINEAR)).sum())
    x = fit(M, off, P, idx, n, free.index(SUN) if SUN in free else None)

    coeff = {cid: list(cols[cid]["current"]) for cid in cols}
    for k, cid in enumerate(free):
        coeff[cid] = [float(x[idx[c, k]]) for c in range(3)]

    # the reconstruction and residual per view, over the whole frame
    per_view = []
    for v in used:
        recon = sum(T[v][cid] * np.asarray(coeff[cid], np.float32) for cid in cols)
        rs, fs = linear_to_srgb(recon), linear_to_srgb(F_lin[v])
        d = os.path.join(out_dir, f"view_{v:03d}")
        os.makedirs(d, exist_ok=True)
        ims = {"frame": (fs * 255 + 0.5).astype(np.uint8), "recon": (rs * 255 + 0.5).astype(np.uint8),
               "residual": heat(rs - fs)}
        row = {"view": v,
               "residual_linear": round(float(np.abs(np.clip(recon, 0, 1) - F_lin[v]).mean()), 5),
               "residual_srgb": round(float(np.abs(rs - fs).mean()), 5)}
        for name, im in ims.items():
            row[name] = os.path.join(d, f"{name}.png")
            Image.fromarray(im).save(row[name])
        row["compare"] = os.path.join(d, "compare.png")
        Image.fromarray(np.concatenate([ims["frame"], ims["recon"], ims["residual"]], 1)).save(row["compare"])
        per_view.append(row)

    written = set()
    if write:
        if ENV in free:
            lighting.set_env(intensity_scale=coeff[ENV][0])
            written.add(ENV)
        if SUN in free:
            sun = lighting.read()["env"].get("sun") or {}
            lighting.set_sun({**sun, "irradiance": coeff[SUN]})
            written.add(SUN)
        scales = {u: coeff[cid] for cid in free if cols[cid]["kind"] == "emit" for u in cols[cid]["members"]}
        if scales:
            lighting.set_scales(scales)                  # last: a sun write must not re-open these
            written |= {cid for cid in free if cols[cid]["kind"] == "emit"}

    out = {"columns": {cid: {"coeff": [round(v, 5) for v in coeff[cid]], "members": cols[cid]["members"],
                             "fixed": cid in fixed, "written": cid in written} for cid in cols},
           "residual_linear": round(float(np.mean([r["residual_linear"] for r in per_view])), 5),
           "residual_srgb": round(float(np.mean([r["residual_srgb"] for r in per_view])), 5),
           "views": per_view, "pixels": {"fitted": int(len(P[0])), "clipped": clipped},
           "out_dir": out_dir, "render_seconds": rendered["seconds"], "seconds": round(time.time() - t0, 1),
           "notes": notes}
    json.dump(out, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    main(run)
