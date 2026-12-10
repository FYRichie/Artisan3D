"""Resolve overlaps and seat objects: Adam over the movable objects' translations (and a turn where
asked), descending penetration (into every other object and closed room part near it), contact
(touching what holds it) and, where weighted, alignment to the observed cloud (`fit.align_loss`)
as the term that says where a body belongs. An example — fork it to change the terms or weights.
Prints the new 4x4 of each movable object; nothing is written to the rows (`record_pose`).

args (--json): {ids: [instance_id] the movable objects,
                supports: {id: [target]} (optional; default what contacts measured in
                          scene_graph.json: its rests_on / hangs_from / against targets),
                weights: {align, penetration, contact} (optional, default 1, 10, 1),
                cloud: "mask" | "near" | "none" (optional, default "mask" where the row has masks,
                       else none),
                rotate: bool (optional, default false: a free Euler turn per movable object),
                iters: int (optional, default 200), lr: float (optional, default 0.005)}
returns:       {transforms: {id: 4x4}, before: {id: metrics}, after: {id: metrics}, iters_run,
                weights, static: [ids], skipped_open: [part ids]}
                metrics = {align_rms_m, max_penetration_m, penetrations: {other: depth_m},
                           contact_gap_m, contact_gaps_m: {support: gap_m}}

Every other posed object and every CLOSED room part within reach is a static collider; an open
part (a flat room) has no inside, so it is a contact target only (`skipped_open`).
Object<->object penetration is measured both ways (one side alone is blind to engulfment). Scale
is not a parameter. Penetration is pushed out by the SHORTEST way: a body sunk deeper than half a
thin support's thickness (a 1 cm table top) leaves through its far side — start such a body above
its support (contacts' nearest_below) or fork in a gravity term. A body centred exactly inside
another sits on a symmetry saddle (gradient ~0) and is not moved; it is still measured.
"""
import json
import os

import numpy as np
import torch

from artisan3d.forkable._io import main
from artisan3d.forkable.transformation import fit

DEFAULT_WEIGHTS = {"align": 1.0, "penetration": 10.0, "contact": 1.0}
#: Faces whose distance to the other body is evaluated when choosing where to sample: an
#: area-weighted subset, so a 741k-face mesh costs what a 20k one does.
SAMPLE_CANDIDATES = 20000


def _areas(V, F):
    return 0.5 * torch.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]], dim=1).norm(dim=1)


class Samples:
    """Fixed barycentric samples on one body, biased toward a reference mesh (weight area x
    exp(-distance / tau)), so they sit in the contact band. `points(verts)` follows the body."""

    def __init__(self, V, F, refV, refF, n: int = 1500, tau: float = 0.05):
        from artisan3d.lib import distance as D
        area = _areas(V, F).clamp_min(1e-12)
        if len(F) > SAMPLE_CANDIDATES:
            cand = torch.multinomial(area, SAMPLE_CANDIDATES, replacement=True)
            prior = torch.ones(len(cand), device=V.device)
        else:
            cand, prior = torch.arange(len(F), device=V.device), area
        with torch.no_grad():
            dist = D.unsigned_m(V[F[cand]].mean(1), refV, refF)
        idx = cand[torch.multinomial((prior * torch.exp(-dist / tau)).clamp_min(1e-12), n, replacement=True)]
        u, w = torch.rand(n, 1, device=V.device), torch.rand(n, 1, device=V.device)
        flip = (u + w) > 1
        u, w = torch.where(flip, 1 - u, u), torch.where(flip, 1 - w, w)
        self.tri, self.bary = F[idx], torch.cat([1 - u - w, u, w], 1)

    def points(self, V):
        return (self.bary.unsqueeze(-1) * V[self.tri]).sum(1)


def penetration_loss(points, V, F):
    """Hinge over the points of how far each dips INSIDE the solid: mean + max (metres)."""
    from artisan3d.lib import distance as D
    h = torch.clamp(-D.signed_m(points, V, F), min=0.0)
    return h.mean() + h.max()


def contact_loss(points, V, F):
    """Distance from the nearest sampled point to the support surface: 0 once touching."""
    from artisan3d.lib import distance as D
    return D.unsigned_m(points, V, F).min()


def _supports_from_graph(ids):
    p = os.path.join(os.environ["OUTPUT_DIR"], "transformation", "scene_graph.json")
    try:
        with open(p) as f:
            measured = json.load(f).get("measured") or {}
    except (OSError, ValueError):
        return {}
    out = {}
    for i in ids:
        m = measured.get(i) or {}
        t = [m[k]["target"] for k in ("rests_on", "hangs_from") if m.get(k)]
        t += [a["target"] for a in m.get("against") or []]
        out[i] = t
    return out


def _closed(F: np.ndarray) -> bool:
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return bool((c == 2).all())


def run(args: dict) -> dict:
    from artisan3d.lib import distance as D
    from artisan3d.lib import run as R
    from artisan3d.lib import scene

    ids = list(args["ids"])
    rows = {r["instance_id"]: r for r in R.instances()}
    missing = [i for i in ids if i not in rows or scene.pose(rows[i]) is None]
    if missing:
        return {"error": f"no posed row for {missing}"}
    w = {**DEFAULT_WEIGHTS, **(args.get("weights") or {})}
    supports = args.get("supports") or _supports_from_graph(ids)
    iters, lr = int(args.get("iters", 200)), float(args.get("lr", 0.005))
    reach = max(0.15, iters * lr)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    world = {i: scene.world(r) for i, r in rows.items() if scene.pose(r) is not None}
    parts = scene.room_parts()
    lo = np.min([world[i][0].min(0) for i in ids], 0) - reach
    hi = np.max([world[i][0].max(0) for i in ids], 0) + reach

    def near(V):
        return bool((V.max(0) >= lo).all() and (V.min(0) <= hi).all())

    V, F = {}, {}
    for k, (Vk, Fk) in world.items():
        if k in ids or near(Vk):
            V[k], F[k] = torch.tensor(Vk, dtype=torch.float32, device=dev), D.faces_tensor(Fk, dev)
    skipped_open, solid = [], set(V)
    for k, (Vk, Fk, _) in parts.items():
        if near(Vk):
            V[k], F[k] = torch.tensor(Vk, dtype=torch.float32, device=dev), D.faces_tensor(Fk, dev)
            if _closed(Fk):
                solid.add(k)
            else:
                skipped_open.append(k)
    static = sorted(k for k in V if k not in ids)

    clouds = {}
    if w["align"] > 0 and args.get("cloud", "mask") != "none":
        for i in ids:
            src = args.get("cloud") or ("mask" if rows[i].get("masks") else None)
            if src:
                c = fit.observed_cloud(rows[i], src, *world[i], 0.05)
                if len(c) >= 50:
                    clouds[i] = fit.align_cloud(torch.tensor(c, dtype=torch.float32, device=dev))

    rotate = bool(args.get("rotate", False))
    T = {i: torch.zeros(3, device=dev, requires_grad=True) for i in ids}
    E = {i: torch.zeros(3, device=dev, requires_grad=rotate) for i in ids}
    opt = torch.optim.Adam([*T.values(), *(E.values() if rotate else [])], lr=lr)

    def posed(k):
        return fit.posed_verts(V[k], T[k], E[k]) if k in T else V[k]

    def touch(a, b):
        return bool((V[a].max(0).values + reach >= V[b].min(0).values).all()
                    and (V[b].max(0).values + reach >= V[a].min(0).values).all())

    pen, con = [], []
    for a in ids:
        for b in solid:
            if b == a or (b in ids and b < a) or not touch(a, b):
                continue
            pen.append((a, b, Samples(V[a], F[a], V[b], F[b]), Samples(V[b], F[b], V[a], F[a])))
        for s in supports.get(a) or []:
            if s in V and s != a:
                con.append((a, s, Samples(V[a], F[a], V[s], F[s])))

    def objective():
        total = V[ids[0]].new_zeros(())
        for i, c in clouds.items():
            total = total + w["align"] * fit.align_loss(c, posed(i), F[i])
        for a, b, sa, sb in pen:
            va, vb = posed(a), posed(b)
            total = total + w["penetration"] * (penetration_loss(sa.points(va), vb, F[b])
                                                + penetration_loss(sb.points(vb), va, F[a]))
        for a, s, sa in con:
            total = total + w["contact"] * contact_loss(sa.points(posed(a)), posed(s), F[s])
        return total

    @torch.no_grad()
    def measure():
        out = {i: {"align_rms_m": None, "max_penetration_m": 0.0, "penetrations": {},
                   "contact_gap_m": None, "contact_gaps_m": {}} for i in ids}
        for i, c in clouds.items():
            out[i]["align_rms_m"] = round(float(fit.align_loss(c, posed(i), F[i])), 4)
        for a, b, sa, sb in pen:
            va, vb = posed(a), posed(b)
            d = max(0.0, -min(float(D.signed_m(sa.points(va), vb, F[b]).min()),
                              float(D.signed_m(sb.points(vb), va, F[a]).min())))
            for k, other in ((a, b), (b, a)):
                if k in out:
                    out[k]["max_penetration_m"] = round(max(out[k]["max_penetration_m"], d), 4)
                    if d > 0:
                        out[k]["penetrations"][other] = round(d, 4)
        for a, s, sa in con:
            g = round(float(contact_loss(sa.points(posed(a)), posed(s), F[s])), 4)
            out[a]["contact_gaps_m"][s] = g
            out[a]["contact_gap_m"] = g if out[a]["contact_gap_m"] is None else min(out[a]["contact_gap_m"], g)
        return out

    if not (clouds or pen or con):
        return {"error": "nothing to solve: no cloud, no closed neighbour within reach, no support"}
    before = measure()
    best, state, since, ran = float("inf"), None, 0, 0
    for step in range(iters):
        opt.zero_grad()
        loss = objective()
        if float(loss) < best - 1e-5:
            best, since = float(loss), 0
            state = {i: (T[i].detach().clone(), E[i].detach().clone()) for i in ids}
        else:
            since += 1
        loss.backward()
        opt.step()
        ran = step + 1
        if since >= 40:
            break
    with torch.no_grad():
        for i, (tv, ev) in (state or {}).items():
            T[i].copy_(tv)
            E[i].copy_(ev)
    transforms = {i: fit.to_transform(scene.pose(rows[i]), world[i][0],
                                      T[i].detach().cpu().numpy().astype(float),
                                      E[i].detach().cpu().numpy().astype(float)).tolist() for i in ids}
    return {"transforms": transforms, "before": before, "after": measure(), "iters_run": ran,
            "weights": w, "static": static, "skipped_open": sorted(skipped_open)}


if __name__ == "__main__":
    main(run)
