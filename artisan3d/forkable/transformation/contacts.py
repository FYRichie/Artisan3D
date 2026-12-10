"""What each object rests on, leans against, hangs from and cuts into, measured on the meshes where
they stand NOW (each row's mesh at its transform, each room part) — no view, no mask. Written as
the scene graph. Fork it when its rule misreads a case (a cushion that rests on a seat AND leans
on a back reads as resting on the seat only).

args (--json): {ids: [instance_id] (optional, default every posed object; every other object and
                      room part is still a target),
                gap_m: float (optional, default 0.02: a ray that meets a target within this
                       distance, or starts inside it, touches it),
                up: [x, y, z] (optional, default [0, 0, 1]),
                n_samples: int (optional, default 3000 surface points per object),
                out: str (optional, default $OUTPUT_DIR/transformation/scene_graph.json)}
returns:       {scene_graph_path, n_objects, edges: n, floating: [ids], penetrating: [[a, b, depth_m]]}
writes:        scene_graph.json = {
                 edges:           [{parent, child, reason}]       the support of each object
                 support_kinds:   {id: floor | wall | ceiling | reveal | other | object | none}
                 seats:           {id: part_id}                   when the support is a room part
                 placement_order: [ids, supporters first]         a suggestion, not a rule
                 measured: {id: {rests_on | hangs_from: {target, gap_m, coverage, normal},
                                 nearest_below: {target, gap_m, share}  under it, at any gap,
                                 against: [{target, gap_m, coverage, normal}],
                                 penetrates: [{target, depth_m}],
                                 frame: {axis, from}}}           the spin axis a placement keeps
                 floating:        [ids touching nothing]}

How. Area-weighted points on each object's surface, by their face's (outward) normal:
  bottom (normal . up < -0.5, in the lowest quarter of the height)
                               cast along -up    -> rests_on: the target the most rays touch
  top    (normal . up > +0.5)  cast along +up    -> hangs_from: a room part only (a ceiling lamp)
  side   (the rest)            cast along normal -> against: every target touched (a wall)
A ray starts 5 cm back inside the object; its gap to a target is its first hit there minus those
5 cm (negative = already through it), or the point's signed distance when it starts inside a
closed target. `coverage` = the share of that side's rays that touch it; `gap_m`
their median. Penetration = the deepest object point inside another closed mesh (ray parity, so
an open target is skipped and named in `notes`). The frame axis is the mean normal of the support
surface (up for a floor or a table, the wall's normal for a wall); no support -> no axis.
"""
import json
import os

import numpy as np

from artisan3d.forkable._io import main

REACH_M = 1.0          # rays farther than this from the object are not contact candidates
MIN_COVERAGE = 0.02    # a target fewer rays than this share touch is not a contact
START_BACK_M = 0.05    # rays start this far back inside the object, so a part that already went
                       # through an OPEN target (no inside to test) reads as a negative gap
LOW_BAND = 0.25        # rests_on reads only the bottom points in this lowest share of the height


def _closed(F: np.ndarray) -> bool:
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return bool((c == 2).all())


def _sample_normals(V, F, tri):
    """The outward unit normal of the face each sample lies on (an inward-wound mesh is flipped by
    the sign of its volume)."""
    import torch
    v0, v1, v2 = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
    n = torch.cross(v1 - v0, v2 - v0, dim=1)
    n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)
    vol = float((V[F[:, 0]] * torch.cross(V[F[:, 1]], V[F[:, 2]], dim=1)).sum())
    return -n if vol < 0 else n


def _order(ids, edges):
    parents = {e["child"]: e["parent"] for e in edges if e["parent"] in ids}
    order, placed = [], set()
    while len(order) < len(ids):
        ready = [i for i in ids if i not in placed and parents.get(i) in (None, *placed)]
        if not ready:                                           # a cycle: take the rest as listed
            ready = [i for i in ids if i not in placed][:1]
        for i in ready:
            order.append(i)
            placed.add(i)
    return order


def run(args: dict) -> dict:
    import torch

    from artisan3d.lib import distance as D
    from artisan3d.lib import scene

    gap_m = float(args.get("gap_m", 0.02))
    up = np.asarray(args.get("up", [0.0, 0.0, 1.0]), float)
    up /= np.linalg.norm(up)
    n_samples = int(args.get("n_samples", 3000))
    out_path = args.get("out") or os.path.join(os.environ["OUTPUT_DIR"], "transformation",
                                               "scene_graph.json")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    objs = scene.objects()
    parts = scene.room_parts()
    ids = [i for i in objs if not args.get("ids") or i in args["ids"]]
    targets = {i: (V, F, "object") for i, (V, F) in objs.items()}
    targets.update({p: (V, F, k) for p, (V, F, k) in parts.items()})
    T = {k: (torch.tensor(V, dtype=torch.float32, device=dev), D.faces_tensor(F, dev), kind,
             V.min(0), V.max(0), _closed(F)) for k, (V, F, kind) in targets.items()}
    notes = sorted(f"{k} is not closed: no penetration measured against it"
                   for k, t in T.items() if not t[5])
    upt = torch.tensor(up, dtype=torch.float32, device=dev)

    measured, edges, kinds, seats, floating, penetrating = {}, [], {}, {}, [], []
    for a in ids:
        Va, Fa = T[a][0], T[a][1]
        tri, bary = D.surface_samples(Va, Fa, n_samples)
        P = (bary.unsqueeze(-1) * Va[tri]).sum(1)
        N = _sample_normals(Va, Fa, tri)
        cos = N @ upt
        h = P @ upt
        low = h <= h.min() + LOW_BAND * (h.max() - h.min())
        sides = {"bottom": (cos < -0.5) & low, "top": cos > 0.5, "side": cos.abs() <= 0.5}
        dirs = {"bottom": -upt.expand_as(P), "top": upt.expand_as(P)}
        hz = N - (N @ upt)[:, None] * upt[None]
        dirs["side"] = hz / hz.norm(dim=1, keepdim=True).clamp_min(1e-9)

        lo, hi = T[a][3] - REACH_M, T[a][4] + REACH_M
        cands = [k for k, t in T.items() if k != a and (t[3] <= hi).all() and (t[4] >= lo).all()]
        rec = {"against": [], "penetrates": []}
        for side, sel in sides.items():
            if not bool(sel.any()):
                continue
            Ps, Ds = P[sel], dirs[side][sel]
            best_gap = torch.full((len(Ps),), float("inf"), device=dev)
            best_tgt = torch.full((len(Ps),), -1, dtype=torch.long, device=dev)
            best_n = torch.zeros_like(Ps)
            for ci, k in enumerate(cands):
                if side == "top" and T[k][2] == "object":
                    continue                                    # hangs only from the room
                Vb, Fb = T[k][0], T[k][1]
                t, nrm = D.ray_hits(Ps - Ds * START_BACK_M, Ds, Vb, Fb, REACH_M + START_BACK_M)
                gap = torch.where(t >= 0, t - START_BACK_M, torch.full_like(t, float("inf")))
                if T[k][5] and (T[k][3] <= T[a][4]).all() and (T[k][4] >= T[a][3]).all():
                    sd = D.signed_m(Ps, Vb, Fb)
                    gap = torch.where(sd < 0, sd, gap)
                take = gap < best_gap
                best_gap = torch.where(take, gap, best_gap)
                best_tgt = torch.where(take, torch.full_like(best_tgt, ci), best_tgt)
                best_n = torch.where(take[:, None], nrm, best_n)
            touching = best_gap <= gap_m
            found = []
            for ci in torch.unique(best_tgt[touching]).tolist():
                m = touching & (best_tgt == ci)
                nm = best_n[m].mean(0)
                nm = nm * (-1.0 if float((nm * Ds[m].mean(0)).sum()) > 0 else 1.0)  # toward the object
                nm = nm / nm.norm().clamp_min(1e-9)
                found.append({"target": cands[ci], "gap_m": round(float(best_gap[m].median()), 4),
                              "coverage": round(float(m.sum()) / len(Ps), 3),
                              "normal": [round(float(x), 3) for x in nm]})
            found = sorted([f for f in found if f["coverage"] >= MIN_COVERAGE], key=lambda f: -f["coverage"])
            if side == "bottom":                                # what is under it, at any gap
                hit = torch.isfinite(best_gap)
                if bool(hit.any()):
                    ci = int(torch.mode(best_tgt[hit]).values)
                    m = hit & (best_tgt == ci)
                    rec["nearest_below"] = {"target": cands[ci],
                                            "gap_m": round(float(best_gap[m].median()), 4),
                                            "share": round(float(m.sum()) / len(Ps), 3)}
            if side == "bottom" and found:
                rec["rests_on"] = found[0]
            elif side == "top" and found:
                rec["hangs_from"] = found[0]
            elif side == "side":
                rec["against"] = found
        for k in cands:
            if not T[k][5] or not ((T[k][3] <= T[a][4]).all() and (T[k][4] >= T[a][3]).all()):
                continue
            depth = max(0.0, -float(D.signed_m(P, T[k][0], T[k][1]).min()))
            if depth > 1e-3:
                rec["penetrates"].append({"target": k, "depth_m": round(depth, 4)})
                penetrating.append([a, k, round(depth, 4)])
        sup = rec.get("rests_on") or rec.get("hangs_from") or (rec["against"][0] if rec["against"] else None)
        how = "rests_on" if rec.get("rests_on") else "hangs_from" if rec.get("hangs_from") else "against"
        rec["frame"] = {"axis": sup["normal"], "from": f"{how} {sup['target']}"} if sup else \
            {"axis": None, "from": "no support: free rotation"}
        if sup:
            kind = T[sup["target"]][2]
            kinds[a] = kind
            if kind != "object":
                seats[a] = sup["target"]
            edges.append({"parent": sup["target"], "child": a,
                          "reason": f"{how.replace('_', ' ')}, gap {sup['gap_m']} m, "
                                    f"{round(100 * sup['coverage'])}% of rays"})
        else:
            kinds[a] = "none"
        if not sup and not rec["penetrates"]:
            floating.append(a)
        measured[a] = rec

    graph = {"edges": edges, "support_kinds": kinds, "seats": seats,
             "placement_order": _order(ids, edges), "measured": measured, "floating": floating,
             "notes": notes, "args": {"gap_m": gap_m, "up": up.tolist(), "n_samples": n_samples}}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(graph, f, indent=1)
    return {"scene_graph_path": out_path, "n_objects": len(ids), "edges": len(edges),
            "floating": floating, "penetrating": penetrating}


if __name__ == "__main__":
    main(run)
