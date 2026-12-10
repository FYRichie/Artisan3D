"""Project one object onto a room surface and give its outline there: the contour you cut, inset
or extrude a surface by (a window's opening in its wall, a mirror's recess, a radiator's niche).
An EXAMPLE: fork it when your surface needs another rule. Runs INSIDE Blender, through
`execute_blender_code`:

    from artisan3d.forkable.background import outline_region
    print(outline_region.project("large_barred_window", "wall_03"))

A fork (a copy in the run, edited) runs the same way with `exec(open("<fork>.py").read())`
and then `print(project(...))`.

project(obj, surface, direction=None, cell=0.005, make_outline=True) -> dict
  obj, surface   object names in the scene (an object, a room part)
  direction      the projection direction, world xyz; default: the surface's normal at the point
                 nearest the object's centre (a window projects straight onto its wall)
  cell           the grid the silhouette is drawn on, metres; the outline is good to about one cell
  make_outline   add the outline as a mesh object `outline_<obj>` (one n-gon face, in the
                 collection `outlines`), to look at and to build from
returns {object, surface, direction, contour (world points on the surface, metres), n_points,
         hit_fraction (share of contour points whose ray met the surface), size_m [along e1, e2],
         holes (closed gaps inside the silhouette, e.g. between a window's bars — not traced),
         outline_object}

How: every triangle of the object (modifiers applied, at its world pose) is projected along the
direction onto a plane across it, and the union of the projected triangles is drawn on a grid
(the SILHOUETTE). Its outer boundary is traced (Moore neighbour) and simplified (Douglas-Peucker,
tolerance one cell), and each corner is carried along the direction onto the surface by a ray.
Only the OUTER boundary is traced: an opening is cut by the object's outline, not by the gaps
between its parts.

Using the outline, e.g. an opening: give `outline_<obj>` thickness along the direction past
both sides of the wall (Solidify), and subtract it from the wall part (Boolean, Difference,
Exact). The part stays a closed mesh.
"""
import numpy as np

import bpy
from mathutils import Vector


def _world_triangles(obj):
    """(V (n, 3) world, T (m, 3)) of the evaluated object (modifiers applied)."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        V = np.empty(len(me.vertices) * 3, np.float64)
        me.vertices.foreach_get("co", V)
        T = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", T)
    finally:
        ev.to_mesh_clear()
    V = V.reshape(-1, 3)
    M = np.asarray(obj.matrix_world, np.float64)
    return V @ M[:3, :3].T + M[:3, 3], T.reshape(-1, 3)


def _world_bvh(obj):
    """A BVH of the object's evaluated triangles in WORLD space (distances along a scaled object's
    local axes are not world distances)."""
    from mathutils.bvhtree import BVHTree
    V, T = _world_triangles(obj)
    return BVHTree.FromPolygons([tuple(v) for v in V], [tuple(t) for t in T.tolist()])


def _surface_normal(bvh, point) -> np.ndarray:
    """The surface's world normal at its point nearest `point`."""
    loc, n, _, _ = bvh.find_nearest(Vector(point))
    if loc is None:
        raise ValueError("the surface has no faces")
    return np.array(n.normalized(), np.float64)


def _basis(d):
    up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(up, d)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def _silhouette(P2, T, cell):
    """Union of the projected triangles on a grid: (mask (H, W) bool, lo (2,))."""
    lo = P2.min(0) - 2 * cell
    hi = P2.max(0) + 2 * cell
    W, H = (np.ceil((hi - lo) / cell).astype(int) + 1)
    mask = np.zeros((H, W), bool)
    tri = P2[T]                                                  # (m, 3, 2)
    edge = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(1)
    k_all = np.ceil(edge / (0.5 * cell)).astype(int) + 1         # lattice spacing <= half a cell
    for k in np.unique(k_all):
        sel = tri[k_all == k]
        i, j = np.mgrid[0:k + 1, 0:k + 1]
        keep = (i + j) <= k
        a, b = i[keep] / k, j[keep] / k                          # barycentric lattice
        pts = (sel[:, None, 0] * (1 - a - b)[None, :, None] + sel[:, None, 1] * a[None, :, None]
               + sel[:, None, 2] * b[None, :, None]).reshape(-1, 2)
        ij = np.floor((pts - lo) / cell).astype(int)
        mask[ij[:, 1], ij[:, 0]] = True
    return mask, lo


def _outer_boundary(mask):
    """The outer boundary of the component holding the first filled cell (row-major), as
    (row, col) cells in order: Moore-neighbour tracing with Jacob's stopping rule."""
    rs, cs = np.nonzero(mask)
    start = (int(rs[0]), int(cs[0]))
    nb = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]   # clockwise
    H, W = mask.shape

    def filled(r, c):
        return 0 <= r < H and 0 <= c < W and mask[r, c]

    path, cur, back = [start], start, 6              # entered from the west
    first_move = None
    for _ in range(4 * mask.size):
        for s in range(8):
            k = (back + 1 + s) % 8
            r, c = cur[0] + nb[k][0], cur[1] + nb[k][1]
            if filled(r, c):
                move = (cur, (r, c))
                if first_move is None:
                    first_move = move
                elif move == first_move:
                    return path[:-1]
                back = (k + 4) % 8
                cur = (r, c)
                path.append(cur)
                break
        else:
            return path                              # a single cell
    return path


def _holes(mask) -> int:
    """Closed gaps inside the silhouette: empty components not reached from the border."""
    H, W = mask.shape
    seen = mask.copy()
    stack = [(r, c) for r in (0, H - 1) for c in range(W)] + [(r, c) for r in range(H) for c in (0, W - 1)]
    stack = [p for p in stack if not seen[p]]
    for p in stack:
        seen[p] = True
    while stack:
        r, c = stack.pop()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (r + dr, c + dc)
            if 0 <= q[0] < H and 0 <= q[1] < W and not seen[q]:
                seen[q] = True
                stack.append(q)
    gap = ~seen
    n = 0
    while gap.any():
        r, c = map(int, np.argwhere(gap)[0])
        stack = [(r, c)]
        gap[r, c] = False
        while stack:
            r, c = stack.pop()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (r + dr, c + dc)
                if 0 <= q[0] < H and 0 <= q[1] < W and gap[q]:
                    gap[q] = False
                    stack.append(q)
        n += 1
    return n


def _simplify(poly, tol):
    """Douglas-Peucker on a closed polygon (split at the two farthest-apart points)."""
    def dp(pts):
        if len(pts) < 3:
            return pts
        a, b = pts[0], pts[-1]
        ab = b - a
        L = np.linalg.norm(ab)
        rel = pts - a
        d = (np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / L) if L > 1e-12 else np.linalg.norm(rel, axis=1)
        i = int(np.argmax(d))
        if d[i] <= tol:
            return np.stack([a, b])
        return np.concatenate([dp(pts[:i + 1])[:-1], dp(pts[i:])])
    j = int(np.argmax(np.linalg.norm(poly - poly[0], axis=1)))
    ring = np.concatenate([poly, poly[:1]])
    out = np.concatenate([dp(ring[:j + 1])[:-1], dp(ring[j:])[:-1]])
    return out


def _onto(bvh, P, d):
    """P carried along +d or -d, whichever is nearer, onto the surface: (world points, hit)."""
    out, hit = [], []
    for p in P:
        o, q = Vector(p), None
        for dv in (Vector(d), -Vector(d)):
            loc, _, _, dist = bvh.ray_cast(o, dv)
            if loc is not None and (q is None or dist < q[1]):
                q = (loc, dist)
        hit.append(q is not None)
        out.append(np.array(q[0]) if q is not None else np.asarray(p))
    return np.asarray(out), np.asarray(hit)


def _outline_object(name, pts):
    col = bpy.data.collections.get("outlines")
    if col is None:
        col = bpy.data.collections.new("outlines")
        bpy.context.scene.collection.children.link(col)
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(p) for p in pts], [], [list(range(len(pts)))])
    me.update()
    ob = bpy.data.objects.new(name, me)
    col.objects.link(ob)
    return ob.name


def project(obj, surface, direction=None, cell=0.005, make_outline=True) -> dict:
    ob, sf = bpy.data.objects[obj], bpy.data.objects[surface]
    bpy.context.view_layer.update()                                  # matrix_world of fresh edits
    V, T = _world_triangles(ob)
    if not len(T):
        return {"error": f"{obj} has no faces"}
    bvh = _world_bvh(sf)
    centre = V.mean(0)
    d = np.asarray(direction, np.float64) if direction is not None else _surface_normal(bvh, centre)
    d = d / np.linalg.norm(d)
    e1, e2 = _basis(d)
    P2 = np.stack([(V - centre) @ e1, (V - centre) @ e2], 1)
    mask, lo = _silhouette(P2, T, cell)
    cells = np.asarray(_outer_boundary(mask), np.float64)            # (row, col)
    ab = lo + (cells[:, ::-1] + 0.5) * cell                          # cell centres in (e1, e2)
    ab = _simplify(ab, cell)
    if len(ab) >= 3:
        x, y = ab[:, 0], ab[:, 1]
        if 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
            ab = ab[::-1]                                            # counter-clockwise in (e1, e2)
    P = centre + ab[:, :1] * e1 + ab[:, 1:] * e2
    W3, hit = _onto(bvh, P, d)
    out = {"object": obj, "surface": surface, "direction": np.round(d, 4).tolist(),
           "contour": np.round(W3, 4).tolist(), "n_points": int(len(W3)),
           "hit_fraction": round(float(hit.mean()), 3) if len(hit) else 0.0,
           "size_m": np.round(ab.max(0) - ab.min(0), 3).tolist(), "holes": _holes(mask),
           "outline_object": None}
    if make_outline and len(W3) >= 3:
        out["outline_object"] = _outline_object(f"outline_{obj}", W3)
    return out
