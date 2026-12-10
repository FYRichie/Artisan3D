"""Is a mesh valid: the fixed properties a physics collider and an inside/outside test assume.

    problems(mesh_or_path) -> []  when valid, else one line per failed property

Closed (every edge shared by exactly two faces), no non-manifold edges (none shared by three or
more), no degenerate faces (zero area), no duplicate faces, consistent winding. The same test for
an object and for a room part.
"""
from __future__ import annotations

import numpy as np

AREA_EPS = 1e-12


def problems(mesh) -> list[str]:
    import trimesh

    m = trimesh.load(mesh, force="mesh", process=False) if isinstance(mesh, str) else mesh
    F = np.asarray(m.faces, np.int64)
    if not len(F):
        return ["no faces"]
    out = []
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    if (counts == 1).any():
        out.append(f"not closed: {int((counts == 1).sum())} open edges")
    if (counts > 2).any():
        out.append(f"non-manifold: {int((counts > 2).sum())} edges shared by 3+ faces")
    degenerate = int((np.asarray(m.area_faces) <= AREA_EPS).sum())
    if degenerate:
        out.append(f"{degenerate} degenerate faces")
    dup = len(F) - len(np.unique(np.sort(F, axis=1), axis=0))
    if dup:
        out.append(f"{dup} duplicate faces")
    if not (counts > 2).any() and not m.is_winding_consistent:
        out.append("inconsistent winding")
    return out
