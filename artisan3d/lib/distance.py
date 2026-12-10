"""Point → mesh distance through a BVH — the distance kernel of the transformation examples
(`forkable/transformation/fit.py`, `physics.py`, `contacts.py`).

A query walks a bounding-volume hierarchy (warp), so its cost grows with log(faces): on 40k
points a 741k-face mesh takes 22 ms and a 13k-face one 1.7 ms, where testing every point against
every triangle takes 436 ms and 158 ms.
warp answers only WHICH triangle is nearest and WHERE on it; the distance is computed here in
torch from the vertices the caller passes, so it carries gradients to the points and to the mesh.
The inside/outside sign is ray parity, independent of face orientation. Winding number is not:
the room shell faces inward (it is seen from inside), and a winding sign reads its whole interior
as outside.

One BVH per mesh topology (a faces array), refit to the vertices of each call — 1.7 ms at 741k
faces — so a body that moves every solver step keeps its tree.

Also here: `ray_hits`, the first hit of each ray (what `contacts` casts), and `surface_samples`,
the fixed area-weighted points that stand in for a mesh on the
QUERY side of every measurement, so no measurement's cost grows with how finely an object
happens to be meshed.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
import warp as wp

wp.config.log_level = wp.LOG_WARNING
wp.init()

#: Floor under the sqrt (m²): bounds the gradient at zero distance, ~3.2e-5 m.
_SQ_EPS = 1e-9
#: Meshes whose BVH is kept between calls (least recently used is dropped first).
_MAX_BVH = 64
#: Search radius of a query (m): larger than any room, so every query has an answer.
_MAX_DIST = wp.constant(1.0e4)


@wp.kernel
def _closest(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), signed: int,
             face: wp.array(dtype=wp.int32), uv: wp.array(dtype=wp.vec2),
             sign: wp.array(dtype=wp.float32)):
    i = wp.tid()
    if signed != 0:
        q = wp.mesh_query_point_sign_parity(mesh, pts[i], _MAX_DIST)
    else:
        q = wp.mesh_query_point_no_sign(mesh, pts[i], _MAX_DIST)
    if q.result:
        face[i] = q.face
        uv[i] = wp.vec2(q.u, q.v)
        sign[i] = q.sign if signed != 0 else 1.0
    else:
        face[i] = -1


@wp.kernel
def _ray(mesh: wp.uint64, org: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), max_t: float,
         t_out: wp.array(dtype=wp.float32), n_out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, org[i], dirs[i], max_t)
    if q.result:
        t_out[i] = q.t
        n_out[i] = q.normal
    else:
        t_out[i] = -1.0


class _Bvh:
    """The BVH of one faces array, holding its own float32 vertex buffer to refit into."""

    def __init__(self, verts: torch.Tensor, faces: torch.Tensor):
        self.faces = faces                                    # kept alive: the cache key is its id
        self.buf = verts.detach().to(torch.float32).contiguous().clone()
        idx = faces.to(torch.int32).reshape(-1).contiguous()
        self.idx = idx
        self.mesh = wp.Mesh(points=wp.from_torch(self.buf, dtype=wp.vec3),
                            indices=wp.from_torch(idx))

    def refit(self, verts: torch.Tensor):
        self.buf.copy_(verts.detach().to(torch.float32))
        self.mesh.refit()


_CACHE: "OrderedDict[int, _Bvh]" = OrderedDict()


def _bvh(verts: torch.Tensor, faces: torch.Tensor) -> _Bvh:
    key = id(faces)
    b = _CACHE.get(key)
    if b is None or b.faces is not faces or b.buf.shape != verts.shape or b.buf.device != verts.device:
        b = _Bvh(verts, faces)
        _CACHE[key] = b
        while len(_CACHE) > _MAX_BVH:
            _CACHE.popitem(last=False)
    else:
        b.refit(verts)
    _CACHE.move_to_end(key)
    return b


def _stream(device: torch.device):
    return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))) \
        if device.type == "cuda" else wp.ScopedDevice("cpu")


def nearest(points: torch.Tensor, verts: torch.Tensor, faces: torch.Tensor, signed: bool = False):
    """(closest point on the mesh per query point, sign: -1 inside / +1 outside, all +1 unsigned).
    The closest point is differentiable in `verts`; the triangle choice is not."""
    n = int(points.shape[0])
    dev = points.device
    if n == 0:
        return points.new_zeros((0, 3)), points.new_ones((0,))
    p = points.detach().to(torch.float32).contiguous()
    face = torch.empty(n, dtype=torch.int32, device=dev)
    uv = torch.empty((n, 2), dtype=torch.float32, device=dev)
    sign = torch.empty(n, dtype=torch.float32, device=dev)
    with _stream(dev):
        b = _bvh(verts, faces)
        wp.launch(_closest, dim=n, inputs=[b.mesh.id, wp.from_torch(p, dtype=wp.vec3), int(signed),
                                           wp.from_torch(face), wp.from_torch(uv, dtype=wp.vec2),
                                           wp.from_torch(sign)])
    if bool((face < 0).any()):
        raise ValueError("a distance query found no triangle — the mesh is empty")
    tri = faces[face.long()]                                   # (n, 3) vertex ids
    u, v = uv[:, :1].to(verts.dtype), uv[:, 1:].to(verts.dtype)
    c = u * verts[tri[:, 0]] + v * verts[tri[:, 1]] + (1.0 - u - v) * verts[tri[:, 2]]
    return c, sign.to(points.dtype)


def ray_hits(origins: torch.Tensor, dirs: torch.Tensor, verts: torch.Tensor, faces: torch.Tensor,
             max_t: float = 1.0e4):
    """First hit of each ray on the mesh: (t (n,), -1 where it misses; the hit face's normal (n, 3)
    as the mesh winds it). `dirs` are unit vectors, so t is in metres."""
    n = int(origins.shape[0])
    dev = origins.device
    t = torch.empty(n, dtype=torch.float32, device=dev)
    nrm = torch.zeros((n, 3), dtype=torch.float32, device=dev)
    if n == 0:
        return t, nrm
    o = origins.detach().to(torch.float32).contiguous()
    d = dirs.detach().to(torch.float32).contiguous()
    with _stream(dev):
        b = _bvh(verts, faces)
        wp.launch(_ray, dim=n, inputs=[b.mesh.id, wp.from_torch(o, dtype=wp.vec3),
                                       wp.from_torch(d, dtype=wp.vec3), float(max_t),
                                       wp.from_torch(t), wp.from_torch(nrm, dtype=wp.vec3)])
    return t, nrm


def unsigned_m(points: torch.Tensor, verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Distance in METRES from each point to the nearest triangle of (verts, faces)."""
    c, _ = nearest(points, verts, faces, signed=False)
    return torch.sqrt(((points - c) ** 2).sum(dim=1).clamp_min(_SQ_EPS))


def signed_m(points: torch.Tensor, verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Signed distance in METRES, NEGATIVE INSIDE the mesh (ray parity: a closed mesh, any face
    orientation)."""
    c, s = nearest(points, verts, faces, signed=True)
    return torch.sqrt(((points - c) ** 2).sum(dim=1).clamp_min(_SQ_EPS)) * s


# ── host-side mesh cache ─────────────────────────────────────────────────────────

_TENSORS: "OrderedDict[tuple, tuple]" = OrderedDict()


def faces_tensor(faces: np.ndarray, device, dtype=torch.long) -> torch.Tensor:
    """The device copy of a faces array. A READ-ONLY array is one a cache owns (`lib/scene.py`),
    so its copy is kept and the SAME tensor comes back for it — the BVH built on it, or a
    rasteriser's upload, is reused across calls; the entry holds the array, so its id cannot be
    reused while cached. A writable array is a caller's own and is copied each time."""
    if getattr(getattr(faces, "flags", None), "writeable", True):
        return torch.tensor(np.asarray(faces), dtype=dtype, device=device)
    key = (id(faces), str(device), dtype)
    hit = _TENSORS.get(key)
    if hit is not None and hit[0] is faces:
        _TENSORS.move_to_end(key)
        return hit[1]
    t = torch.tensor(np.asarray(faces), dtype=dtype, device=device)   # a copy: `faces` may be read-only
    _TENSORS[key] = (faces, t)
    while len(_TENSORS) > _MAX_BVH:
        _TENSORS.popitem(last=False)
    return t


def surface_samples(verts: torch.Tensor, faces: torch.Tensor, n: int, seed: int = 0):
    """(tri (n,3) vertex ids, bary (n,3)) — `n` fixed area-weighted points on the surface. The
    positions are `(bary[..., None] * verts[tri]).sum(1)` for whatever pose `verts` holds, so the
    same points follow the body. Deterministic for a given mesh, `n` and `seed`."""
    g = torch.Generator(device=verts.device).manual_seed(int(seed))
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = (0.5 * torch.cross(v1 - v0, v2 - v0, dim=1).norm(dim=1)).clamp_min(1e-12)
    idx = torch.multinomial(area, int(n), replacement=True, generator=g)
    u = torch.rand(int(n), 1, device=verts.device, generator=g)
    w = torch.rand(int(n), 1, device=verts.device, generator=g)
    flip = (u + w) > 1.0
    u, w = torch.where(flip, 1.0 - u, u), torch.where(flip, 1.0 - w, w)
    return faces[idx], torch.cat([1.0 - u - w, u, w], dim=1)
