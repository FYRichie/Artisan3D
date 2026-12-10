"""How the texture tools call Trellis2 (its texturing pipeline): an object's PBR maps from one
cut-out image, baked on the object's own mesh and UV atlas.

Vendor-API knowledge only — an argument name, a checkpoint path, a frame or UV convention the model
expects — no rule about the room. When the model changes, read its own source under
`third_party/SegviGen/trellis2/` and change the call to match; every `WHY:` comment records something
the checkpoint on disk demands.

    cutout(rgb, mask, pad=16)                      -> RGBA uint8: the object on a transparent ground
    texture_maps(rgba, V, F, UV, texture_size=2048, seed=42)
        -> {albedo HxWx3, roughness HxW, metallic HxW, transparency HxW}  uint8, on the atlas UV
           (texel row = (1 - v) * H, Blender's UV convention)

The mesh goes in +Y up (SAM 3D's canonical frame); the pipeline normalises it itself. Loading
happens in the calling process, once per process (~60 s), on the first visible GPU (~20 GB at
texture_size 2048); the memory goes back to the driver when the process exits.
"""
from __future__ import annotations

import contextlib
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEGVIGEN_ROOT = os.path.join(_REPO, "third_party", "SegviGen")
#: The checkpoint: the hub snapshot in the local HF cache.
TRELLIS2_HUB_ID = "microsoft/TRELLIS.2-4B"

_loaded: dict = {}


def _ckpt_dir() -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(TRELLIS2_HUB_ID, local_files_only=True)


def _pipeline():
    if "trellis2" not in _loaded:
        # WHY: SegviGen ships `trellis2/` as a plain folder of its checkout, not an installed
        # package; and the tool that calls this is itself named trellis2.py, so its folder (first
        # on sys.path when it runs as a script) would answer `import trellis2`. SEGVIGEN_ROOT goes
        # first, and a `trellis2` module from anywhere else is evicted.
        if SEGVIGEN_ROOT in sys.path:
            sys.path.remove(SEGVIGEN_ROOT)
        sys.path.insert(0, SEGVIGEN_ROOT)
        mod = sys.modules.get("trellis2")
        if mod is not None and not str(getattr(mod, "__file__", "")).startswith(SEGVIGEN_ROOT):
            for name in [k for k in sys.modules if k == "trellis2" or k.startswith("trellis2.")]:
                del sys.modules[name]
        # WHY: the image encoder (DINOv3) and the background remover (RMBG-2.0) are named by hub
        # id in texturing_pipeline.json and both are in the local cache: read them from there,
        # never from the network (a missing one fails at once instead of downloading mid-run).
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from trellis2 import pipelines

        # WHY: texturing_pipeline.json, not the default pipeline.json (that is the image-to-3D
        # model set, which generates a new shape).
        p = pipelines.Trellis2TexturingPipeline.from_pretrained(_ckpt_dir(),
                                                                config_file="texturing_pipeline.json")
        # WHY: .cuda() returns None (in place), so it is never chained; under the config's low_vram
        # it moves no weights up front, each stage pages its model to the GPU around its own use.
        p.cuda()
        _loaded["trellis2"] = p
    return _loaded["trellis2"]


def cutout(rgb: np.ndarray, mask: np.ndarray, pad: int = 16) -> np.ndarray:
    """The object on a transparent ground, cropped to the mask's box plus `pad` px. WHY: with an
    alpha channel that is not all opaque the pipeline uses it as the object's silhouette; a plain
    RGB frame goes through its background remover, which keeps whatever stands out in the frame."""
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    y1, y2 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    x1, x2 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    return np.dstack([rgb[..., :3], mask.astype(np.uint8) * 255])[y1:y2, x1:x2].astype(np.uint8)


@contextlib.contextmanager
def _keep_atlas(pipeline, uv: np.ndarray):
    """Bake into OUR atlas. WHY: `preprocess_mesh` rebuilds the mesh as Trimesh(vertices, faces),
    which drops the UVs, so `postprocess_mesh` unwraps a second atlas of its own and the maps come
    back indexed by UVs nothing else holds (right colours, scrambled placement). The rebuild keeps
    vertex count and order, so the per-vertex UVs are put back 1:1. And WHY the subclass:
    `postprocess_mesh` swaps the axes of `mesh.vertex_normals` in place, which trimesh serves
    read-only from its cache."""
    import trimesh

    class _Writable(trimesh.Trimesh):
        @property
        def vertex_normals(self):
            return np.array(trimesh.Trimesh.vertex_normals.fget(self), dtype=np.float64)

        @vertex_normals.setter
        def vertex_normals(self, values):
            trimesh.Trimesh.vertex_normals.fset(self, values)

    original = pipeline.preprocess_mesh

    def preprocess_mesh(mesh):
        out = original(mesh)
        out = _Writable(vertices=out.vertices, faces=out.faces, process=False)
        out.visual = trimesh.visual.TextureVisuals(uv=uv.copy())
        return out

    pipeline.preprocess_mesh = preprocess_mesh
    try:
        yield
    finally:
        pipeline.__dict__.pop("preprocess_mesh", None)


def texture_maps(rgba: np.ndarray, V: np.ndarray, F: np.ndarray, UV: np.ndarray,
                 texture_size: int = 2048, seed: int = 42) -> dict:
    """Trellis2 on one cut-out (RGBA uint8) for the mesh (V +Y up, F, per-vertex UV) -> the maps
    on that atlas. Raises when the pipeline baked into another atlas."""
    import torch
    import trimesh
    from PIL import Image

    pipe = _pipeline()
    mesh = trimesh.Trimesh(np.asarray(V, float), np.asarray(F, np.int64), process=False,
                           visual=trimesh.visual.TextureVisuals(uv=np.asarray(UV, float)))
    try:
        with _keep_atlas(pipe, np.asarray(UV, float)):
            out = pipe.run(mesh=mesh, image=Image.fromarray(rgba, "RGBA"), seed=seed,
                           texture_size=int(texture_size))
    except Exception:
        # WHY: under low_vram each stage pages its model GPU<->CPU without a try/finally, so a
        # failure mid-run (an OOM on a .to()) strands a model on the wrong device and every later
        # call in this process fails. Drop the pipeline; the next call loads a fresh one.
        _loaded.pop("trellis2", None)
        torch.cuda.empty_cache()
        raise
    got = np.asarray(getattr(out.visual, "uv", None) if out.visual is not None else None)
    if got.shape != np.shape(UV) or not np.allclose(got, UV, atol=1e-4):
        raise RuntimeError(f"Trellis2 baked into another UV atlas (uv {got.shape} vs {np.shape(UV)}): "
                           "its maps would be scrambled on the mesh")
    mat = out.visual.material
    # WHY: the pipeline packs alpha into baseColor's A and roughness / metallic into the G / B of
    # metallicRoughness (glTF's layout). Alpha is its opacity estimate: transparency = 1 - alpha.
    base = np.asarray(mat.baseColorTexture.convert("RGBA"))
    mr = np.asarray(mat.metallicRoughnessTexture.convert("RGB"))
    return {"albedo": base[..., :3].copy(), "roughness": mr[..., 1].copy(), "metallic": mr[..., 2].copy(),
            "transparency": (255 - base[..., 3]).astype(np.uint8)}
