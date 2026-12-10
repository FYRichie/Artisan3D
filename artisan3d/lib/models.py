"""How the object_3d tools call their models: SAM 3 (masks) and SAM 3D (a mesh from one mask).

Vendor-API knowledge only — an argument name, a dtype, a device, a tensor layout the checkpoint
expects — no rule about the room. When a model changes, read its own source under
`third_party/<model>/` and change the call to match; every `WHY:` comment records something the
checkpoint on disk demands.

    sam3_masks(rgb_path, text=None, boxes=None, points=None, conf=0.3)
        -> [(mask HxW bool, bbox xyxy, score)]
    sam3d_mesh(rgb_path, mask, depth, pose, out_path, max_error=0.005)
        -> {mesh_path, canonical_to_world, simplified, stats}

Loading happens in the calling process, once per process (SAM 3 ~16 s, SAM 3D ~38 s on an RTX
A6000), on the first visible GPU; the memory goes back to the driver when the process exits.
"""
from __future__ import annotations

import contextlib
import os
import sys

import numpy as np

from artisan3d.lib import mesh_check

# WHY: sam3d_objects/__init__.py imports a module (sam3d_objects.init) that is not shipped unless
# this is set, and it must be set before the package is first imported.
os.environ.setdefault("LIDRA_SKIP_INIT", "1")

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAM3_ROOT = os.path.join(_REPO, "third_party", "sam3")
SAM3D_ROOT = os.path.join(_REPO, "third_party", "sam-3d-objects")

_loaded: dict = {}


def _device() -> str:
    import torch
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _ensure_sam3_importable() -> None:
    """Make `import sam3` resolve to the real package under SAM3_ROOT.

    WHY: a bare directory named `sam3` earlier on sys.path makes Python resolve `sam3` as an empty
    NAMESPACE package, and every `from sam3 import build_sam3_image_model` then fails with
    "(unknown location)" for the rest of the process. SAM3_ROOT goes first on the
    path, and an already-poisoned module (its __file__ is None) is evicted.
    """
    if os.path.isdir(os.path.join(SAM3_ROOT, "sam3")) and SAM3_ROOT not in sys.path:
        sys.path.insert(0, SAM3_ROOT)
    mod = sys.modules.get("sam3")
    if mod is not None and getattr(mod, "__file__", None) is None:
        for name in [k for k in list(sys.modules) if k == "sam3" or k.startswith("sam3.")]:
            del sys.modules[name]


@contextlib.contextmanager
def _autocast_restored():
    """WHY: the sam3 stack leaves the thread's CUDA autocast enabled, and the next
    float32 op in the process (a rasterize, a mesh clean-up) dies on a dtype mismatch."""
    import torch
    prev = torch.is_autocast_enabled()
    try:
        yield
    finally:
        torch.set_autocast_enabled(prev)


# ── SAM 3 ───────────────────────────────────────────────────────────────────────────────────────

def _sam3(conf: float):
    key = ("sam3", round(float(conf), 3))
    if key not in _loaded:
        with _autocast_restored():
            _ensure_sam3_importable()
            import sam3
            import torch
            from sam3 import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor

            root = SAM3_ROOT or os.path.join(os.path.dirname(sam3.__file__), "..")
            bpe = os.path.join(root, "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz")
            if not os.path.exists(bpe):
                bpe = os.path.join(root, "assets", "bpe_simple_vocab_16e6.txt.gz")
            ckpt = os.path.join(root, "checkpoints", "sam3.pt")
            dev = _device()
            model = build_sam3_image_model(bpe_path=bpe, device=dev,
                                           load_from_HF=not os.path.exists(ckpt),
                                           checkpoint_path=ckpt if os.path.exists(ckpt) else None,
                                           enable_inst_interactivity=False)
            # WHY: the builder only recognises the literal "cuda", so move the model explicitly; and
            # never .float() / .bfloat16() it: the checkpoint is deliberately mixed precision.
            _loaded[key] = Sam3Processor(model.to(torch.device(dev)), confidence_threshold=conf,
                                         device=dev)
    return _loaded[key]


def _xyxy_to_cxcywh_norm(box, W: int, H: int) -> list:
    """WHY: add_geometric_prompt takes normalised [cx, cy, w, h]; pixels put the box off-image."""
    x1, y1, x2, y2 = [float(v) for v in box]
    return [((x1 + x2) / 2.0) / W, ((y1 + y2) / 2.0) / H, (x2 - x1) / W, (y2 - y1) / H]


#: WHY: SAM 3 has no point prompt; a click becomes a box of this share of the long side, swept,
#: and SAM 3's best-scoring answer kept (a bar of soap recovers best around 0.06).
POINT_SCALES = (0.03, 0.05, 0.07, 0.10)


def _extract(state) -> list:
    masks, boxes, scores = state.get("masks"), state.get("boxes"), state.get("scores")
    out = []
    for k in range(0 if masks is None else len(masks)):
        m = masks[k].squeeze().detach().cpu().numpy().astype(bool)
        bb = boxes[k].detach().cpu().numpy().tolist() if boxes is not None else None
        out.append((m, bb, float(scores[k]) if scores is not None else 1.0))
    return out


def sam3_masks(rgb_path: str, text=None, boxes=None, points=None, conf: float = 0.3) -> list:
    """SAM 3 on ONE image. `text` and `boxes` go into one grounding pass (a box refines the text;
    a box alone segments what is inside it) and return every instance at a score >= `conf`; each
    click in `points` returns SAM 3's best answer over the box sweep. [(mask, bbox xyxy, score)]."""
    import torch
    from PIL import Image

    if not (text or boxes or points):
        raise ValueError("sam3_masks needs text, boxes or points")
    image = Image.open(rgb_path).convert("RGB")
    W, H = image.size
    proc = _sam3(conf)
    out = []
    # WHY: the checkpoint is mixed precision and expects a bfloat16 autocast; without it the bf16
    # linear weights meet float32 features and the matmul raises.
    ac = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
          if str(proc.device).startswith("cuda") else contextlib.nullcontext())
    with _autocast_restored(), ac:
        state = proc.set_image(image)
        if text or boxes:
            proc.reset_all_prompts(state)
            if text:
                state = proc.set_text_prompt(prompt=text, state=state)
            for b in boxes or []:
                state = proc.add_geometric_prompt(box=_xyxy_to_cxcywh_norm(b, W, H), label=True,
                                                  state=state)
            out.extend(_extract(state))
        for p in points or []:
            best = None
            for frac in POINT_SCALES:
                proc.reset_all_prompts(state)
                r = max(W, H) * frac / 2.0
                box = [p[0] - r, p[1] - r, p[0] + r, p[1] + r]
                state = proc.add_geometric_prompt(box=_xyxy_to_cxcywh_norm(box, W, H), label=True,
                                                  state=state)
                for cand in _extract(state):
                    if best is None or cand[2] > best[2]:
                        best = cand
            if best is not None:
                out.append(best)
    return [c for c in out if c[0].any()]


# ── SAM 3D ──────────────────────────────────────────────────────────────────────────────────────

def _sam3d():
    if "sam3d" not in _loaded:
        import torch
        from filelock import FileLock
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        if SAM3D_ROOT not in sys.path:
            sys.path.insert(0, SAM3D_ROOT)
        # WHY: SAM 3D builds several Dino embedders through torch.hub; on a cold cache the hub
        # extraction starts with an rmtree, and two processes doing it at once both die. Warm it
        # under a file lock.
        hub = torch.hub.get_dir()
        os.makedirs(hub, exist_ok=True)
        with FileLock(os.path.join(hub, "dinov2_repo.lock")):
            torch.hub.list("facebookresearch/dinov2", trust_repo=True, verbose=False)
        ckpt_dir = os.path.join(SAM3D_ROOT, "checkpoints", "hf")
        config = OmegaConf.load(os.path.join(ckpt_dir, "pipeline.yaml"))
        # WHY: the default nvdiffrast engine wants its own EGL context and segfaults beside another
        # owner; pytorch3d needs none.
        config.rendering_engine = "pytorch3d"
        dev = _device()
        # WHY: nested submodules are built with device="cuda" (the CURRENT device) and are not moved
        # by .to(dev); pin the current device during construction.
        ctx = torch.cuda.device(dev) if dev.startswith("cuda") else contextlib.nullcontext()
        with ctx:
            _loaded["sam3d"] = instantiate(config, device=dev, compile_model=False,
                                           workspace_dir=ckpt_dir)
    return _loaded["sam3d"]


def _pointmap(depth, K):
    """Planar depth + intrinsics -> an (H, W, 3) PyTorch3D pointmap. WHY: image coordinates are
    x-right / y-down and PyTorch3D is x-right / y-up, so X and Y are negated."""
    import torch
    Hh, Ww = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    yy, xx = torch.meshgrid(torch.arange(Hh), torch.arange(Ww), indexing="ij")
    z = depth
    return torch.stack((-((xx.float() - cx) * z / fx), -((yy.float() - cy) * z / fy), z), dim=-1)


#: The one reflection between SAM 3D's mesh frame and its pose frame. It goes into the mesh's
#: vertices, never into the pose: a pose with det < 0 turns every face inside out in a renderer
#: that does not re-wind for it (Mitsuba renders such an object black), and a
#: simulator's pose (position + quaternion) cannot hold a mirror.
MESH_MIRROR = np.diag([1.0, 1.0, -1.0, 1.0])


def _canonical_to_world(rotation, translation, scale, cam_to_world) -> np.ndarray:
    """SAM 3D's pose -> a canonical->world 4x4 (a proper rotation times scale).

    WHY the diag(1, -1, -1) bridge: SAM 3D composes the pose in an OpenCV camera (+Z forward) and
    the input c2w is OpenGL (-Z forward); without it every object lands at its mirror image behind
    the camera.
    """
    import torch
    from pytorch3d.transforms import quaternion_to_matrix

    f = torch.float32
    R_ZUP_TO_YUP = torch.tensor([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=f)
    R_P3D_TO_CAM = torch.tensor([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=f)
    R = quaternion_to_matrix(rotation.to(f))
    S = torch.eye(3, dtype=f) * scale if scale.numel() == 1 else torch.diag(scale)
    H_gs, H_p3d, H_gl = torch.eye(4, dtype=f), torch.eye(4, dtype=f), torch.eye(4, dtype=f)
    H_gs[:3, :3] = R.T @ S @ R_ZUP_TO_YUP
    H_gs[:3, 3] = translation
    H_p3d[:3, :3] = R_P3D_TO_CAM
    H_gl[1, 1] = H_gl[2, 2] = -1.0
    return (torch.from_numpy(cam_to_world.astype(np.float32)) @ H_gl @ H_p3d @ H_gs).numpy()


def sam3d_mesh(rgb: np.ndarray, mask: np.ndarray, depth: np.ndarray, K: np.ndarray,
               cam_to_world: np.ndarray, out_path: str, max_error: float = 0.005) -> dict:
    """SAM 3D on one view (rgb uint8 HxWx3, mask bool, planar depth, 3x3 K, OpenGL c2w) -> a mesh
    in SAM 3D's canonical space at `out_path`, cleaned and simplified, and its canonical->world.

    Returns {mesh_path, canonical_to_world, simplified, stats | note}. When the clean-up cannot
    run, the raw mesh is kept (it cost GPU minutes) and `note` says why.
    """
    import torch
    import trimesh

    gen = _sam3d()
    depth_t = torch.from_numpy(depth.astype(np.float32))
    pointmap = _pointmap(depth_t, K.astype(np.float64))
    # WHY: SAM 3D asserts a uint8 RGBA input, so the mask becomes an alpha channel in [0, 255].
    alpha = mask.astype(np.uint8) * 255
    # WHY: the pipeline is not callable (use .run()); pointmap by KEYWORD (the fourth positional slot
    # is stage1_only); spconv allocates on the CURRENT device, so pin it; texture baking needs
    # diff_gaussian_rasterization, which is not installed.
    with torch.cuda.device(gen.device):
        out = gen.run(rgb.astype(np.uint8), alpha, 42, pointmap=pointmap, with_mesh_postprocess=False,
                      with_texture_baking=False, use_vertex_color=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    raw = out["glb"]
    if isinstance(raw, trimesh.Scene):
        raw = raw.to_geometry()
    raw.apply_transform(MESH_MIRROR)                   # trimesh re-winds, faces still face out
    raw_path = os.path.splitext(out_path)[0] + "_raw.obj"
    raw.export(raw_path)
    result = {"canonical_to_world": _canonical_to_world(
        out["rotation"].squeeze().cpu().float(), out["translation"][0].cpu().float(),
        out["scale"][0].cpu().float(), cam_to_world).tolist()}
    try:
        stats = _clean(raw_path, out_path, max_error)
    except Exception as exc:  # noqa: BLE001 — keep the expensive mesh, say why it is raw
        import shutil
        shutil.copy2(raw_path, out_path)
        result.update(mesh_path=out_path, simplified=False,
                      note=f"clean-up did not run ({type(exc).__name__}: {exc}); the mesh is SAM 3D's raw one")
        return result
    result.update(mesh_path=out_path, simplified=True, stats=stats)
    return result


def _merged(mesh):
    """The mesh as a file reload sees it: vertices merged, zero-area faces and pieces of fewer
    than four faces dropped (two coincident triangles read as a closed piece with no volume)."""
    import trimesh
    m = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), process=True)
    m.update_faces(m.nondegenerate_faces())
    pieces = m.split(only_watertight=False)
    keep = [p for p in pieces if len(p.faces) >= 4]
    if keep and len(keep) < len(pieces):
        m = trimesh.util.concatenate(keep)
    m.remove_unreferenced_vertices()
    return trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=True)


def _close_pieces(mesh):
    """Every invalid piece run through MeshFix (piece by piece: MeshFix keeps only the largest
    piece it is given); valid pieces untouched, a piece MeshFix empties dropped."""
    import pymeshfix
    import trimesh
    out = []
    for p in mesh.split(only_watertight=False):
        if not mesh_check.problems(p):
            out.append(p)
            continue
        v, f = pymeshfix.clean_from_arrays(np.asarray(p.vertices), np.asarray(p.faces))
        if len(f):
            out.append(trimesh.Trimesh(v, f, process=True))
    return _merged(trimesh.util.concatenate(out)) if out else mesh


def _clean(raw_path: str, out_path: str, max_error: float) -> dict:
    """CuMesh: repair non-manifold edges, drop specks, simplify by QEM error (`max_error` x the
    bbox diagonal, so flat parts collapse and curved ones keep their faces); then the first of
    simplified / simplified closed / unsimplified / unsimplified closed whose WRITTEN file is
    valid (a reload merges vertices, which is where a mesh valid in memory can open)."""
    import cumesh as cm
    import torch
    import trimesh

    m = trimesh.load(raw_path, force="mesh")
    verts = torch.from_numpy(np.asarray(m.vertices, np.float32)).cuda().contiguous()
    faces = torch.from_numpy(np.asarray(m.faces, np.int32)).cuda().contiguous()
    n_before = int(faces.shape[0])
    cu = cm.CuMesh()
    cu.init(verts, faces)

    # WHY every step is guarded: CuMesh sizes its kernel grids by face/component counts, and a
    # degenerate mesh launches a 0-block grid (CUDA error 9). Skip the step, keep the mesh.
    def _try(step):
        if cu.num_faces:
            try:
                step()
            except RuntimeError:
                pass

    _try(cu.repair_non_manifold_edges)
    ext = verts.max(0)[0] - verts.min(0)[0]
    _try(lambda: cu.remove_small_connected_components(float((ext[0] * ext[1]).item()) * 0.001))
    full = cu.read() if cu.num_faces else (verts, faces)
    full = (full[0].clone(), full[1].clone())
    if cu.num_faces:
        max_t = (max_error * float(torch.norm(ext).item())) ** 2
        t, n = 1e-8, cu.num_faces
        while t <= max_t:
            try:
                _, n_new = cu.cu_mesh.simplify_step(1e-2, 1e-3, t, False)
            except RuntimeError:
                break
            if (n - n_new) / max(n, 1) < 1e-2:
                t *= 10                                # no progress at this error level
            n = n_new
            if n == 0:
                break
        sv, sf = cu.read()
    else:
        sv, sf = verts, faces
    if int(sf.shape[0]) == 0:
        sv, sf = verts, faces
    simplified = _merged(trimesh.Trimesh(sv.cpu().numpy(), sf.cpu().numpy(), process=False))
    unsimplified = _merged(trimesh.Trimesh(full[0].cpu().numpy(), full[1].cpu().numpy(), process=False))
    candidates = (("simplified", lambda: simplified), ("closed", lambda: _close_pieces(simplified)),
                  ("unsimplified", lambda: unsimplified),
                  ("unsimplified, closed", lambda: _close_pieces(unsimplified)))
    kept, bad = None, []
    for name, make in candidates:
        mesh = make()
        if mesh.is_watertight:
            trimesh.repair.fix_normals(mesh)           # a closed mesh's normals point out
        mesh.export(out_path)
        bad = mesh_check.problems(out_path)
        if not bad:
            kept = name
            break
    if kept is None:
        kept = "simplified, not valid"
        simplified.export(out_path)
        bad = mesh_check.problems(out_path)
    return {"faces_before": n_before, "faces_after": int(len(trimesh.load(out_path, force="mesh").faces)),
            "kept": kept, "problems": bad}
