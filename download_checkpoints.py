"""Download the model checkpoints, each to where the code reads it.

    conda activate artisan3d
    HF_TOKEN=hf_... python download_checkpoints.py            everything (about 80 GB)
    python download_checkpoints.py --list                     what there is and where it goes
    python download_checkpoints.py --only sam3,mast3r         some of them

Several repositories are gated on Hugging Face: accept each one's licence on its page with the
account HF_TOKEN belongs to (sam3, sam3d, vggt_omega, dinov3, rmbg, flux_fill). A checkpoint
already in place is skipped, so an interrupted run can be started again.
"""
import argparse
import os
import shutil
import sys

REPO = os.path.dirname(os.path.abspath(__file__))


def _at(*parts: str) -> str:
    return os.path.join(REPO, *parts)


CHECKPOINTS = [
    {"name": "sam3", "kind": "file", "repo": "facebook/sam3",
     "revision": "3c879f39826c281e95690f02c7821c4de09afae7", "filename": "sam3.pt",
     "dest": _at("third_party", "sam3", "checkpoints", "sam3.pt")},
    {"name": "sam3d", "kind": "folder", "repo": "facebook/sam-3d-objects",
     "revision": "2e73555018d2741ccd486e56c24fac41155a1dc6", "subfolder": "checkpoints",
     "dest": _at("third_party", "sam-3d-objects", "checkpoints", "hf"), "marker": "pipeline.yaml",
     "touch": ["ss_encoder.safetensors", "ss_encoder.yaml"]},
    {"name": "moge", "kind": "cache", "repo": "Ruicheng/moge-vitl"},
    {"name": "vggt_omega", "kind": "file", "repo": "facebook/VGGT-Omega", "filename": "vggt_omega_1b_512.pt",
     "dest": _at("checkpoints", "VGGT-Omega", "vggt_omega_1b_512.pt")},
    {"name": "moge2", "kind": "cache", "repo": "Ruicheng/moge-2-vitl"},
    {"name": "mast3r", "kind": "folder", "repo": "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric",
     "revision": "06e7259f34c3060f322df5cb0c7b9094f57e41fc",
     "dest": _at("checkpoints", "mast3r"), "marker": "model.safetensors"},
    {"name": "mvinverse", "kind": "folder", "repo": "maddog241/mvinverse",
     "revision": "ac2d62d9ab2d8e23370dc4de5e6543cd52662c0e",
     "dest": _at("checkpoints", "mvinverse"), "marker": "model.safetensors"},
    {"name": "trellis2", "kind": "cache", "repo": "microsoft/TRELLIS.2-4B",
     "revision": "af44b45f2e35a493886929c6d786e563ec68364d"},
    {"name": "dinov3", "kind": "cache", "repo": "facebook/dinov3-vitl16-pretrain-lvd1689m",
     "revision": "ea8dc2863c51be0a264bab82070e3e8836b02d51"},
    {"name": "rmbg", "kind": "cache", "repo": "briaai/RMBG-2.0",
     "revision": "5df4c9c76d8170882c34f6986e848ee07fd0ba43"},
    {"name": "flux_fill", "kind": "cache", "repo": "black-forest-labs/FLUX.1-Fill-dev",
     "revision": "358293da0354175698b67ec8299acf928313a78a",
     "ignore": ["flux1-fill-dev.safetensors", "ae.safetensors"]},
    {"name": "dpi", "kind": "gdrive", "id": "1lFdi3NQL8MJOAUZxYVmesPxGpMYqkbW-",
     "dest": _at("third_party", "DPI", "models", "outdoor.pt")},
]


def _where(c: dict) -> str:
    return c.get("dest") or f"the Hugging Face cache ({c['repo']})"


def _main_ref(snapshot: str) -> str:
    return os.path.join(os.path.dirname(os.path.dirname(snapshot)), "refs", "main")


def _present(c: dict) -> bool:
    if c["kind"] == "cache":
        from fnmatch import fnmatch

        from huggingface_hub import HfApi, snapshot_download
        try:
            root = snapshot_download(c["repo"], revision=c.get("revision"), local_files_only=True,
                                     ignore_patterns=c.get("ignore"))
        except Exception:
            return False
        if not os.path.exists(_main_ref(root)):
            return False
        try:
            files = HfApi().list_repo_files(c["repo"], revision=c.get("revision"))
        except Exception:
            return True
        skip = c.get("ignore") or []
        return all(os.path.exists(os.path.join(root, f)) for f in files
                   if not any(fnmatch(f, p) for p in skip))
    dest = os.path.join(c["dest"], c["marker"]) if c["kind"] == "folder" else c["dest"]
    return os.path.exists(dest)


def _fetch(c: dict) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    if c["kind"] == "cache":
        root = snapshot_download(c["repo"], revision=c.get("revision"), ignore_patterns=c.get("ignore"))
        ref = _main_ref(root)
        if not os.path.exists(ref):
            os.makedirs(os.path.dirname(ref), exist_ok=True)
            with open(ref, "w") as f:
                f.write(os.path.basename(root))
        return
    if c["kind"] == "gdrive":
        import gdown

        os.makedirs(os.path.dirname(c["dest"]), exist_ok=True)
        part = c["dest"] + ".part"
        if gdown.download(id=c["id"], output=part, quiet=False) is None:
            raise RuntimeError("the Google Drive download returned nothing")
        os.replace(part, c["dest"])
        return
    if c["kind"] == "file":
        os.makedirs(os.path.dirname(c["dest"]), exist_ok=True)
        got = hf_hub_download(c["repo"], c["filename"], revision=c.get("revision"),
                              local_dir=os.path.dirname(c["dest"]))
        if os.path.abspath(got) != os.path.abspath(c["dest"]):
            shutil.move(got, c["dest"])
        return
    sub = c.get("subfolder")
    os.makedirs(c["dest"], exist_ok=True)
    if not sub:
        snapshot_download(c["repo"], revision=c.get("revision"), local_dir=c["dest"])
    else:
        stage = c["dest"] + ".download"
        snapshot_download(c["repo"], revision=c.get("revision"), allow_patterns=[f"{sub}/*"], local_dir=stage)
        for name in os.listdir(os.path.join(stage, sub)):
            shutil.move(os.path.join(stage, sub, name), os.path.join(c["dest"], name))
        shutil.rmtree(stage)
    for name in c.get("touch", []):
        p = os.path.join(c["dest"], name)
        if not os.path.exists(p):
            open(p, "w").close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="Comma-separated names (see --list).")
    ap.add_argument("--list", action="store_true", help="List the checkpoints and exit.")
    args = ap.parse_args()

    names = [n.strip() for n in args.only.split(",") if n.strip()]
    unknown = sorted(set(names) - {c["name"] for c in CHECKPOINTS})
    if unknown:
        ap.error(f"unknown name(s) {unknown}; names: {', '.join(c['name'] for c in CHECKPOINTS)}")
    chosen = [c for c in CHECKPOINTS if not names or c["name"] in names]
    if args.list:
        for c in chosen:
            print(f"{c['name']:11s} {'present' if _present(c) else 'missing':8s} {_where(c)}")
        return 0

    failed = []
    for c in chosen:
        if _present(c):
            print(f"{c['name']}: present, skipped")
            continue
        print(f"{c['name']}: downloading to {_where(c)}", flush=True)
        try:
            _fetch(c)
        except Exception as e:
            failed.append(c["name"])
            print(f"{c['name']}: FAILED: {type(e).__name__}: {' '.join(str(e).split())[:200]}")
            if type(e).__name__ == "GatedRepoError":
                print(f"{c['name']}: accept the licence at https://huggingface.co/{c['repo']} with the account "
                      f"HF_TOKEN belongs to, then run this again")
    if failed:
        print(f"failed: {', '.join(failed)} (a gated repository needs its licence accepted and HF_TOKEN set)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
