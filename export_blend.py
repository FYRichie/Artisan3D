"""Export a run as one Blender file.

    python export_blend.py [config.yaml | run directory] [--out scene.blend]

The file holds the input cameras, the room parts, the objects and the lights, with every material
map, the environment map and the emission maps packed into it. The input points and the opening
outlines are left out. Default output: <run directory>/scene.blend.

The run comes from the config file's `output_dir` (default: config.yaml beside this script), or is
the directory given. Blender is the config's `blender_bin`, else $BLENDER_BIN, else
~/blender-5.1.0-linux-x64/blender.
"""
import os
import sys

REPO = os.path.dirname(os.path.realpath(__file__))
LEFT_OUT = ("input_points", "openings")


def _in_blender(run_dir: str, out: str) -> None:
    import bpy

    sys.path.insert(0, REPO)
    from artisan3d.tools.shared import load_run

    summary = load_run.load(run_dir=run_dir)
    if summary.startswith("no run at"):
        sys.exit(f"export_blend: {summary}")
    for name in LEFT_OUT:
        col = bpy.data.collections.get(name)
        if col is None:
            continue
        for ob in list(col.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(col)
    bpy.data.orphans_purge(do_recursive=True)

    bpy.ops.file.pack_all()
    images = [im for im in bpy.data.images if im.source == "FILE"]
    unpacked = [im.filepath for im in images if im.packed_file is None]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)

    counts = ", ".join(f"{c.name} {len(c.objects)}" for c in bpy.context.scene.collection.children)
    print(f"EXPORTED {out} ({os.path.getsize(out) / 1e6:.1f} MB): {counts}; "
          f"{len(images) - len(unpacked)} of {len(images)} images packed")
    for p in unpacked:
        print(f"NOT PACKED {p}")


def main() -> int:
    import argparse
    import subprocess

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", default=os.path.join(REPO, "config.yaml"),
                    help="A config file or a run directory.")
    ap.add_argument("--out", default="", help="The Blender file to write.")
    args = ap.parse_args()

    blender = os.environ.get("BLENDER_BIN") or os.path.expanduser("~/blender-5.1.0-linux-x64/blender")
    if os.path.isdir(args.source):
        run_dir = os.path.abspath(args.source)
    else:
        sys.path.insert(0, REPO)
        from artisan3d import config

        try:
            cfg = config.load(args.source)
        except (OSError, ValueError) as e:
            ap.error(str(e))
        run_dir, blender = cfg["output_dir"], cfg["blender_bin"]
    if not os.path.exists(os.path.join(run_dir, "input.json")):
        ap.error(f"no run at {run_dir} (no input.json)")
    if not os.path.exists(blender):
        ap.error(f"no Blender executable at {blender}")
    out = os.path.abspath(args.out or os.path.join(run_dir, "scene.blend"))
    r = subprocess.run([blender, "-b", "--factory-startup", "--python", os.path.realpath(__file__),
                        "--", run_dir, out], capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith(("EXPORTED", "NOT PACKED", "export_blend:"))]
    print("\n".join(lines) if lines else (r.stderr or r.stdout)[-2000:])
    return 0 if any(ln.startswith("EXPORTED") for ln in lines) else 1


if __name__ == "__main__":
    if "--" in sys.argv and "bpy" in sys.modules:
        _in_blender(*sys.argv[sys.argv.index("--") + 1:][:2])
    else:
        sys.exit(main())
