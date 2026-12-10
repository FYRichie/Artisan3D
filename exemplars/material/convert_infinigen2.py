"""Convert Infinigen 2's procedural shader presets (procfunc code) into Blender materials, saved in
one .blend the texture agent appends from, as it does from materials.blend.

    ~/blender-5.1.0-linux-x64/blender -b --factory-startup --python exemplars/material/convert_infinigen2.py \\
        [-- --only marble,terrazzo] [--out exemplars/material/infinigen2.blend]

Inputs (download.sh fetches them): exemplars/material/infinigen2/shaders/ (Infinigen 2, BSD-3) and
exemplars/material/procfunc/src/ (procfunc, BSD-3). procfunc targets bpy 4.2 as a pip module; here
it runs inside Blender 5.1's own Python, so nothing is installed anywhere. Its one other dependency,
pandas, reads a node manifest that only procfunc's reverse transpiler uses: a stub stands in for it.

Every function named `*_preset` in a module of `base_materials` or `composites` is called with the
object's coordinates (Texture Coordinate > Object, metres for an object at unit scale) and its
pf.Material is built into a Blender material named "Infinigen2 - <preset without _preset>". A preset
that fails is reported and skipped. Prints one line per material and a summary.
"""
import importlib
import inspect
import json
import os
import sys
import traceback
import types

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
only = []
out = os.path.join(HERE, "infinigen2.blend")
for i, a in enumerate(argv):
    if a == "--only":
        only = argv[i + 1].split(",")
    if a == "--out":
        out = argv[i + 1]


def _pandas_stub() -> None:
    """procfunc imports pandas for `read_json` (its node/op manifests) and two names in its manifest
    filter; neither is on the path of building a material."""
    pd = types.ModuleType("pandas")
    pd.read_json = lambda path, *a, **k: json.load(open(path))
    pd.DataFrame = pd.Series = list
    api = types.ModuleType("pandas.api")
    api_types = types.ModuleType("pandas.api.types")
    api_types.is_string_dtype = lambda dtype: False
    api.types = api_types
    pd.api = api
    sys.modules.update({"pandas": pd, "pandas.api": api, "pandas.api.types": api_types})


_pandas_stub()
sys.path[:0] = [os.path.join(HERE, "procfunc", "src"), HERE]      # `procfunc`, `infinigen2.shaders`
import procfunc as pf  # noqa: E402

# Socket names Blender renamed after 4.2 (procfunc's bindings use the 4.2 names): procfunc asks for
# the old name, and the matcher retries with the new one.
RENAMED = {"fac": "factor"}


def _socket_aliases() -> None:
    from procfunc.nodes.execute import construct_nodes, util

    orig = util.get_nth_socket

    def get_nth_socket(sockets, socket_name, index, debug_node_name=""):
        try:
            return orig(sockets, socket_name, index, debug_node_name)
        except ValueError:
            new = RENAMED.get(socket_name.lower())
            if new is None:
                raise
            return orig(sockets, new, index, debug_node_name)

    for m in (util, construct_nodes):
        if hasattr(m, "get_nth_socket"):
            m.get_nth_socket = get_nth_socket
    for m in list(sys.modules.values()):          # every module that imported it by name
        if getattr(m, "__name__", "").startswith("procfunc") and getattr(m, "get_nth_socket", None) is orig:
            m.get_nth_socket = get_nth_socket


_socket_aliases()

PACKAGES = ("infinigen2.shaders.base_materials", "infinigen2.shaders.composites")
SKIP = ("atmosphere", "lava", "ice", "leaf", "mud", "soil", "sand", "dirt", "cracked_ground", "emissive")

made, failed = [], []
for pkg in PACKAGES:
    folder = os.path.join(HERE, *pkg.split("."))
    for fn in sorted(os.listdir(folder)):
        name = fn[:-3]
        if not fn.endswith(".py") or fn.startswith("_") or name.startswith(SKIP):
            continue
        if only and not any(o in name for o in only):
            continue
        try:
            mod = importlib.import_module(f"{pkg}.{name}")
        except Exception as e:  # noqa: BLE001
            failed.append((f"{pkg}.{name}", f"import: {type(e).__name__}: {e}"))
            continue
        for fname in getattr(mod, "__all__", dir(mod)):
            f = getattr(mod, fname, None)
            if not (fname.endswith("_preset") and callable(f)):
                continue
            params = list(inspect.signature(f).parameters)
            if params[:1] != ["vector"]:
                continue
            try:
                res = f(pf.nodes.shader.coord().object)
                if not isinstance(res, pf.Material):
                    continue
                mat = res.item()
                mat.name = "Infinigen2 - " + fname[: -len("_preset")]
                mat.use_fake_user = True
                made.append(mat.name)
                print("MADE", mat.name, len(mat.node_tree.nodes), "nodes", flush=True)
            except Exception as e:  # noqa: BLE001
                failed.append((f"{name}.{fname}", f"{type(e).__name__}: {e}"))
                traceback.print_exc()

for m in [m for m in bpy.data.materials if not m.name.startswith("Infinigen2 - ")]:
    bpy.data.materials.remove(m)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
print(f"SAVED {len(made)} materials -> {out}; failed {len(failed)}")
for what, why in failed:
    print("FAILED", what, "::", why[:300])
