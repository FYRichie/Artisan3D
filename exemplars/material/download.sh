#!/bin/bash
# Fetch the texture agent's procedural material exemplars into exemplars/material/ and build the
# Infinigen 2 materials file. Nothing is installed: the conversion runs in Blender's own Python.
#
#   exemplars/material/download.sh [blender binary]      (default ~/blender-5.1.0-linux-x64/blender)
#
# Writes (all ignored by git):
#   materials.blend      Blender Studio's Essentials online materials, 36 node-graph materials (CC0)
#   infinigen2/          Infinigen 2's shader code, src/infinigen2/shaders + LICENSE (BSD-3)
#   procfunc/            procfunc's source + LICENSE.md (BSD-3), the library those shaders are written in
#   infinigen2.blend     the 72 Infinigen 2 presets as Blender materials (convert_infinigen2.py)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BLENDER="${1:-$HOME/blender-5.1.0-linux-x64/blender}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

BLEND_URL=https://projects.blender.org/blender/blender-assets/media/branch/main/work/online/materials/materials.blend
BLEND_SHA=3ddd7b458053fb4f875d8603a6823dfc60f06b82454b0de67a14160beb5ee0e8
INFINIGEN_REV=224598d4a2ff95b4fc928e72c222598b7122c698
PROCFUNC_REV=80e9c1a2425888aec1cfa99dd84ee350790a5738

echo "== materials.blend"
if [ ! -f "$HERE/materials.blend" ]; then
  curl -fL -o "$TMP/materials.blend" "$BLEND_URL"
  mv "$TMP/materials.blend" "$HERE/materials.blend"
fi
echo "$BLEND_SHA  $HERE/materials.blend" | sha256sum -c - \
  || echo "   (the file on Blender's main branch changed since $BLEND_SHA was recorded; it still loads)"

echo "== Infinigen 2 shaders @ $INFINIGEN_REV"
git clone -q --filter=blob:none --sparse https://github.com/princeton-vl/infinigen.git "$TMP/infinigen"
git -C "$TMP/infinigen" sparse-checkout set --no-cone /src/infinigen2/shaders/ /LICENSE
git -C "$TMP/infinigen" checkout -q "$INFINIGEN_REV"
rm -rf "$HERE/infinigen2" && mkdir -p "$HERE/infinigen2"
cp -r "$TMP/infinigen/src/infinigen2/shaders" "$TMP/infinigen/LICENSE" "$HERE/infinigen2/"
echo "princeton-vl/infinigen @ $INFINIGEN_REV, src/infinigen2/shaders, BSD 3-Clause (LICENSE)" > "$HERE/infinigen2/SOURCE.txt"

echo "== procfunc @ $PROCFUNC_REV"
git clone -q https://github.com/princeton-vl/procfunc.git "$TMP/procfunc"
git -C "$TMP/procfunc" checkout -q "$PROCFUNC_REV"
rm -rf "$HERE/procfunc" && mkdir -p "$HERE/procfunc"
cp -r "$TMP/procfunc/src" "$TMP/procfunc/LICENSE.md" "$HERE/procfunc/"
echo "princeton-vl/procfunc @ $PROCFUNC_REV, BSD 3-Clause (LICENSE.md)" > "$HERE/procfunc/SOURCE.txt"

echo "== infinigen2.blend"
"$BLENDER" -b --factory-startup --python "$HERE/convert_infinigen2.py" | grep -E "^(SAVED|FAILED)"
