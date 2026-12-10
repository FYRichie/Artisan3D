#!/bin/bash
# Starts a reconstruction run: prepares its input, then opens Claude Code with the Artisan3D plugin
# under the read allow-list (artisan3d/tools/shared/sandbox.py --reads).
#
#   conda activate artisan3d
#   ./claude_run.sh [config.yaml] [claude args...]
#
# Every setting comes from the config file (default: config.yaml beside this script). The run is
# its `output_dir`; starting again with the same file continues that run (add --resume to pick up
# its conversation). In the session, type /artisan3d:reconstruct.

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
CONFIG="$REPO/config.yaml"
case "${1:-}" in *.yaml|*.yml) CONFIG="$(readlink -f "$1")"; shift ;; esac
[ -f "$CONFIG" ] || { echo "claude_run.sh: no config file at $CONFIG" >&2; exit 2; }
[ -n "${CONDA_PREFIX:-}" ] || { echo "claude_run.sh: activate the artisan3d conda env first" >&2; exit 1; }
command -v claude >/dev/null || { echo "claude_run.sh: the claude CLI is not on PATH" >&2; exit 1; }

cd "$REPO" || exit 1
exports="$(python artisan3d/config.py "$CONFIG")" || exit 2
eval "$exports"
settings="$(python artisan3d/config.py --settings "$CONFIG")" || exit 2

export PYTHONPATH="$REPO"
export MALLOC_ARENA_MAX=4 OMP_NUM_THREADS=8
export CUDA_HOME="$CONDA_PREFIX"
if [ -x "$CUDA_HOME/bin/x86_64-conda-linux-gnu-gcc" ]; then
  export CC="$CUDA_HOME/bin/x86_64-conda-linux-gnu-gcc" CXX="$CUDA_HOME/bin/x86_64-conda-linux-gnu-g++"
fi
export CLAUDE_CODE_DISABLE_CLAUDE_MDS=1 CLAUDE_CODE_DISABLE_AUTO_MEMORY=1

python artisan3d/prepare_run.py "$CONFIG" >&2 || exit 1

bin="$(readlink -f "$(command -v claude)")"
export ARTISAN3D_SANDBOX_READABLE="$(dirname "$bin")"
export ARTISAN3D_SANDBOX_HIDDEN="$CONFIG"
export ARTISAN3D_CLAUDE="${bin@Q}"
exec python artisan3d/tools/shared/sandbox.py --reads -- \
  claude "$@" --setting-sources user \
  --plugin-dir "$REPO/artisan3d" --settings "$settings"
