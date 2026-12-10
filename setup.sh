#!/usr/bin/env bash
# setup.sh — create the artisan3d conda environment and build everything the pipeline imports.
#
# Prerequisites: an NVIDIA GPU with a CUDA 12.8-capable driver (>=535), conda, git.
# Not done here: the model checkpoints (download_checkpoints.py), Blender 5.1, and the material
# exemplars (exemplars/material/download.sh, which needs Blender).
#
#   bash setup.sh            create the env and install everything
#   bash setup.sh --force    remove an existing env first
set -euo pipefail

ENV_NAME="${ENV_NAME:-artisan3d}"
PYTHON_VERSION="3.11"
CUDA_LABEL="cuda-12.8.0"
TORCH_WHL="https://download.pytorch.org/whl/cu126"
TORCH_VERSION="2.7.0"
TORCHVISION_VERSION="0.22.0"
TORCHAUDIO_VERSION="2.7.0"
SETUPTOOLS_VERSION="81.0.0"
PYTORCH3D_REV="75ebeeaea0908c5527e7b1e305fbc7681382db47"
NVDIFFRAST_REV="253ac4fcea7de5f396371124af597e6cc957bfae"
KAOLIN_REV="b01f8eb73193a812a68d6d9473d9c0d7289ad915"
GSPLAT_REV="2323de5905d5e90e035f792fe65bad0fedd413e7"
MOGE_REV="a8c37341bc0325ca99b9d57981cc3bb2bd3e255b"
UTILS3D_REV="3913c65d81e05e47b9f367250cf8c0f7462a0900"
CUMESH_REV="12289e1062f0603f2f0d0771b02e1395d247f26f"
FLASH_ATTN_WHL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.8.3+cu128torch2.7-cp311-cp311-linux_x86_64.whl"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
THIRD_PARTY="${SCRIPT_DIR}/third_party"
PATCHES="${THIRD_PARTY}/patches"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()    { echo -e "${GREEN}[setup]${NC} $*"; }
warn()    { echo -e "${YELLOW}[warn]${NC}  $*"; }
die()     { echo -e "${RED}[error]${NC} $*" >&2; exit 1; }

FORCE=0
for arg in "$@"; do [[ "$arg" == "--force" ]] && FORCE=1; done

command -v conda &>/dev/null || die "conda not found. Install Miniconda first."
command -v git   &>/dev/null || die "git not found."
command -v nvidia-smi &>/dev/null || warn "nvidia-smi not found — GPU may be unavailable."
export CONDA_REPODATA_USE_ZST=false

info "Fetching the third_party submodules..."
git -C "$SCRIPT_DIR" submodule update --init --recursive

info "Applying third_party/patches..."
if git -C "${THIRD_PARTY}/SegviGen" apply --check "${PATCHES}/SegviGen.patch" 2>/dev/null; then
    git -C "${THIRD_PARTY}/SegviGen" apply "${PATCHES}/SegviGen.patch"
elif ! git -C "${THIRD_PARTY}/SegviGen" apply --reverse --check "${PATCHES}/SegviGen.patch" 2>/dev/null; then
    die "third_party/patches/SegviGen.patch neither applies nor is already applied."
fi
mkdir -p "${THIRD_PARTY}/DPI/dpi"
cp "${PATCHES}/DPI/dpi/"*.py "${THIRD_PARTY}/DPI/dpi/"

if conda env list | grep -qE "^${ENV_NAME}\s"; then
    if [[ $FORCE -eq 1 ]]; then
        info "Removing existing '${ENV_NAME}' environment..."
        conda env remove -n "$ENV_NAME" -y
    else
        info "Environment '${ENV_NAME}' already exists. Pass --force to rebuild."
    fi
fi
if ! conda env list | grep -qE "^${ENV_NAME}\s"; then
    info "Creating conda environment '${ENV_NAME}' (Python ${PYTHON_VERSION})..."
    conda create -n "$ENV_NAME" python="$PYTHON_VERSION" -y
fi
CONDA_PREFIX=$(conda run -n "$ENV_NAME" python -c "import sys; print(sys.prefix)")
info "Conda prefix: ${CONDA_PREFIX}"

info "Installing CUDA toolkit ${CUDA_LABEL} into the env..."
conda install -n "$ENV_NAME" \
    -c "nvidia/label/${CUDA_LABEL}" \
    "nvidia/label/${CUDA_LABEL}::cuda-toolkit" \
    -y

export CUDA_HOME="$CONDA_PREFIX"
export CUDA_INCLUDE="$CUDA_HOME/include"
export CUDA_LIB="$CUDA_HOME/lib"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_LIB:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="$CUDA_LIB:${LIBRARY_PATH:-}"
export CPATH="$CUDA_INCLUDE:${CONDA_PREFIX}/include:${CPATH:-}"
export CFLAGS="-I${CUDA_HOME}/include"
export CXXFLAGS="-I${CUDA_HOME}/include"

if command -v gcc-12 &>/dev/null && command -v g++-12 &>/dev/null; then
    export CC="gcc-12" CXX="g++-12" CUDAHOSTCXX="g++-12"
    NVCC_FLAGS=""
    info "Using gcc-12 as CUDA host compiler."
else
    NVCC_FLAGS="--allow-unsupported-compiler"
    export CMAKE_CUDA_FLAGS="$NVCC_FLAGS"
    warn "gcc-12 not found — using --allow-unsupported-compiler."
fi
nvcc --version | head -1 || die "nvcc not found at ${CUDACXX}. Check the CUDA toolkit installation."

info "Persisting env vars in the env's config..."
conda env config vars set -n "$ENV_NAME" \
    CUDA_HOME="$CUDA_HOME" \
    CUDA_INCLUDE="$CUDA_INCLUDE" \
    CUDA_LIB="$CUDA_LIB" \
    CUDACXX="$CUDACXX" \
    LD_LIBRARY_PATH="$CUDA_LIB:$CUDA_HOME/lib64:\${LD_LIBRARY_PATH:-}" \
    LIBRARY_PATH="$CUDA_LIB:\${LIBRARY_PATH:-}" \
    CPATH="${CONDA_PREFIX}/include:\${CPATH:-}" \
    LIDRA_SKIP_INIT=1
[[ "$(conda run -n "$ENV_NAME" python -c "import sys; print(sys.prefix)")" == "$CONDA_PREFIX" ]] \
    || die "conda run does not reach the '${ENV_NAME}' environment."

pip_install() { conda run -n "$ENV_NAME" python -m pip install "$@"; }
build_install() {
    conda run -n "$ENV_NAME" \
        env CUDA_HOME="$CUDA_HOME" CUDACXX="$CUDACXX" PATH="$CUDA_HOME/bin:$PATH" \
            LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
            CC="${CC:-}" CXX="${CXX:-}" CUDAHOSTCXX="${CUDAHOSTCXX:-}" \
            NVCC_PREPEND_FLAGS="$NVCC_FLAGS" TORCH_NVCC_FLAGS="$NVCC_FLAGS" \
            FORCE_CUDA=1 \
        python -m pip install --no-build-isolation "$@"
}

info "Installing setuptools ${SETUPTOOLS_VERSION}..."
pip_install "setuptools==${SETUPTOOLS_VERSION}"

info "Installing PyTorch ${TORCH_VERSION}+cu126..."
pip_install "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
    "torchaudio==${TORCHAUDIO_VERSION}" --index-url "$TORCH_WHL"

info "Building nvdiffrast from source..."
build_install "git+https://github.com/NVlabs/nvdiffrast@${NVDIFFRAST_REV}"

info "Installing requirements.txt..."
pip_install -r "${SCRIPT_DIR}/requirements.txt" --extra-index-url "$TORCH_WHL"

info "Installing SAM 3 (editable from third_party/sam3)..."
pip_install -e "${THIRD_PARTY}/sam3"

info "Installing flash-attn 2.8.3 (pre-built wheel)..."
pip_install "$FLASH_ATTN_WHL" \
    || { warn "Pre-built flash-attn wheel failed — building from source (~15 min)..."; \
         MAX_JOBS=4 build_install flash-attn==2.8.3 --no-cache-dir; }

info "Building pytorch3d from source (pinned commit, ~10-20 min)..."
build_install "git+https://github.com/facebookresearch/pytorch3d.git@${PYTORCH3D_REV}"

info "Building kaolin from source (pinned commit)..."
conda run -n "$ENV_NAME" \
    env CUDA_HOME="$CUDA_HOME" CUDACXX="$CUDACXX" PATH="$CUDA_HOME/bin:$PATH" \
        FORCE_CUDA=1 IGNORE_TORCH_VER=1 \
        TORCH_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=1" \
        CXXFLAGS="-D_GLIBCXX_USE_CXX11_ABI=1" \
        CFLAGS="-D_GLIBCXX_USE_CXX11_ABI=1" \
    python -m pip install --no-build-isolation --no-cache-dir \
        "git+https://github.com/NVIDIAGameWorks/kaolin.git@${KAOLIN_REV}"

info "Building gsplat from source (pinned commit)..."
build_install "git+https://github.com/nerfstudio-project/gsplat.git@${GSPLAT_REV}"

info "Installing the SAM 3D runtime deps..."
pip_install \
    astor decord easydict einops-exts fvcore hydra-core==1.3.2 igraph lightning loguru \
    open3d pyvista polyscope point-cloud-utils pymeshfix pymeshlab pyrender \
    roma scikit-image seaborn smplx spconv-cu120 utils3d wandb xatlas \
    || warn "Some SAM 3D deps failed — check missing modules manually."
pip_install "git+https://github.com/microsoft/MoGe.git@${MOGE_REV}"

info "Installing SAM 3D (editable from third_party/sam-3d-objects)..."
conda run -n "$ENV_NAME" \
    env PIP_EXTRA_INDEX_URL="${TORCH_WHL}" \
    python -m pip install -e "${THIRD_PARTY}/sam-3d-objects[inference]" --no-deps
if [[ -x "${THIRD_PARTY}/sam-3d-objects/patching/hydra" ]]; then
    info "Applying the SAM 3D hydra patch..."
    conda run -n "$ENV_NAME" python "${THIRD_PARTY}/sam-3d-objects/patching/hydra"
fi

info "Building CuMesh from source (pinned commit)..."
build_install "git+https://github.com/JeffreyXiang/CuMesh.git@${CUMESH_REV}"

info "Installing the Trellis2 / SegviGen python deps..."
pip_install imageio imageio-ffmpeg tqdm easydict ninja tensorboard pandas lpips zstandard \
    kornia timm
pip_install "git+https://github.com/EasternJournalist/utils3d.git@${UTILS3D_REV}"

info "Building o-voxel (from third_party/TRELLIS.2)..."
EXT="$(mktemp -d)"
trap 'rm -rf "$EXT"' EXIT
cp -r "${THIRD_PARTY}/TRELLIS.2/o-voxel" "${EXT}/o-voxel"
build_install "${EXT}/o-voxel"

info "Building FlexGEMM (from third_party/FlexGEMM)..."
cp -r "${THIRD_PARTY}/FlexGEMM" "${EXT}/FlexGEMM"
build_install "${EXT}/FlexGEMM"

info "Checking the imports..."
conda run --no-capture-output -n "$ENV_NAME" python - <<'EOF'
import importlib
failed = []
for name in ("torch", "nvdiffrast.torch", "pytorch3d", "kaolin", "gsplat", "flash_attn", "sam3",
             "cumesh", "o_voxel", "flex_gemm", "mitsuba", "warp", "diffusers", "trimesh", "xatlas"):
    try:
        importlib.import_module(name)
    except Exception as e:
        failed.append(f"{name}: {type(e).__name__}: {e}")
import torch
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
print("\n".join(failed) if failed else "all imports OK")
raise SystemExit(1 if failed else 0)
EOF

info "Setup complete:  conda activate ${ENV_NAME}"
info "Still to do: python download_checkpoints.py, Blender 5.1 (BLENDER_BIN), and exemplars/material/download.sh."
