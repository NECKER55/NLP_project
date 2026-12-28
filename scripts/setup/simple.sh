#!/usr/bin/env bash
# One-time bootstrap of the SIMPLE simulator in its own Python 3.10 environment (about 30 GB). Run scripts/setup/psi0.sh first.
# Needs git-lfs, uv and the system packages
#   sudo apt install git-lfs ffmpeg gstreamer1.0-libav libglu1-mesa cmake python3-dev
# Usage: scripts/setup/simple.sh        (TORCH_CUDA_ARCH_LIST defaults to 12.0, the RTX 50 series)
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SIMPLE_COMMIT=6d10628794d9c7de4596b4f2afb2c054a637c2bc
SIMPLE="$ROOT/materials/SIMPLE"
https=(-c url.https://github.com/.insteadOf=git@github.com:)

export GIT_LFS_SKIP_SMUDGE=1
[ -d "$SIMPLE" ] || git clone https://github.com/physical-superintelligence-lab/SIMPLE.git "$SIMPLE"
git -C "$SIMPLE" checkout --quiet "$SIMPLE_COMMIT"
git "${https[@]}" -C "$SIMPLE" submodule update --init --recursive
git -C "$SIMPLE" lfs pull
git -C "$SIMPLE/third_party/GR00T-WholeBodyControl" lfs pull

# CuRobo is compiled and torch 2.7 (cu128) accepts only a CUDA 12 toolkit. Without one in CUDA_HOME, the few components of
# 12.8.1 needed to compile are downloaded from NVIDIA into .cache/ (80 MB, no installer, no root) and removed after the build.
tools="$ROOT/.cache/build-tools"  # everything downloaded here is removed after the build
if ! "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" --version 2>/dev/null | grep -q 'release 12\.[89]'; then
    export CUDA_HOME="$tools/cuda-12.8"
    mkdir -p "$CUDA_HOME"
    while read -r component version sha256; do
        archive="$tools/$component.tar.xz"
        wget -nv -O "$archive" "https://developer.download.nvidia.com/compute/cuda/redist/$component/linux-x86_64/$component-linux-x86_64-$version-archive.tar.xz"
        echo "$sha256  $archive" | sha256sum -c -
        tar -xf "$archive" -C "$CUDA_HOME" --strip-components=1
    done <<'COMPONENTS'
cuda_nvcc 12.8.93 9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3
cuda_cudart 12.8.90 8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68
cuda_cccl 12.8.90 0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b
cuda_nvtx 12.8.90 7755524026d30e2c211d793392166517e379724d19eb9e8e352693f7d5fa0c95
cuda_profiler_api 12.8.90 f97b3779e909caa5edf56606432ec1dd3173a5d3d503ef39f367467dbdb006b7
COMPONENTS
    ln -sfn lib "$CUDA_HOME/lib64"
fi
# CUDA 12.8 cannot read the C++ headers of gcc 15 or later: in that case CuRobo is compiled with gcc 13.4 of conda-forge.
build_path=
if [ "$(gcc -dumpversion)" -gt 14 ]; then
    mkdir -p "$tools"
    wget -nv -O "$tools/micromamba.tar.bz2" https://micro.mamba.pm/api/micromamba/linux-64/2.3.3
    echo "e7274528ceb9c20d048a428d6c22d7e02e268f8ffb762c4c365422347c8b8ba2  $tools/micromamba.tar.bz2" | sha256sum -c -
    tar -xf "$tools/micromamba.tar.bz2" -C "$tools" bin/micromamba
    "$tools/bin/micromamba" create -y -q -r "$tools/mamba" -p "$tools/gcc" -c conda-forge gcc=13.4.0 gxx=13.4.0
    build_path="$tools/gcc/bin:"
fi
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

(
    cd "$SIMPLE"
    export PATH="$build_path$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
    [ -z "$build_path" ] || export CC="$tools/gcc/bin/gcc" CXX="$tools/gcc/bin/g++"
    UV_HTTP_TIMEOUT=300 uv sync --all-groups --index-strategy unsafe-best-match --python 3.10
    # without the cache: uv otherwise reuses stale metadata of CuRobo (version 0.0.0) and refuses the wheel it builds
    UV_CONSTRAINT="$ROOT/scripts/setup/simple-constraints.txt" UV_NO_CACHE=1 TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" bash scripts/install_curobo.sh
)

rm -rf "$tools"

source "$ROOT/env.sh"
python "$ROOT/scripts/setup/fetch_assets.py" "$ROOT/scripts/setup/simple_assets.tsv"
echo "SIMPLE ready"
