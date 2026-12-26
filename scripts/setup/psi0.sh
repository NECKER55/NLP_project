#!/usr/bin/env bash
# One-time bootstrap of Psi0: source code, Python 3.11 environment, checkpoints of the ten tasks, base models,
# demonstrations and evaluation sets. About 8 GB of packages and 70 GB of models and data; needs git and uv.
# Usage: scripts/setup/psi0.sh
# Adapted from scripts/psi0/setup_psi0.sh of VLA-harness (talos-robotics-ai).
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PSI0_COMMIT=2830f9367fc12ca49d9b4df4348726daae9db15d
VENV="$ROOT/.venv-psi0"

# 1. source code, without the large files
export GIT_LFS_SKIP_SMUDGE=1
mkdir -p "$ROOT/materials"
[ -d "$ROOT/materials/Psi0" ] || git clone https://github.com/physical-superintelligence-lab/Psi0.git "$ROOT/materials/Psi0"
git -C "$ROOT/materials/Psi0" checkout --quiet "$PSI0_COMMIT"

# 2. environment, with the exact versions the results were obtained with (torch comes from the cu128 index)
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.11
UV_HTTP_TIMEOUT=300 uv pip install -p "$VENV/bin/python" --no-deps -r "$ROOT/scripts/setup/requirements-psi0.lock" \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install -p "$VENV/bin/python" --no-deps -e "$ROOT/materials/Psi0"

# 3. checkpoints and data
source "$ROOT/env.sh"
python "$ROOT/scripts/setup/fetch_assets.py" "$ROOT/scripts/setup/psi0_assets.tsv"
python -c "import torch; print('Psi0 environment ready, GPU:', torch.cuda.get_device_name(0))"
