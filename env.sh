# Usage: source env.sh   (bash) -- Psi0 model, datasets and Python environment, all inside this repository.
# The Step 2 campaign also runs the Psi0 server and the SIMPLE runner (SIMPLE leaves scratch files in its own data/ folder).
# Prepare them once with scripts/setup/psi0.sh and scripts/setup/simple.sh.
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PSI_HOME="$_root/.cache/psi0"          # checkpoints (cache/checkpoints) and demonstrations (data/simple)
export DATA_HOME="$PSI_HOME/data"
export HF_HOME="$_root/.cache/huggingface"    # Qwen3-VL config and processor
export PYTHONPATH="$_root/lib:$_root/.deps"        # .deps: matplotlib, see requirements.txt
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$_root/.venv-psi0/bin/activate"
unset _root
