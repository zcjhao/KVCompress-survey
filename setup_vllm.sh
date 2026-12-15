#!/usr/bin/env bash
# Set up the vLLM environment (.venv-vllm) next to the kvpress one (.venv). Run from the project root:
#   bash setup_vllm.sh            # resolve the latest vLLM and write requirements-vllm.lock.txt (commit it)
#   bash setup_vllm.sh --locked   # install exactly the committed lock file
set -euo pipefail
cd "$(dirname "$0")"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv venv --python 3.12 .venv-vllm
source .venv-vllm/bin/activate

if [[ "${1:-}" == "--locked" ]]; then
  uv pip install -r requirements-vllm.lock.txt
else
  # --torch-backend=auto picks the torch wheel that matches the installed CUDA driver.
  uv pip install -r requirements-vllm.txt --torch-backend=auto
  uv pip freeze > requirements-vllm.lock.txt
  echo "Wrote requirements-vllm.lock.txt. Commit it with the results."
fi

python - <<'PY'
import torch, transformers, vllm
print("vllm", vllm.__version__, "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| transformers", transformers.__version__, "| GPU", torch.cuda.get_device_name(0))
PY
