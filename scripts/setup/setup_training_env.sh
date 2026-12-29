#!/usr/bin/env bash
set -euo pipefail
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This recipe targets the supplied Linux / NVIDIA CUDA 12.8 training environment."
  exit 1
fi
if [[ "${1:-}" == "--reset" && $# -eq 1 ]]; then
  python -m pip uninstall -y torch torchvision torchaudio triton torch-scatter pyg-lib pytorch-lightning lightning torchmetrics
  python -m pip cache purge
elif [[ $# -ne 0 ]]; then
  echo "Usage: bash scripts/setup/setup_training_env.sh [--reset]"
  exit 2
fi
python -m pip install --no-cache-dir \
  torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-cache-dir triton==3.4.0
python -m pip install --no-cache-dir --no-index --only-binary=:all: \
  torch-scatter==2.1.2+pt28cu128 \
  --find-links https://data.pyg.org/whl/torch-2.8.0+cu128.html
python -m pip install --no-cache-dir pytorch-lightning==2.4.0 torchmetrics
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python -m pip install -e "$REPO_ROOT"
python "$REPO_ROOT/scripts/setup/check_training_env.py"
