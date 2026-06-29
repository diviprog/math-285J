#!/usr/bin/env bash
# --- cuDNN fix (Hoffman2-specific) ---
CUDNN_PATH=$(find ~/.conda/envs/hedging \
    -name "libcudnn*.so*" -exec dirname {} \; 2>/dev/null | head -1)
export LD_LIBRARY_PATH="${CUDNN_PATH}:${LD_LIBRARY_PATH:-}"
unset LC_ALL
export LANG=C
# --- end cuDNN fix ---

set -euo pipefail

module load conda
conda create -n hedging python=3.10 -y
conda activate hedging
pip install -r requirements.txt
