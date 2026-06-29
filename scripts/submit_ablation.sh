#!/bin/bash
#$ -N multitask_ablation
#$ -l gpu,V100,h_rt=30:00:00
#$ -l h_data=32G
#$ -pe shared 4
#$ -cwd
#$ -o logs/ablation.out
#$ -e logs/ablation.err

set -euo pipefail

# --- locale fix ---
unset LC_ALL
export LANG=C

# --- activate env ---
source /etc/profile.d/modules.sh
module load conda/23.11.0
module load cuda/12.3
source activate hedging

# --- cuDNN fix ---
CUDNN_LIB=$(find "${CONDA_PREFIX}" -name "libcudnn*.so*" 2>/dev/null | head -1 | xargs dirname)
export LD_LIBRARY_PATH=${CUDNN_LIB}:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}

cd ~/285J_PROJECT
mkdir -p logs checkpoints

python - <<'PY'
import sys
import torch

print("Python:", sys.executable)
print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
print("cudnn:", torch.backends.cudnn.version())
if not torch.cuda.is_available():
    sys.exit("CUDA unavailable - aborting job")
PY

echo "=== lambda=0 ==="
python3 src/agents/train_multitask.py \
  --config configs/multitask_baseline.yaml \
  --steps 1000000

echo "=== lambda=0.5 ==="
python3 src/agents/train_multitask.py \
  --config configs/multitask_lambda05.yaml \
  --steps 1000000

echo "=== lambda=1.0 ==="
python3 src/agents/train_multitask.py \
  --config configs/multitask_lambda10.yaml \
  --steps 1000000

echo "All three configs done"
