#!/bin/bash
#$ -cwd
#$ -j y
#$ -o logs/job_$JOB_ID.log
#$ -l h_rt=24:00:00
#$ -l h_data=16G
#$ -pe shared 4
#$ -l gpu,V100

# --- cuDNN fix (Hoffman2-specific) ---
CUDNN_PATH=$(find ~/.conda/envs/hedging \
    -name "libcudnn*.so*" -exec dirname {} \; 2>/dev/null | head -1)
export LD_LIBRARY_PATH="${CUDNN_PATH}:${LD_LIBRARY_PATH:-}"
unset LC_ALL
export LANG=C
# --- end cuDNN fix ---

set -euo pipefail

mkdir -p ~/285J_PROJECT/logs
. /u/local/Modules/default/init/modules.sh
module load conda/23.11.0
module load cuda/12.3
source activate hedging
test -n "${CONDA_PREFIX:-}" || { echo "CONDA_PREFIX not set - activation failed"; exit 1; }
python -c 'import sys; print("Python:", sys.executable, sys.version)'

cd ~/285J_PROJECT || exit 1
export PY_MINOR="$(python -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${CONDA_PREFIX}/lib/${PY_MINOR}/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH}"
python - <<'PY'
import sys
import torch

print("torch:", torch.__version__)
print("cuda_available:", torch.cuda.is_available())
print("cudnn:", torch.backends.cudnn.version())
if not torch.cuda.is_available():
    sys.exit("CUDA unavailable - aborting job")
PY
test -f configs/multitask_baseline.yaml || { echo "config not found"; exit 1; }
export LD_LIBRARY_PATH=/u/home/d/dmishra/.conda/envs/hedging/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
python src/agents/train_multitask.py --config configs/multitask_baseline.yaml
