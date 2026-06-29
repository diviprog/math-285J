#!/bin/bash
#$ -l gpu,RTX2080Ti,h_rt=4:00:00
#$ -l h_data=16G
#$ -pe shared 4
#$ -cwd
#$ -o logs/train.out
#$ -e logs/train.err

# --- cuDNN fix (Hoffman2-specific) ---
CUDNN_PATH=$(find ~/.conda/envs/hedging \
    -name "libcudnn*.so*" -exec dirname {} \; 2>/dev/null | head -1)
export LD_LIBRARY_PATH="${CUDNN_PATH}:${LD_LIBRARY_PATH:-}"
unset LC_ALL
export LANG=C
# --- end cuDNN fix ---

mkdir -p logs checkpoints
source /etc/profile.d/modules.sh
module load conda/23.11.0
source activate hedging
export OMP_NUM_THREADS=4
python src/agents/train_multitask.py --config configs/multitask_baseline.yaml
