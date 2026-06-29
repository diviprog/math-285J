#!/bin/bash
#$ -N quick_results
#$ -q gpu_v100.q
#$ -l gpu=1,cuda=1
#$ -l h_rt=00:45:00
#$ -l h_data=16G
#$ -cwd
#$ -o logs/quick_results.log
#$ -j y

# --- cuDNN fix (Hoffman2-specific) ---
CUDNN_PATH=$(find ~/.conda/envs/hedging \
    -name "libcudnn*.so*" -exec dirname {} \; 2>/dev/null | head -1)
export LD_LIBRARY_PATH="${CUDNN_PATH}:${LD_LIBRARY_PATH:-}"
unset LC_ALL
export LANG=C
# --- end cuDNN fix ---

set -euo pipefail

mkdir -p logs checkpoints results/quick_lambda0 results/quick_lambda05 results/quick_lambda1

source /u/local/Modules/default/init/modules.sh 2>/dev/null || true
module load conda/23.11.0 2>/dev/null || true
source activate hedging

export OMP_NUM_THREADS=4

python src/agents/train_multitask.py --config configs/quick_lambda0.yaml
python src/agents/train_multitask.py --config configs/quick_lambda05.yaml
python src/agents/train_multitask.py --config configs/quick_lambda1.yaml

python src/eval/evaluate_multitask.py --checkpoint checkpoints/multitask_lambda00_H5_step15000.pt --n_episodes 200 --output_dir results/quick_lambda0
python src/eval/evaluate_multitask.py --checkpoint checkpoints/multitask_lambda05_H5_step15000.pt --n_episodes 200 --output_dir results/quick_lambda05
python src/eval/evaluate_multitask.py --checkpoint checkpoints/multitask_lambda10_H5_step15000.pt --n_episodes 200 --output_dir results/quick_lambda1
