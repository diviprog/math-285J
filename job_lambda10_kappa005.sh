#!/bin/bash
#$ -N kappa005_lam10
#$ -cwd
#$ -o logs/$JOB_NAME.$JOB_ID.out
#$ -e logs/$JOB_NAME.$JOB_ID.err
#$ -q gpu_a100.q
#$ -l gpu,A100,h_data=32G,h_rt=24:00:00
#$ -pe shared 4

unset LC_ALL
export LANG=C
set -euo pipefail

cd /u/home/d/dmishra/285J_PROJECT
mkdir -p logs checkpoints_kappa005 runs_kappa005

source /u/local/Modules/default/init/modules.sh 2>/dev/null || true
module load conda/23.11.0 2>/dev/null || true
source /u/home/d/dmishra/.conda/envs/hedging/etc/profile.d/conda.sh 2>/dev/null || true
source activate hedging
export LD_LIBRARY_PATH=/u/home/d/dmishra/.conda/envs/hedging/lib/python3.10/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=$SGE_GPU
export OMP_NUM_THREADS=4

echo "[$(date)] Starting lambda=1.0 kappa=0.05 on GPU $SGE_GPU"
status=0
python src/agents/train_multitask.py --config configs/lambda10_kappa005.yaml || status=$?
echo "[$(date)] Done. Exit code: $status"
exit "$status"
