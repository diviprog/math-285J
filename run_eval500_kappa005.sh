#!/bin/bash
#$ -N eval_kappa005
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
mkdir -p logs results

source /u/local/Modules/default/init/modules.sh 2>/dev/null || true
module load conda/23.11.0 2>/dev/null || true
source /u/home/d/dmishra/.conda/envs/hedging/etc/profile.d/conda.sh 2>/dev/null || true
source activate hedging
export LD_LIBRARY_PATH=/u/home/d/dmishra/.conda/envs/hedging/lib/python3.10/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=$SGE_GPU
export OMP_NUM_THREADS=4

latest_checkpoint() {
  local tag="$1"
  ls -t checkpoints_kappa005/multitask_lambda"${tag}"_*.pt 2>/dev/null | head -1 || true
}

run_eval() {
  local tag="$1"
  local outdir="$2"
  local logfile="$3"
  local ckpt
  ckpt="$(latest_checkpoint "$tag")"

  if [[ -z "$ckpt" ]]; then
    echo "[$(date)] WARNING: no checkpoint found for lambda${tag}; skipping"
    return 0
  fi

  echo "[$(date)] Evaluating lambda${tag}: $ckpt"
  python src/eval/evaluate_multitask.py \
    --checkpoint "$ckpt" \
    --n_episodes 500 \
    --output_dir "$outdir" \
    > "$logfile" 2>&1
}

run_eval "00" "results/eval500_kappa005_lambda00" "logs/eval500_lambda00_kappa005.log"
run_eval "05" "results/eval500_kappa005_lambda05" "logs/eval500_lambda05_kappa005.log"
run_eval "10" "results/eval500_kappa005_lambda10" "logs/eval500_lambda10_kappa005.log"

lambda00_ckpt="$(latest_checkpoint 00)"
if [[ -n "$lambda00_ckpt" ]]; then
  echo "[$(date)] Running baselines using $lambda00_ckpt"
  python baselines_jivr.py --num_episodes 500 \
    --checkpoint "$lambda00_ckpt" \
    --output results/baselines_kappa005/eval_summary.csv \
    > logs/baselines_kappa005.log 2>&1
else
  echo "[$(date)] WARNING: no lambda00 checkpoint found; skipping baselines"
fi

python - <<'EOF'
import pandas as pd, glob, os
dfs = []
for f in sorted(glob.glob("results/eval500_kappa005_*/eval_summary.csv")):
    df = pd.read_csv(f)
    df["source"] = os.path.basename(os.path.dirname(f))
    dfs.append(df)
if os.path.exists("results/baselines_kappa005/eval_summary.csv"):
    base = pd.read_csv("results/baselines_kappa005/eval_summary.csv")
    dfs.append(base)
if dfs:
    print(pd.concat(dfs, ignore_index=True).to_string(index=False))
EOF
