#!/bin/bash
set -euo pipefail

unset LC_ALL
export LANG=C

cd /u/home/d/dmishra/285J_PROJECT

mkdir -p logs checkpoints_kappa005 runs_kappa005
chmod +x job_lambda00_kappa005.sh job_lambda05_kappa005.sh job_lambda10_kappa005.sh submit_kappa005.sh run_eval500_kappa005.sh 2>/dev/null || true

source /u/local/Modules/default/init/modules.sh 2>/dev/null || true
module load conda/23.11.0 2>/dev/null || true
source /u/home/d/dmishra/.conda/envs/hedging/etc/profile.d/conda.sh 2>/dev/null || true
source activate hedging
export LD_LIBRARY_PATH=/u/home/d/dmishra/.conda/envs/hedging/lib/python3.10/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}

if python verify_kappa.py; then
  echo "KAPPA VERIFY PASSED"
else
  echo "KAPPA VERIFY FAILED — do not submit jobs"
  exit 1
fi

qdel 13554556 2>/dev/null && echo "Cancelled old job 13554556" || echo "Old job 13554556 not found (already done/cancelled)"

qstat -u dmishra
