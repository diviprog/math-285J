#!/bin/bash
#$ -cwd
#$ -j y
#$ -o logs/job_$JOB_ID.log
#$ -l h_rt=24:00:00
#$ -l h_data=16G
#$ -pe shared 4

# --- cuDNN fix (Hoffman2-specific) ---
CUDNN_PATH=$(find ~/.conda/envs/hedging \
    -name "libcudnn*.so*" -exec dirname {} \; 2>/dev/null | head -1)
export LD_LIBRARY_PATH="${CUDNN_PATH}:${LD_LIBRARY_PATH:-}"
unset LC_ALL
export LANG=C
# --- end cuDNN fix ---

. /u/local/Modules/default/init/modules.sh
module load conda/23.11.0

conda activate hedging

cd ~/285J_PROJECT
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); import src.envs.heston_env; print('env ok')"
