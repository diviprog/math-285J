#!/usr/bin/env bash
set -euo pipefail

source /home/classdmi/miniconda/etc/profile.d/conda.sh
conda activate hedging

export LD_LIBRARY_PATH="/home/classdmi/miniconda/envs/hedging/lib/python3.10/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"

mkdir -p checkpoints_kappa005 runs_kappa005 logs

gpu_candidates=(4 5 6)
job_names=(lambda00 lambda05 lambda10)
configs=(
  configs/lambda00_kappa005.yaml
  configs/lambda05_kappa005.yaml
  configs/lambda10_kappa005.yaml
)
logs=(
  logs/train_lambda00_kappa005.log
  logs/train_lambda05_kappa005.log
  logs/train_lambda10_kappa005.log
)

mapfile -t gpu_rows < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits)

free_gpus=()
for gpu in "${gpu_candidates[@]}"; do
  row="$(printf '%s\n' "${gpu_rows[@]}" | awk -F, -v gpu="$gpu" '$1 + 0 == gpu {print $0}')"
  if [[ -z "$row" ]]; then
    echo "GPU ${gpu}: not found, skipping"
    continue
  fi
  memory_used="$(awk -F, '{gsub(/ /, "", $2); print $2}' <<< "$row")"
  utilization="$(awk -F, '{gsub(/ /, "", $3); print $3}' <<< "$row")"
  if (( memory_used < 100 && utilization < 5 )); then
    free_gpus+=("$gpu")
    echo "GPU ${gpu}: free (${memory_used} MiB, ${utilization}% util)"
  else
    echo "GPU ${gpu}: occupied (${memory_used} MiB, ${utilization}% util), skipping"
  fi
done

if (( ${#free_gpus[@]} == 0 )); then
  echo "No free GPUs among 4/5/6. No jobs launched."
  exit 0
fi

pids=()
launched=0
for idx in "${!free_gpus[@]}"; do
  if (( idx >= ${#configs[@]} )); then
    break
  fi
  gpu="${free_gpus[$idx]}"
  name="${job_names[$idx]}"
  cfg="${configs[$idx]}"
  log="${logs[$idx]}"
  echo "Launching ${name} on GPU ${gpu}: ${cfg}"
  CUDA_VISIBLE_DEVICES="$gpu" nohup python -u src/agents/train_multitask.py --config "$cfg" > "$log" 2>&1 &
  pids+=("$!")
  launched=$((launched + 1))
done

echo "Launched ${launched} job(s). PIDs: ${pids[*]}"
echo "Monitor with:"
for idx in "${!logs[@]}"; do
  if (( idx < launched )); then
    echo "  tail -f ${logs[$idx]}"
  fi
done
