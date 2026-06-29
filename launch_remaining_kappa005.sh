#!/usr/bin/env bash
set -euo pipefail

cd ~/285J_PROJECT

source /home/classdmi/miniconda/etc/profile.d/conda.sh
conda activate hedging
export LD_LIBRARY_PATH=/home/classdmi/miniconda/envs/hedging/lib/python3.10/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}

ts() {
  date '+[%Y-%m-%d %H:%M:%S]'
}

log() {
  echo "$(ts) $*"
}

mkdir -p checkpoints_kappa005 runs_kappa005 logs

mapfile -t gpu_rows < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader)

is_gpu_free() {
  local gpu="$1"
  local row util
  row="$(printf '%s\n' "${gpu_rows[@]}" | awk -F, -v gpu="$gpu" '$1 + 0 == gpu {print $0}')"
  [[ -n "$row" ]] || return 1
  util="$(awk -F, '{gsub(/[^0-9]/, "", $3); print $3 + 0}' <<< "$row")"
  (( util < 20 ))
}

free_gpus=()
occupied_gpus=()
for gpu in 6 5 4; do
  if is_gpu_free "$gpu"; then
    free_gpus+=("$gpu")
  else
    occupied_gpus+=("$gpu")
  fi
done

log "Free GPUs: ${free_gpus[*]:-none}"
log "Occupied GPUs: ${occupied_gpus[*]:-none}"

if (( ${#free_gpus[@]} == 0 )); then
  log "NO FREE GPUS — requeue manually later"
  echo "Run this script again once GPUs free up: bash launch_remaining_kappa005.sh"
  exit 0
fi

remaining_names=()
remaining_configs=()
remaining_logs=()

for item in \
  "lambda05 configs/lambda05_kappa005.yaml logs/train_lambda05_kappa005.log" \
  "lambda00 configs/lambda00_kappa005.yaml logs/train_lambda00_kappa005.log" \
  "lambda10 configs/lambda10_kappa005.yaml logs/train_lambda10_kappa005.log"; do
  read -r name cfg logfile <<< "$item"
  if [[ -s "$logfile" ]]; then
    log "Skipping ${name}; ${logfile} already exists and is non-empty"
  else
    remaining_names+=("$name")
    remaining_configs+=("$cfg")
    remaining_logs+=("$logfile")
  fi
done

if (( ${#remaining_configs[@]} == 0 )); then
  log "No remaining configs to launch."
  echo "Run this script again once GPUs free up: bash launch_remaining_kappa005.sh"
  exit 0
fi

launched=0
for idx in "${!free_gpus[@]}"; do
  if (( idx >= ${#remaining_configs[@]} )); then
    break
  fi
  gpu="${free_gpus[$idx]}"
  name="${remaining_names[$idx]}"
  cfg="${remaining_configs[$idx]}"
  logfile="${remaining_logs[$idx]}"
  log "Launching ${name} on GPU ${gpu}: ${cfg}"
  CUDA_VISIBLE_DEVICES="$gpu" nohup python src/agents/train_multitask.py --config "$cfg" > "$logfile" 2>&1 &
  pid="$!"
  log "PID ${pid}"
  launched=$((launched + 1))
done

if (( launched < ${#remaining_configs[@]} )); then
  log "Only launched ${launched}/${#remaining_configs[@]} remaining configs."
fi

echo "Run this script again once GPUs free up: bash launch_remaining_kappa005.sh"
