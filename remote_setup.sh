#!/usr/bin/env bash
set -euo pipefail

ts() {
  date '+[%Y-%m-%d %H:%M:%S]'
}

log() {
  echo "$(ts) $*"
}

log "Setting up conda environment"
source /home/classdmi/miniconda/etc/profile.d/conda.sh
conda activate hedging
export LD_LIBRARY_PATH=/home/classdmi/miniconda/envs/hedging/lib/python3.10/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}

log "Changing to project root"
cd ~/285J_PROJECT

log "Ensuring helper scripts are executable"
chmod +x launch_remaining_kappa005.sh run_eval500_kappa005.sh || true

log "Verifying kappa fix"
if python verify_kappa.py; then
  log "KAPPA VERIFY PASSED — proceeding to launch"
else
  log "KAPPA VERIFY FAILED — aborting"
  exit 1
fi

log "Checking GPU availability"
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

if (( ${#free_gpus[@]} < 1 )); then
  log "NO FREE GPUS — requeue manually later"
  exit 0
fi

if (( ${#free_gpus[@]} < 3 )); then
  log "WARNING: only ${#free_gpus[@]}/3 configs will launch now; use launch_remaining_kappa005.sh for the rest."
fi

log "Creating output directories"
mkdir -p checkpoints_kappa005 runs_kappa005 logs

declare -A gpu_config=(
  [6]="configs/lambda05_kappa005.yaml"
  [5]="configs/lambda00_kappa005.yaml"
  [4]="configs/lambda10_kappa005.yaml"
)
declare -A gpu_name=(
  [6]="lambda05"
  [5]="lambda00"
  [4]="lambda10"
)
declare -A gpu_log=(
  [6]="logs/train_lambda05_kappa005.log"
  [5]="logs/train_lambda00_kappa005.log"
  [4]="logs/train_lambda10_kappa005.log"
)

launched=0
for gpu in 6 5 4; do
  if ! printf '%s\n' "${free_gpus[@]}" | awk -v gpu="$gpu" '$1 == gpu {found=1} END {exit !found}'; then
    continue
  fi

  cfg="${gpu_config[$gpu]}"
  name="${gpu_name[$gpu]}"
  logfile="${gpu_log[$gpu]}"
  if [[ -s "$logfile" ]]; then
    log "Skipping ${name}; ${logfile} already exists and is non-empty"
    continue
  fi

  log "Launching ${name} on GPU ${gpu}: ${cfg}"
  CUDA_VISIBLE_DEVICES="$gpu" nohup python src/agents/train_multitask.py --config "$cfg" > "$logfile" 2>&1 &
  pid="$!"
  log "PID ${pid}"
  launched=$((launched + 1))
done

log "Launched ${launched} training run(s)."

remaining=0
for logfile in logs/train_lambda05_kappa005.log logs/train_lambda00_kappa005.log logs/train_lambda10_kappa005.log; do
  if [[ ! -s "$logfile" ]]; then
    remaining=$((remaining + 1))
  fi
done

if (( remaining > 0 )); then
  log "Writing waitlist script for ${remaining} remaining config(s): launch_remaining_kappa005.sh"
  cat > launch_remaining_kappa005.sh <<'WAITLIST'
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
WAITLIST
  chmod +x launch_remaining_kappa005.sh
fi

cat <<'EOF'
=== MONITORING ===
tail -f logs/train_lambda05_kappa005.log   # lambda=0.5 (GPU 6)
tail -f logs/train_lambda00_kappa005.log   # lambda=0.0 (GPU 5)
tail -f logs/train_lambda10_kappa005.log   # lambda=1.0 (GPU 4)

=== CHECK PROGRESS ===
ls -lh checkpoints_kappa005/

=== WHEN TRAINING FINISHES, RUN EVAL ===
bash run_eval500_kappa005.sh
EOF
