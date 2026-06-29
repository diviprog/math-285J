#!/usr/bin/env bash
set -u

REMOTE="hoffman2"
REMOTE_ROOT="~/285J_PROJECT"

copy_one() {
  local src="$1"
  local dest="$2"
  local name
  name="$(basename "$src")"

  if scp "$src" "${REMOTE}:${dest}"; then
    echo "[OK] ${name}"
  else
    echo "[FAIL] ${name}"
    exit 1
  fi
}

copy_one "remote_verify_hoffman2.sh" "${REMOTE_ROOT}/remote_verify_hoffman2.sh"
copy_one "src/envs/portfolio_env.py" "${REMOTE_ROOT}/src/envs/portfolio_env.py"
copy_one "src/agents/train_multitask.py" "${REMOTE_ROOT}/src/agents/train_multitask.py"
copy_one "verify_kappa.py" "${REMOTE_ROOT}/verify_kappa.py"
copy_one "configs/lambda00_kappa005.yaml" "${REMOTE_ROOT}/configs/lambda00_kappa005.yaml"
copy_one "configs/lambda05_kappa005.yaml" "${REMOTE_ROOT}/configs/lambda05_kappa005.yaml"
copy_one "configs/lambda10_kappa005.yaml" "${REMOTE_ROOT}/configs/lambda10_kappa005.yaml"
copy_one "job_lambda00_kappa005.sh" "${REMOTE_ROOT}/job_lambda00_kappa005.sh"
copy_one "job_lambda05_kappa005.sh" "${REMOTE_ROOT}/job_lambda05_kappa005.sh"
copy_one "job_lambda10_kappa005.sh" "${REMOTE_ROOT}/job_lambda10_kappa005.sh"
copy_one "submit_kappa005.sh" "${REMOTE_ROOT}/submit_kappa005.sh"
copy_one "run_eval500_kappa005.sh" "${REMOTE_ROOT}/run_eval500_kappa005.sh"

echo "[OK] all transfers complete"
ssh "${REMOTE}" 'bash ~/285J_PROJECT/remote_verify_hoffman2.sh'
