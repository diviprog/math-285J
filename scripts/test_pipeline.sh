#!/bin/bash
#$ -cwd
#$ -j y
#$ -o logs/job_$JOB_ID.log
#$ -l h_rt=00:15:00
#$ -l h_data=16G
#$ -pe shared 4
#$ -l gpu,V100

# --- cuDNN fix (Hoffman2-specific) ---
CUDNN_PATH=$(find ~/.conda/envs/hedging \
    -name "libcudnn*.so*" -exec dirname {} \; 2>/dev/null | head -1)
export LD_LIBRARY_PATH="${CUDNN_PATH}:${LD_LIBRARY_PATH:-}"
unset LC_ALL
export LANG=C
# --- end cuDNN fix ---

set -uo pipefail

mkdir -p ~/285J_PROJECT/logs
. /u/local/Modules/default/init/modules.sh
module load conda/23.11.0
module load cuda/12.3
source activate hedging || true

cd ~/285J_PROJECT || exit 1
python - <<'PY'
import importlib
import sys
import traceback
from pathlib import Path

failures = []


def check(name, func):
    try:
        result = func()
        if result is None:
            print(f"{name}: PASS")
        else:
            print(f"{name}: PASS - {result}")
    except Exception as exc:
        failures.append(name)
        print(f"{name}: FAIL - {exc}")
        traceback.print_exc()


def import_package(module_name):
    module = importlib.import_module(module_name)
    return getattr(module, "__version__", "imported")


check("python", lambda: f"{sys.executable} {sys.version}")
check("CONDA_PREFIX", lambda: __import__("os").environ.get("CONDA_PREFIX") or (_ for _ in ()).throw(RuntimeError("not set")))

for module_name in ["torch", "numpy", "scipy", "yaml", "stable_baselines3", "gymnasium"]:
    check(f"import {module_name}", lambda module_name=module_name: import_package(module_name))

check("import tensorboard SummaryWriter", lambda: __import__("torch.utils.tensorboard", fromlist=["SummaryWriter"]).SummaryWriter)


def torch_diagnostics():
    import torch

    return (
        f"torch.__version__={torch.__version__}, "
        f"cuda_available={torch.cuda.is_available()}, "
        f"cudnn={torch.backends.cudnn.version()}"
    )


check("torch diagnostics", torch_diagnostics)

for module_name in ["src.envs.jivr_env", "src.agents.train_multitask"]:
    check(f"import local {module_name}", lambda module_name=module_name: import_package(module_name))


def env_reset():
    from src.envs.jivr_env import JIVREnv

    env = JIVREnv()
    reset_result = env.reset()
    if isinstance(reset_result, tuple):
        obs, _ = reset_result
    else:
        obs = reset_result
    return f"env reset: OK, obs shape: {obs.shape}"


check("JIVREnv reset", env_reset)


def load_config():
    import yaml

    path = Path("configs/multitask_baseline.yaml")
    with path.open("r") as f:
        cfg = yaml.safe_load(f)
    return cfg


check("load config configs/multitask_baseline.yaml", load_config)

if failures:
    print("PIPELINE CHECK FAILED:", ", ".join(failures))
    sys.exit(1)

print("PIPELINE CHECK COMPLETE")
PY
