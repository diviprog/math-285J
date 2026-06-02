# Agentic IV-Surface Hedging

This repository contains a research scaffold for transaction-cost-aware SPX option hedging with reinforcement learning and implied-volatility-surface factors.

The current codebase supports two connected tracks:

- a synthetic Heston hedging baseline with Stable-Baselines3 SAC;
- a proposal-shaped JIVR-style dry run that extracts low-rank IV-surface factors from OptionMetrics-style CSVs, simulates joint spot/factor paths, and runs a two-instrument portfolio hedging environment.

The implementation is intentionally marked as a scaffold: the final research target is a walk-forward SPX OptionMetrics study with a calibration agent, forecasting agent, and recurrent hedging agent.

## Repository Layout

| Path | Purpose |
| --- | --- |
| `heston_env.py` | Synthetic one-option Heston hedging environment and pricing helpers. |
| `agents.py` | Stable-Baselines3 SAC training/load helpers. |
| `baselines.py` | No-hedge and Black-Scholes delta baselines. |
| `evaluate.py` | Held-out synthetic evaluation and P&L plot generation. |
| `iv_surface.py` | Five-factor IV-surface fitting and reconstruction utilities. |
| `jivr.py` | Lightweight VAR(1)-style fallback dynamics for spot returns and IV factors. |
| `portfolio_env.py` | Multi-option portfolio environment with underlying and option hedge actions. |
| `train_multitask.py` | Dual-head SAC-LSTM training entry point wired to `portfolio_env.py`. |
| `demo_pipeline.py` | End-to-end dry run from OptionMetrics-style data to hedging summary. |
| `docs/` | Research design, data assumptions, implementation roadmap, and Hoffman2 notes. |
| `paper/` | Overleaf paper source. |

## Setup

Python 3.10 is recommended.

## Submitting on Hoffman2

Before the first `qsub`, run this on the login node:

```bash
mkdir -p ~/285J_PROJECT/logs
```

Use `source activate hedging`, not `conda activate hedging`, in all job scripts.

The `LD_LIBRARY_PATH` cuDNN path is set dynamically from the active Python version. Do not hardcode `python3.11`.

If the job exits with no log output, it means the `logs/` directory did not exist at submit time.

If the job exits within 30 seconds, check the log for `CUDA unavailable` or `CONDA_PREFIX not set`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For development checks:

```bash
pip install -r requirements-dev.txt
pytest
```

## Data

Raw OptionMetrics/SPX CSVs are not committed. Place local files in `data/`:

- `data/linuuavjvzqvzeap.csv` for option chains;
- `data/ktt2jj0a8kliafsk.csv` for SPX spot closes.

The default filenames match the local dry-run scripts. See `data/README.md` and `docs/data_and_assumptions.md` for expected columns and caveats.

## Common Commands

Run the synthetic Heston training/evaluation loop:

```bash
python train.py --fast --eval-episodes 100
```

Run the real-data-shaped dry run:

```bash
python demo_pipeline.py --max-dates 30 --steps 20
```

Run a short multi-task portfolio-hedging smoke train:

```bash
python train_multitask.py --config configs/multitask_baseline.yaml --steps 200
```

Run a short smoke test suite:

```bash
pytest
```

Sync the nested paper source to Overleaf:

```bash
./scripts/sync_overleaf.sh
```

The script copies only `paper/` into the Overleaf remote's paper-root branch.

## Current Status

This is not yet the final walk-forward OptionMetrics experiment. The present code proves out the major interfaces, documents the research plan, and provides reproducible smoke tests for pricing, factor extraction, fallback dynamics, portfolio-environment accounting, and the two-action multi-task training entry point.
