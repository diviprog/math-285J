# Multi-Task Options Hedging

This repository contains research code for a multi-task SAC-LSTM options hedging agent that jointly learns SPX portfolio hedging and H-step-ahead implied-volatility surface factor forecasting. The project uses SPX OptionMetrics option-chain and security-price data, low-rank IV surface factors, and a hedging objective with transaction costs.

## Setup

Create a conda environment and install the Python dependencies:

```bash
conda create -n hedging python=3.10 -y
conda activate hedging
pip install -r requirements.txt
```

For development checks, also install:

```bash
pip install -r requirements-dev.txt
```

## Train

Run the baseline multi-task SAC-LSTM experiment:

```bash
python src/agents/train_multitask.py --config configs/multitask_baseline.yaml
```

## Evaluate

Evaluate a saved checkpoint:

```bash
python src/eval/evaluate_multitask.py --checkpoint checkpoints/...
```

## Data

Place raw CSV inputs in `data/`. The expected local files are:

- `data/linuuavjvzqvzeap.csv`: SPX OptionMetrics option-chain records.
- `data/ktt2jj0a8kliafsk.csv`: SPX security prices with daily closes.

Raw CSVs are ignored by git. Processed or derived artifacts should be written separately, such as to `outputs/`, `results/`, or a dedicated processed-data path, rather than modifying the raw files.
