# Implementation Summary

## Overview

The repository currently contains a preliminary options-hedging scaffold. It
can train and evaluate a Stable-Baselines3 SAC agent on a synthetic one-option
Heston environment, and it now includes early utilities for loading
OptionMetrics-style SPX data and calibrating Heston parameters to IV snapshots.
It also includes a proposal-shaped dry-run path that extracts IV-surface
factors from real OptionMetrics data, calibrates fallback JIVR-style factor
dynamics, simulates a joint spot/factor path, and runs a two-instrument
portfolio hedging environment.

The new project proposal changes the final target substantially. The intended
research pipeline is no longer a fixed-parameter or calibrated-Heston-only
hedger. The target is an agentic multi-task system:

```text
Calibration Agent -> Forecasting Agent -> Hedging Agent
```

The final system should use JIVR implied-volatility-surface factors, train a
dual-head SAC-LSTM with an auxiliary IV-factor forecasting loss, and evaluate
on real SPX OptionMetrics walk-forward windows.

## Current Code Status

### `data_loader.py`

Current role:

- Loads OptionMetrics-style option CSVs.
- Parses dates.
- Divides `strike_price` by 1000.
- Computes mid prices and DTE.
- Drops missing IV and non-positive DTE.
- Loads SPX spot closes as a date-indexed series.
- Builds near-ATM IV-surface snapshots.
- Concatenates six-month calibration windows.

Status relative to new proposal:

- Useful as the first data-ingestion layer.
- Still needs stricter quote filters, option-ID tracking, regime labels, and
  integration with IV-factor extraction.

### `calibration.py`

Current role:

- Calibrates Heston parameters
  `psi = (kappa, theta, sigma_v, rho, v0)` to market IV snapshots.
- Uses Nelder-Mead with random restarts.
- Reuses the Heston pricing path from `heston_env.py`.

Status relative to new proposal:

- Transitional and useful for sanity checks.
- Not the final calibration agent.
- Must eventually be complemented or replaced by JIVR surface factor
  extraction and JIVR dynamics calibration.

### `iv_surface.py`

Current role:

- Fits a five-factor low-rank IV-surface representation to daily
  OptionMetrics snapshots.
- Provides chunked extraction from the large raw options CSV.
- Reconstructs implied volatility from fitted factors.

Status relative to new proposal:

- This is the first implementation of the proposal's `beta_t` layer.
- The current basis is a documented fallback, not a full published JIVR
  surface specification.

### `jivr.py`

Current role:

- Calibrates a VAR(1)-style fallback model for joint SPX returns and
  IV-surface factors.
- Simulates joint `S_t` and `beta_t` paths.

Status relative to new proposal:

- Provides the proposal-shaped calibration/simulation interface.
- Needs replacement with full JIVR quasi-likelihood calibration if time allows.

### `portfolio_env.py`

Current role:

- Implements a multi-option short SPX book.
- Supports a two-dimensional action:
  `(underlying_trade, hedge_option_trade)`.
- Marks options from reconstructed IV and Black-Scholes prices.
- Tracks P&L, costs, underlying turnover, and option turnover.

Status relative to new proposal:

- This is the first two-instrument environment scaffold.
- It still needs full accounting tests, real OptionMetrics mark-to-market
  evaluation, and integration with a learned dual-head SAC-LSTM.

### `demo_pipeline.py`

Current role:

- Runs a supervisor-friendly dry run:
  real CSV slice -> IV factors -> fallback JIVR calibration -> simulated path
  -> portfolio environment.
- Writes outputs to `outputs/dry_run/`.

Status relative to new proposal:

- Useful proof that the new pipeline shape is connected.
- Not a trained research result.

### `heston_env.py`

Current role:

- Implements one short ATM call hedged by the underlying.
- Simulates Heston paths with Euler-Maruyama and full-truncation variance.
- Prices the option through semi-analytic Heston Fourier inversion.
- Computes Black-Scholes Greeks from Heston-implied volatility.
- Exposes an 8-dimensional observation and scalar continuous action.
- Accepts optional `psi_override` calibrated Heston parameters.

Status relative to new proposal:

- Good accounting and smoke-test scaffold.
- Does not yet support a multi-option book.
- Does not yet support the two-dimensional action
  `(underlying_trade, hedge_option_trade)`.
- Does not include JIVR factors `beta_t` or forecasting targets.

### `agents.py`

Current role:

- Wraps `HestonHedgingEnv` in Stable-Baselines3 SAC.
- Uses `MlpPolicy`.
- Saves and loads SAC checkpoints.

Status relative to new proposal:

- Preliminary training wrapper only.
- The final proposal requires a custom or extended recurrent SAC with:
  - shared LSTM encoder;
  - hedge actor head;
  - twin critics;
  - auxiliary IV-factor forecast head;
  - sequence-aware replay buffer.

### `baselines.py`

Current role:

- Runs synthetic held-out Heston episodes.
- Implements no hedge and BS delta.

Status relative to new proposal:

- Needs to expand to real walk-forward windows.
- Needs BS delta-gamma, fixed-band/NTB, François-style JIVR RL, and
  `lambda = 0` ablation baselines.

### `evaluate.py`

Current role:

- Loads trained SAC checkpoints.
- Evaluates SAC against current synthetic baselines.
- Computes VRR, CVaR95, mean P&L, standard deviation, and turnover.
- Saves cumulative P&L plots.
- Forces Matplotlib's `Agg` backend for headless/Hoffman compatibility.

Status relative to new proposal:

- Metrics are directionally useful.
- Needs real-data walk-forward evaluation, forecasting metrics, regime
  stratification, two-instrument turnover, and cost-efficiency frontiers.

### `train.py`

Current role:

- End-to-end entry point for the preliminary synthetic Heston pipeline.

Status relative to new proposal:

- Useful smoke-test command.
- Not the final experiment entry point.
- Future commands should likely separate calibration, simulation, training,
  backtesting, and analysis.

## Current Implemented Flow

```text
Synthetic Heston path simulation
    -> Heston option pricing
    -> one-option Gymnasium hedging environment
    -> feed-forward SAC training
    -> held-out synthetic SAC evaluation
    -> BS delta and no-hedge baselines
    -> metrics table and cumulative P&L plot
```

The implemented proposal-shaped dry-run flow is:

```text
Raw OptionMetrics SPX slice
    -> daily IV surface fitting
    -> beta_t factor history
    -> fallback JIVR dynamics
    -> simulated S_t and beta_t path
    -> multi-option, two-action portfolio environment
    -> heuristic delta hedge summary
```

## Target Proposal Flow

```text
Raw OptionMetrics SPX chains and SPX closes
    -> cleaned option and spot tables
    -> daily IV surface fitting
    -> five-factor beta_t extraction
    -> rolling JIVR calibration Psi_t
    -> joint S_t and beta_t simulation
    -> multi-option portfolio marks and Greeks
    -> Gymnasium portfolio hedging environment
    -> dual-head SAC-LSTM training
    -> walk-forward real-data backtest
    -> hedging metrics, forecasting metrics, and ablations
```

## Verification Performed

Local venv:

- Created `.venv`.
- Installed:
  `pandas`, `numpy`, `scipy`, `matplotlib`, `gymnasium`,
  `stable-baselines3[extra]`, and `torch`.

Dry runs completed:

- Imported all required dependencies.
- Loaded a small dry-run slice from the real OptionMetrics-style option and
  spot CSVs.
- Ran `load_options`, `load_spot`, `get_iv_surface`, and
  `get_calibration_window`.
- Ran Heston calibration on a small real-surface sample.
- Instantiated `HestonHedgingEnv` with calibrated `psi_override`.
- Ran a tiny synthetic training/evaluation smoke test:

```bash
MPLCONFIGDIR=.mplconfig .venv/bin/python train.py \
  --steps 5 \
  --eval-episodes 2 \
  --checkpoint /private/tmp/sac_heston_dry2 \
  --plot /private/tmp/results_dry2.png
```

- Ran the proposal-shaped dry run:

```bash
MPLCONFIGDIR=.mplconfig .venv/bin/python demo_pipeline.py \
  --max-dates 30 \
  --steps 20 \
  --output-dir outputs/dry_run
```

## Hoffman2 Notes

`setup.sh` currently installs the dependencies required by the scaffold,
including `pandas`.

For the final proposal, Hoffman jobs will likely need to be split into
separate stages:

1. Surface fitting and `beta_t` extraction.
2. Rolling JIVR calibration.
3. Simulation corpus generation.
4. Dual-head SAC-LSTM training.
5. Walk-forward backtesting.
6. Analysis and figure generation.

The current `job.sh` should be treated as a smoke-test job for the preliminary
Heston scaffold, not the final experiment job.

## Immediate Next Implementation Targets

The data and factor layer now has a working scaffold. The next code changes
should harden it and then move into the learning architecture:

1. Choose the final IV-surface parameterization.
2. Add accounting unit tests for `portfolio_env.py`.
3. Define the fixed SPX option book and hedging option selection rule.
4. Add real OptionMetrics mark-to-market evaluation.
5. Replace fallback VAR dynamics with full JIVR calibration if feasible.
6. Implement the dual-head SAC-LSTM and sequence replay buffer.
