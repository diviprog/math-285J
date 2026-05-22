# Research Overview

## Project Thesis

This project studies whether an agentic, multi-task reinforcement learning
pipeline can hedge an SPX options portfolio more effectively than classical
Greek-based hedging when implied volatility surfaces move, transaction costs
matter, and rebalancing happens only daily.

The proposal has moved beyond a single synthetic Heston hedger. The target
system is a three-agent pipeline:

- A Calibration Agent fits a Joint Implied Volatility and Return model to
  rolling OptionMetrics data.
- A Forecasting Agent predicts short-horizon movements in five implied
  volatility surface factors.
- A Hedging Agent uses a dual-head SAC-LSTM policy to rebalance the portfolio
  while sharing representation learning with the forecasting objective.

The core research claim is that jointly learning to forecast IV-surface factor
dynamics and hedge the option book should produce a more forward-looking policy
than an agent that only observes the current surface.

## Central Research Question

Does joint training of an IV-surface forecasting head with a transaction-cost
aware hedging policy reduce terminal hedging risk, especially CVaR, relative to
single-task RL and classical hedging baselines on held-out SPX OptionMetrics
data?

## Target Market Setting

- Underlying: SPX.
- Option universe: SPX vanilla European calls and puts from OptionMetrics.
- Evaluation data: 2020 through 2024, including the COVID volatility spike and
  the 2022 rate-hike regime.
- Calibration/training history: earlier OptionMetrics history, with the
  proposal using 2010 through 2019 for JIVR calibration and rolling six-month
  windows before each walk-forward evaluation period.
- Hedged book: multi-strike, multi-expiry short options portfolio.
- Hedge instruments:
  - SPX underlying exposure for delta hedging.
  - A liquid near-ATM option, approximately 45 days to maturity, for
    gamma/vega hedging.

## Method In One Page

1. Clean SPX OptionMetrics option chains and daily SPX closes.
2. Build daily implied volatility surface snapshots.
3. Fit a parametric IV surface and extract five JIVR factors
   `beta_t in R^5`.
4. Calibrate JIVR return and IV-factor dynamics on rolling historical windows.
5. Simulate joint paths of `S_t` and `beta_t`.
6. Price portfolio options from the reconstructed IV surface using
   Black-Scholes marks.
7. Train a dual-head SAC-LSTM:
   - hedge head outputs trades in the underlying and hedging option;
   - forecast head predicts `beta_{t+1:t+H}`.
8. Optimize a combined loss:
   `L = L_hedge + lambda * L_forecast`.
9. Evaluate walk-forward on real OptionMetrics marks from 2020 through 2024.
10. Compare against no hedge, BS delta, BS delta-gamma, no-transaction band,
    single-task SAC, and a François-style JIVR-conditioned RL baseline.

## Proposed Novelty

- Agentic decomposition into Calibration, Forecasting, and Hedging agents with
  explicit interfaces.
- Joint IV-surface forecasting and hedging through a shared SAC-LSTM encoder.
- Auxiliary forecasting loss over five IV-surface factors and horizons
  `H in {1, 5, 22}`.
- Two-dimensional action space covering both underlying trades and a liquid
  option hedge instrument.
- Ablation over `lambda in {0, 0.1, 0.5, 1.0, 2.0}` to isolate the effect of
  the auxiliary forecasting objective.
- Stress-period walk-forward evaluation on SPX OptionMetrics 2020 through 2024.

## Core Objects

| Object | Meaning |
| --- | --- |
| `S_t` | SPX underlying level at time `t` |
| `beta_t` | five-dimensional IV-surface factor vector |
| `Psi_t` | calibrated JIVR parameter set at time `t` |
| `M` | number of options in the held portfolio |
| `phi_m` | position size for option `m`; short positions are negative |
| `O_m` | price or mark of portfolio option `m` |
| `O_t^delta` | price of the hedging option |
| `h_t^S` | current underlying hedge position |
| `h_t^delta` | current hedging-option position |
| `a_t^S` | underlying trade selected by the policy |
| `a_t^delta` | hedging-option trade selected by the policy |
| `H` | IV-factor forecasting horizon |
| `lambda` | auxiliary forecasting-loss weight |

## Success Criteria

The strongest result is not a higher average P&L. The project should judge
success by the risk-cost frontier and by the incremental value of joint
forecasting:

- Lower CVaR95 than BS delta and single-task SAC at comparable turnover.
- Positive variance reduction ratio against BS delta.
- Better cost-efficiency frontier across transaction cost levels.
- Forecasting head improves MSE/QLIKE over simple factor-dynamics baselines.
- `lambda > 0` improves hedging metrics relative to `lambda = 0` without
  relying on one isolated volatility regime.
- Learned actions become less aggressive as transaction costs rise.

## Current Implementation Status

The repository currently contains a useful scaffold, not the final proposal
pipeline:

- Existing code implements a one-option synthetic Heston hedging environment.
- `data_loader.py` loads OptionMetrics-style option and spot CSVs and builds
  near-ATM IV-surface snapshots.
- `calibration.py` calibrates Heston parameters to market IV snapshots.
- `heston_env.py` accepts optional calibrated Heston parameters through
  `psi_override`.
- SAC training currently uses a feed-forward Stable-Baselines3 policy, not the
  proposed dual-head recurrent SAC-LSTM.

The next implementation phase should replace the Heston-centered research
path with the JIVR factor pipeline while keeping the Heston code as a sanity
check and fallback simulator.
