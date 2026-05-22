# Experiment Design

## Main Hypothesis

A dual-head SAC-LSTM hedger trained jointly on hedging rewards and
IV-surface-factor forecasting targets will achieve lower CVaR95 and a better
risk-turnover frontier than classical hedges and single-task RL baselines.

The key causal test is not simply "RL versus Black-Scholes." It is:

```text
lambda > 0 joint forecasting + hedging
vs.
lambda = 0 same architecture, hedging only
```

## Experimental Units

An experimental unit is one walk-forward hedging episode:

- Evaluation start date.
- Initial SPX option book.
- Hedging option selected for gamma/vega exposure.
- Daily SPX and OptionMetrics path over the window.
- JIVR calibration date and lookback window.
- Transaction cost setting.
- Policy used to rebalance.
- Terminal P&L, path P&L, turnover, costs, and forecast errors.

## Policies To Compare

| Policy | Purpose |
| --- | --- |
| No hedge | Raw short-option-book risk |
| BS delta | Classical daily underlying hedge |
| BS delta-gamma | Classical hedge with an additional liquid option |
| Fixed-band / NTB | Cost-aware structural baseline |
| François-style JIVR RL | RL baseline using current IV factors but no joint forecasting |
| Dual-head SAC-LSTM, `lambda = 0` | Architecture-controlled single-task ablation |
| Dual-head SAC-LSTM, `lambda > 0` | Proposed multi-task method |

## Transaction Cost Grid

Underlying cost levels:

```text
c_S in {0, 0.5, 1, 2, 5} bps
```

Hedging option cost levels:

```text
c_delta in {30, 60, 95} bps
```

All policies must be evaluated under the same cost assumptions.

## Auxiliary Loss Grid

Forecasting loss weights:

```text
lambda in {0, 0.1, 0.5, 1.0, 2.0}
```

Forecasting horizons:

```text
H in {1, 5, 22} trading days
```

Primary ablation:

- Fix `H = 5`.
- Sweep `lambda`.
- Compare hedging CVaR95, turnover, and forecast metrics.

Secondary ablation:

- Fix the best nonzero `lambda`.
- Sweep `H`.

## Primary Hedging Metrics

CVaR95:

```text
average loss in the worst 5% of terminal P&L outcomes
```

Variance reduction ratio:

```text
VRR = 1 - Var(R_policy) / Var(R_BSDelta)
```

Other core metrics:

- Terminal P&L mean.
- Terminal P&L standard deviation.
- Total turnover by instrument.
- Total transaction cost by instrument.
- Number of rebalance events.
- Maximum absolute underlying and option hedge positions.

## Auxiliary Forecasting Metrics

For each horizon `h in {1, 5, 22}`:

- MSE of `beta_hat_{t+h}`.
- QLIKE.
- Diebold-Mariano tests against:
  - HAR-RV or simple realized-volatility forecasting baseline.
  - Standalone LSTM forecaster not jointly trained with hedging.

## Regime Stratification

Use VIX or realized volatility labels:

- High volatility: VIX greater than 25.
- Low volatility: VIX less than 15.
- Middle regime: all remaining windows.

Required special slices:

- February-March 2020 COVID shock.
- 2022 rate-hike regime.

Report both hedging and forecasting metrics by regime.

## Pareto Frontier

The key visualization remains a frontier:

```text
x-axis: turnover or transaction cost
y-axis: terminal P&L variance or CVaR95
```

A better policy lies lower and to the left:

- Lower risk at the same turnover.
- Lower turnover at the same risk.

Each policy family should trace a frontier, not appear as a single point,
wherever thresholds or cost levels are tunable.

## Required Ablations

- `lambda = 0` versus `lambda > 0`.
- Forecasting horizon `H in {1, 5, 22}`.
- Current IV factors only versus current factors plus explicit forecasts, if
  explicit forecast inputs are implemented.
- Recurrent encoder versus non-recurrent encoder.
- Cost curriculum versus no curriculum.
- Underlying-only action versus underlying plus hedging option.
- JIVR simulator versus Heston sanity-check simulator.

## Robustness Checks

- Different initial option book templates.
- Different moneyness and expiry buckets.
- Wider and narrower surface fitting domains.
- Excluding 2020 to test normal-regime performance.
- Stress-only evaluation.
- Alternative realized-volatility lookbacks.
- Missing-quote handling policies.

## Expected Result Patterns

Positive signs:

- `lambda > 0` improves CVaR95 relative to `lambda = 0`.
- Forecasting improvements correlate with hedging improvements.
- Turnover decreases as costs rise.
- The two-instrument policy uses the option hedge selectively rather than
  constantly.
- Gains survive both 2020 stress windows and non-stress windows.

Warning signs:

- Higher mean P&L without lower variance or CVaR.
- Better forecast MSE but worse hedging, indicating multi-task interference.
- Overuse of the hedging option under high option costs.
- Simulation gains that vanish in real-data walk-forward evaluation.
- Results depend on one portfolio template or one volatility regime.

## Reporting Template

For each experiment, record:

- Git commit or code version.
- Config file path.
- Data date range.
- Calibration lookback dates.
- JIVR parameter snapshot.
- Portfolio template.
- Hedge option selection rule.
- Transaction cost setting.
- `lambda` and `H`.
- Random seeds.
- Training steps and runtime.
- Checkpoint path.
- Evaluation output path.
- Hedging metrics.
- Forecasting metrics.
- Known caveats.
