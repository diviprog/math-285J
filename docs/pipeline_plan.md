# Pipeline Plan

## Target End-To-End Pipeline

```mermaid
flowchart LR
    A["Raw OptionMetrics SPX chains"] --> B["Clean option and spot tables"]
    B --> C["Daily IV surface snapshots"]
    C --> D["JIVR factor extraction beta_t"]
    D --> E["Rolling JIVR calibration Psi_t"]
    E --> F["Joint S_t and beta_t simulation"]
    F --> G["Portfolio marks, Greeks, and forecast targets"]
    G --> H["Gymnasium portfolio hedging environment"]
    H --> I["Dual-head SAC-LSTM training"]
    I --> J["Policy and forecasting checkpoints"]
    J --> K["Walk-forward OptionMetrics backtest"]
    K --> L["Hedging and forecasting metrics"]
```

## Agent Interfaces

### Calibration Agent

Inputs:

- Clean daily SPX option chains.
- SPX closes and returns.
- Risk-free rate or zero curve.
- Optional VIX regime labels for analysis.

Outputs:

- Daily fitted IV-surface factors `beta_t in R^5`.
- Rolling JIVR parameter set `Psi_t`.
- Calibration diagnostics: objective value, failed dates, parameter bounds,
  and surface reconstruction error.

Primary contract:

```text
fit_surface(date, option_chain, spot) -> beta_t, surface_diagnostics
fit_jivr(window_of_beta_and_returns) -> Psi_t, calibration_diagnostics
```

### Forecasting Agent

Inputs:

- Recent IV-factor history `{beta_{t-k}, ..., beta_t}`.
- Optional realized volatility and return history.

Outputs:

- Multi-step forecasts `beta_hat_{t+1:t+H}` for horizons
  `H in {1, 5, 22}`.
- Forecasting diagnostics: MSE, QLIKE, and Diebold-Mariano comparisons.

Primary contract:

```text
forecast(beta_history, market_history, horizon) -> beta_hat
```

### Hedging Agent

Inputs:

- Portfolio Greeks and expiries.
- Current hedge positions.
- Market features including `S_t`, `beta_t`, realized volatility, and optional
  forecasts.
- Forecast targets during training.

Outputs:

- Two-dimensional trade `a_t = (a_t^S, a_t^delta)`.
- Auxiliary forecast `beta_hat_{t+1:t+H}` from the shared encoder.
- Training diagnostics: reward, CVaR proxy, turnover, entropy, critic loss,
  and forecasting loss.

Primary contract:

```text
act(state_history) -> underlying_trade, hedge_option_trade
train_step(batch) -> hedge_loss, forecast_loss, diagnostics
```

## Stage 1: Data Ingestion

Goal: create stable OptionMetrics tables for SPX options, SPX closes, and
surface fitting.

Inputs already present locally:

- `options_data.csv`-style file with SPX options:
  `secid`, `date`, `exdate`, `cp_flag`, `strike_price`, `best_bid`,
  `best_offer`, `impl_volatility`, `delta`, `gamma`, `vega`, `optionid`,
  `volume`, `open_interest`.
- `security_prices.csv`-style file with SPX daily `close` and `return`.

Required cleaning:

- Parse dates.
- Divide OptionMetrics `strike_price` by 1000.
- Compute mid price.
- Compute DTE.
- Drop missing implied volatility and non-positive DTE.
- Filter crossed, zero, or implausible quotes before final backtests.

Outputs:

- Clean option chain table keyed by date, expiry, strike, option type, and
  option ID.
- Date-indexed spot series.
- Daily IV-surface snapshots.
- Train/calibration/evaluation splits.

## Stage 2: IV Surface And JIVR Factor Extraction

Goal: convert each daily option chain into a five-factor IV-surface state.

Surface factors:

1. Long-term ATM volatility level.
2. Term-structure slope.
3. Moneyness slope or linear skew.
4. Smile attenuation or curvature.
5. Smirk asymmetry.

Implementation choices to settle:

- Exact parametric surface form: JIVR published form, SVI fallback, or
  low-rank polynomial basis.
- Moneyness convention: document whether `K / S` or `S / K` is used.
- Surface fit domain:
  - proposal table allows `[0.85, 1.15]`;
  - current loader uses `[0.90, 1.10]`;
  - calibration experiments should record the chosen band.

Outputs:

- `beta_t` time series.
- Surface reconstruction diagnostics by date.
- Residual/error plots for representative dates.

## Stage 3: Rolling JIVR Calibration

Goal: fit joint dynamics for SPX returns and IV-factor changes.

Parameter set:

```text
Psi = {mu, lambda, A, B, Sigma_epsilon, volatility_state_params}
```

Calibration target:

- Joint likelihood or quasi-likelihood of returns and factor innovations.
- Rolling monthly recalibration.
- Six-month lookback before each walk-forward evaluation window.

Outputs:

- Calibration table with one row per calibration date.
- Cached `Psi_t` objects.
- Diagnostics for failed or unstable calibrations.

Fallback:

- If full JIVR calibration is too slow or underspecified, use an SVI or
  polynomial surface with AR(1)/VAR factor dynamics as a documented fallback.
- Heston calibration remains useful as a sanity-check simulator, not the
  final proposed model.

## Stage 4: JIVR Simulation Corpus

Goal: generate training episodes that include both price paths and IV-surface
factor paths.

Simulation outputs:

- `S_t`: SPX path.
- `beta_t`: IV-surface factor path.
- Portfolio option prices and Greeks.
- Hedging option price and Greeks.
- Forecasting targets `beta_{t+1:t+H}`.
- Episode metadata: calibration date, cost level, initial book, random seed.

Pricing:

- Reconstruct IV surface from `beta_t`.
- Price options with Black-Scholes using reconstructed implied volatility.
- Use market quotes for real-data evaluation marks.

## Stage 5: Portfolio And State Construction

Target state:

```text
s_t = (
  net_delta_t,
  net_gamma_t,
  net_vega_t,
  tau_1 ... tau_M,
  h_t^S,
  h_t^delta,
  S_t,
  beta_t,
  realized_vol_t
)
```

Possible additions:

- Net theta.
- Per-option moneyness and liquidity features.
- Previous action and recent turnover.
- Forecasted `beta_hat` as an explicit policy input, if the architecture does
  not keep it only as an auxiliary head.

Output contract:

```text
build_state(book, market, hedge, history) -> np.ndarray
```

The observation shape must remain fixed for the Gymnasium environment and all
normalization statistics must be saved with checkpoints.

## Stage 6: Gymnasium Hedging Environment

Action:

```text
a_t = (a_t^S, a_t^delta)
h_{t+1}^S = h_t^S + a_t^S
h_{t+1}^delta = h_t^delta + a_t^delta
```

Transaction costs:

```text
cost_t = c_S * abs(a_t^S) * S_t
       + c_delta * abs(a_t^delta) * O_t^delta
```

Reward:

```text
r_t = h_t^S * delta_S_t
    + h_t^delta * delta_O_t^delta
    + delta_V_t
    - cost_t
```

The sign of `delta_V_t` must be tested carefully because the portfolio is
short options.

## Stage 7: Dual-Head SAC-LSTM Training

Architecture:

- Two-layer LSTM encoder, hidden dimension 128.
- Projection to a 64-dimensional latent code.
- Actor outputs Gaussian mean and log standard deviation for two actions.
- Twin critics use clipped double-Q learning.
- Forecasting head predicts `beta_hat_{t+1:t+H}`.

Loss:

```text
L = L_hedge + lambda * L_forecast
```

Sweeps:

- `lambda in {0, 0.1, 0.5, 1.0, 2.0}`.
- `H in {1, 5, 22}`.
- Underlying cost levels `{0, 0.5, 1, 2, 5}` bps.
- Option cost levels `{30, 60, 95}` bps.

Curriculum:

- Train first `2e5` steps with zero transaction costs.
- Anneal costs over the next `2e5` steps.
- Continue at target costs for the remaining steps.

## Stage 8: Baselines

Required baselines:

- No hedge.
- Black-Scholes delta hedge.
- Black-Scholes delta-gamma hedge using the same hedging option selection
  rule as the RL action space.
- François-style JIVR-conditioned RL hedger without auxiliary forecasting.
- No-Transaction Band Network or a tuned fixed-band delta baseline.
- Same architecture with `lambda = 0`.

Fairness rule:

All policies must use the same windows, initial books, market marks,
transaction costs, and hedge instrument availability.

## Stage 9: Walk-Forward Backtesting

Evaluation period:

- 2020 through 2024.
- Explicit stress slices: February-March 2020 and 2022 rate-hike regime.

Loop:

1. Select a 60-day evaluation window.
2. Fit or load JIVR parameters from the preceding six months.
3. Initialize the fixed option book and hedge instruments.
4. Execute each policy daily using closing data.
5. Mark the option book and hedging option to OptionMetrics end-of-day quotes.
6. Record P&L, turnover, transaction costs, actions, Greeks, and forecasts.

## Stage 10: Metrics And Analysis

Hedging metrics:

- CVaR95 of terminal P&L.
- Variance reduction ratio against BS delta.
- Mean and standard deviation of terminal P&L.
- Turnover and total transaction cost.
- Cost-efficiency Pareto frontier.
- Regime-stratified metrics.

Forecasting metrics:

- MSE on held-out `beta_{t+h}`.
- QLIKE.
- Diebold-Mariano tests versus HAR-RV and standalone LSTM forecasts.

## Current Scaffold Versus Target Pipeline

Current code provides:

- Synthetic Heston environment for one short ATM call.
- Heston calibration to near-ATM OptionMetrics IV snapshots.
- Stable-Baselines3 SAC training with an MLP policy.
- BS delta and no-hedge synthetic baselines.

Target proposal requires:

- JIVR factor extraction and calibration.
- Multi-option portfolio state.
- Two-instrument action space.
- Recurrent dual-head SAC implementation.
- Auxiliary forecasting targets and loss.
- Real-data walk-forward backtesting.
