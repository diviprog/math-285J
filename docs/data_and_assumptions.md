# Data And Assumptions

## Data Sources

Primary source:

- OptionMetrics IvyDB SPX option chains.

Current local CSV schema:

- `options_data.csv`-style SPX options file:
  `secid`, `date`, `exdate`, `cp_flag`, `strike_price`, `best_bid`,
  `best_offer`, `impl_volatility`, `delta`, `gamma`, `vega`, `optionid`,
  `volume`, `open_interest`.
- `security_prices.csv`-style SPX daily file:
  `secid`, `date`, `close`, `return`.

Additional proposal data requirements:

- OptionMetrics zero curve or risk-free rate proxy.
- Standardized IV surface or enough option-chain data to reconstruct one.
- VIX for regime stratification.
- Optional dividend/forward adjustment for SPX pricing.

## Date Ranges

Proposal-level ranges:

- JIVR calibration and model fitting history: 2010 through 2019.
- Walk-forward evaluation: 2020 through 2024.
- Current local options file: 2012 through 2024.

Important evaluation regimes:

- COVID volatility spike: February-March 2020.
- Post-COVID volatility compression.
- 2022 rate-hike regime.

Rolling windows:

- Six-month lookback for calibration before each evaluation window.
- 60-day overlapping hedging windows for walk-forward evaluation.

## Cleaning Assumptions

Implemented option-chain cleaning in `src.data.data_loader.clean_options`:

- Parse `date` and `exdate`.
- Divide OptionMetrics `strike_price` by 1000.
- Compute `mid_price = (best_bid + best_offer) / 2`.
- Compute `dte = (exdate - date).days`.
- Drop missing `impl_volatility`, `dte <= 0`, `best_bid <= 0`,
  `mid_price <= 0`, and quotes where
  `(best_offer - best_bid) / mid_price > 0.5`.
- Join SPX closes on `date` and compute `moneyness = strike / spot`.
- Keep moneyness `[0.85, 1.15]`.
- Keep DTE `[7, 90]`.
- Drop duplicate `(date, exdate, strike_price, cp_flag)` rows, keeping the
  highest-volume row when `volume` is present.
- Print the cleaned date range, pre/post row counts, unique date count, and
  dates with fewer than five remaining options.

Backtest-quality filters still needed:

- Handle stale quotes and missing marks.
- Decide minimum volume/open-interest requirements.
- Preserve `optionid` to track instruments through time.
- Validate calibration coverage with
  `src.data.data_loader.validate_calibration_windows(options_df, spot_df, start, end)`,
  which warns for months without at least one date containing 10 or more
  cleaned options.

## IV Surface Assumptions

The proposal requires daily fitted IV-surface factors:

```text
beta_t = (
  long_term_atm_level,
  term_structure_slope,
  moneyness_slope,
  smile_attenuation,
  smirk_asymmetry
)
```

Surface fitting domain:

- Near-ATM moneyness should be the main calibration region.
- The cleaned analysis dataset uses moneyness `[0.85, 1.15]` and DTE `[7, 90]`.
- `get_iv_surface` can still apply a narrower downstream surface-fitting
  window if a particular experiment needs it.

Open implementation choice:

- Use published JIVR surface form if feasible.
- Otherwise use SVI or a low-rank polynomial surface as a documented fallback.

## Portfolio Assumptions

Target portfolio:

- Fixed multi-option short book on SPX.
- Vanilla European calls and puts.
- Moneyness buckets around `{0.90, 1.00, 1.10}`.
- Expiry buckets around `{30, 63}` calendar days.

Hedging instruments:

- SPX underlying exposure.
- One liquid near-ATM European option with approximately 45 days to maturity.

Open decisions:

- Exact number of portfolio options `M`.
- Position sizes `phi_m`.
- Whether the book is refreshed every 60-day window or rolled at expiry.
- Selection rule for the hedging option when the exact target maturity is not
  listed.

## Market Model Assumptions

Target training simulator:

- JIVR joint model for SPX returns and IV-surface factor innovations.
- Simulate daily `S_t` and `beta_t`.
- Reconstruct IV surfaces from `beta_t`.
- Price options from reconstructed IV using Black-Scholes.

Fallback/sanity-check simulator:

- Heston dynamics remain useful for early testing and pipeline smoke tests.
- Heston is no longer the primary model in the new proposal.

Evaluation:

- Real OptionMetrics quotes for option marks.
- Daily SPX closes for hedge execution.
- Walk-forward calibration to avoid lookahead.

## Transaction Cost Assumptions

Underlying trade cost:

```text
cost_S_t = c_S * abs(a_t^S) * S_t
```

Hedging option trade cost:

```text
cost_delta_t = c_delta * abs(a_t^delta) * O_t^delta
```

Cost levels:

- Underlying: `{0, 0.5, 1, 2, 5}` basis points.
- Hedging option: `{30, 60, 95}` basis points.

Limitations:

- No explicit market impact model yet.
- Financing, margin, and borrow costs are not specified.
- Option bid-ask costs are modeled proportionally unless later replaced by
  actual quoted spreads.

## Reward And Objective Assumptions

Immediate reward:

```text
r_t = h_t^S * delta_S_t
    + h_t^delta * delta_O_t^delta
    + delta_V_t
    - cost_S_t
    - cost_delta_t
```

Primary objective:

- Minimize CVaR95 of terminal hedging P&L.

Training approximation:

- SAC optimizes an entropy-regularized hedging objective.
- The exact CVaR implementation needs a design decision: direct CVaR,
  distributional critic, augmented reward, or post-training evaluation only.

Sign convention caution:

- Because the portfolio is short options, `delta_V_t` must represent the
  marked change in the held book, not the price change of one long option.
  This needs accounting tests before any serious training run.

## Baseline Assumptions

Required comparison set:

- No hedge.
- BS delta.
- BS delta-gamma using the same liquid hedging option selection rule.
- François-style JIVR-conditioned RL without auxiliary forecasting.
- No-Transaction Band Network or tuned fixed-band delta.
- Dual-head architecture ablation with `lambda = 0`.

## Open Questions

- What exact parametric form will be used for the five-factor IV surface?
- Is full JIVR feasible within the project timeline, or should SVI plus VAR
  factor dynamics be the planned fallback?
- Which moneyness convention will the code standardize on?
- How should the hedging option be selected and rolled?
- Should the policy observe forecasted `beta_hat` explicitly or only learn it
  through the auxiliary head?
- How will direct CVaR optimization be implemented?
- What failure policy should handle missing option marks during real-data
  backtests?
