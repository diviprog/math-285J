# Implementation Roadmap

## Phase 0: Proposal Alignment

Purpose: lock the new target pipeline before changing code.

Tasks:

- Treat JIVR, not Heston, as the final training simulator.
- Treat Heston as a sanity-check/fallback path.
- Decide the exact five-factor IV-surface parameterization.
- Decide the SPX option book template.
- Decide the hedging option selection rule.
- Decide whether CVaR is optimized directly or used mainly for evaluation.

Exit criteria:

- Docs and configs describe one target architecture.
- Open design choices are listed explicitly.

## Phase 1: Data Layer

Purpose: make OptionMetrics SPX chains reliable and testable.

Tasks:

- Finalize raw and cleaned schemas.
- Implement quote filtering and mid-price construction.
- Preserve `optionid` for instrument tracking.
- Load SPX daily closes and returns.
- Add VIX or realized-volatility regime labels.
- Add tests on small CSV fixtures.

Exit criteria:

- A daily SPX option chain can be loaded by date.
- A surface-fitting candidate set can be reconstructed for each date.
- Missing or unusable quotes are handled deterministically.

## Phase 2: IV Surface Factor Extraction

Purpose: produce the `beta_t in R^5` time series used by the new proposal.

Tasks:

- Implement the selected parametric IV surface.
- Fit daily surfaces over configurable moneyness/DTE windows.
- Store `beta_t` and reconstruction diagnostics.
- Plot model-versus-market IV for representative dates.
- Add fallback surface model if full JIVR surface fitting is too slow.

Exit criteria:

- Daily `beta_t` factors exist for a sample period.
- Reconstruction error is stable and reviewable.
- Factor series can be joined with SPX returns.

## Phase 3: JIVR Calibration

Purpose: estimate joint dynamics for returns and IV-surface factors.

Tasks:

- Implement rolling JIVR calibration or fallback VAR/AR factor dynamics.
- Cache `Psi_t` by calibration date.
- Add diagnostics for likelihood/objective, parameter stability, and failures.
- Run a small calibration window locally before scaling to Hoffman2.

Exit criteria:

- One six-month window produces a usable `Psi_t`.
- Simulated factor paths have plausible scale and correlation.
- Failed calibrations do not crash downstream jobs.

## Phase 4: JIVR Simulation Corpus

Purpose: create training episodes with both price and IV-factor dynamics.

Tasks:

- Simulate daily `S_t` and `beta_t` paths from `Psi_t`.
- Reconstruct IV surfaces along each path.
- Price portfolio options and hedging option.
- Compute Greeks and forecasting targets.
- Serialize episodes or build an efficient online generator.

Exit criteria:

- A sampled episode contains consistent arrays for spot, factors, option
  marks, Greeks, hedge instruments, and forecast targets.
- Episode generation is reproducible by seed.
- Runtime is acceptable for SAC training.

## Phase 5: Portfolio Hedging Environment

Purpose: expose the new MDP to policies.

Tasks:

- Generalize from one option to a multi-option book.
- Add two-dimensional action space `(underlying_trade, hedge_option_trade)`.
- Track underlying hedge, option hedge, cash/accounting, transaction costs,
  turnover, and P&L decomposition.
- Include `beta_t` and realized volatility in the state.
- Add logging hooks for actions, Greeks, costs, and forecasts.
- Write accounting tests for short-book sign conventions.

Exit criteria:

- Random policy runs thousands of steps without accounting drift.
- No-hedge and BS delta baselines use the same environment interface.
- A one-step hand-calculated P&L test passes.

## Phase 6: Baselines

Purpose: establish fair comparisons before tuning the proposed agent.

Tasks:

- No hedge.
- BS delta.
- BS delta-gamma using the selected hedging option.
- Fixed-band or No-Transaction Band baseline.
- François-style JIVR-conditioned RL baseline.
- `lambda = 0` architecture ablation.

Exit criteria:

- Baselines produce reproducible result rows on the same windows.
- Delta-gamma baseline has a documented hedge-option selection rule.
- Fixed-band/NTB baseline traces a cost-risk frontier.

## Phase 7: Dual-Head SAC-LSTM

Purpose: implement the main proposed learning architecture.

Tasks:

- Decide whether to extend Stable-Baselines3 or write a custom PyTorch SAC
  loop.
- Implement shared LSTM encoder.
- Implement actor and twin critics for two-dimensional actions.
- Implement forecast decoder for `beta_hat_{t+1:t+H}`.
- Add combined loss `L = L_hedge + lambda * L_forecast`.
- Add sequence-aware replay buffer.
- Add cost curriculum and checkpointing.

Exit criteria:

- `lambda = 0` trains as a normal hedger.
- `lambda > 0` produces nontrivial forecast outputs.
- Training curves include hedge loss, forecast loss, entropy, turnover, and
  action scale.

## Phase 8: Walk-Forward Evaluation

Purpose: produce the core empirical result.

Tasks:

- Implement rolling 60-day evaluation windows from 2020 through 2024.
- Use only prior data for each calibration.
- Mark option books to real OptionMetrics quotes.
- Execute all policies under identical transaction costs.
- Record terminal and path-level diagnostics.
- Stratify by volatility regime.

Exit criteria:

- One full evaluation year runs end to end.
- Policies produce comparable rows.
- Missing data handling is documented in outputs.

## Phase 9: Analysis And Paper Figures

Purpose: turn outputs into evidence for or against the hypothesis.

Tasks:

- Plot hedging P&L distributions.
- Plot cost-efficiency Pareto frontiers.
- Plot turnover by instrument.
- Plot forecast MSE/QLIKE by horizon.
- Plot regime-stratified tables.
- Run Diebold-Mariano tests for forecasting comparisons.

Exit criteria:

- Figures directly test the central `lambda > 0` claim.
- Tables include uncertainty estimates where possible.
- Every figure can be regenerated from a script and config.

## Phase 10: Robustness And Fallbacks

Purpose: protect against accidental wins or infeasible complexity.

Checks:

- Different portfolio templates.
- Different moneyness/DTE surface fitting windows.
- Stress-only and non-stress-only evaluation.
- Direct forecast input versus auxiliary-only forecast head.
- Heston sanity-check simulator versus JIVR simulator.
- JIVR fallback model comparison.

## Near-Term Task List

- [x] Create preliminary Heston scaffold.
- [x] Add OptionMetrics CSV loader.
- [x] Add preliminary Heston IV calibration.
- [x] Document proposal shift to JIVR multi-task pipeline.
- [ ] Choose and document IV-surface parameterization.
- [ ] Implement daily `beta_t` extraction.
- [ ] Implement rolling JIVR/fallback calibration.
- [ ] Define fixed SPX option book template.
- [ ] Define hedging option selection rule.
- [ ] Generalize environment to portfolio and two actions.
- [ ] Implement dual-head SAC-LSTM.
- [ ] Implement real-data walk-forward backtest.
