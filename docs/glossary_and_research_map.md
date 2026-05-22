# Glossary And Research Map

## Finance Terms

Delta:

- First-order sensitivity of option value to the underlying price.

Gamma:

- Sensitivity of delta to the underlying price.

Vega:

- Sensitivity of option value to implied volatility.

Theta:

- Sensitivity of option value to the passage of time.

Moneyness:

- Relationship between strike and spot. The code must standardize whether it
  uses `K / S` or `S / K`; current loader logic uses `strike / spot`.

Implied volatility surface:

- Market-implied volatility as a function of moneyness and expiry.

IV-surface factors:

- Five-dimensional representation `beta_t` of the implied volatility surface:
  level, term-structure slope, moneyness/skew slope, smile curvature, and smirk
  asymmetry.

Transaction cost:

- Cost paid when rebalancing. The proposal uses separate proportional costs
  for underlying trades and hedging-option trades.

Turnover:

- Total absolute traded amount during an episode, tracked separately for the
  underlying and option hedge.

CVaR:

- Conditional Value at Risk. Here, the average terminal hedging loss in the
  worst 5% of evaluation episodes.

## Modeling Terms

JIVR:

- Joint Implied Volatility and Return model. It jointly models SPX returns and
  innovations in IV-surface factors.

`beta_t`:

- Five-dimensional IV-surface factor state at time `t`.

`Psi_t`:

- Calibrated JIVR parameter set used to simulate future `S_t` and `beta_t`
  paths.

Heston model:

- Stochastic volatility model currently used by the scaffold. In the new
  proposal, Heston is a fallback and sanity-check simulator rather than the
  final model.

Risk-neutral measure:

- Pricing measure used to mark options consistently. In the JIVR pipeline,
  option marks are generated from reconstructed implied volatility surfaces
  and Black-Scholes pricing.

Walk-forward evaluation:

- Evaluation protocol where each test window uses only prior data for
  calibration and model inputs.

QLIKE:

- Forecasting loss commonly used for volatility forecasts, included as an
  auxiliary metric for IV-factor prediction quality.

Diebold-Mariano test:

- Statistical test comparing predictive accuracy between two forecasting
  methods.

## RL Terms

MDP:

- Markov Decision Process with states, actions, transitions, rewards, and a
  finite horizon.

State:

- Observation supplied to the hedger, including aggregate Greeks, expiries,
  hedge positions, SPX level, IV factors, and realized volatility.

Action:

- Two-dimensional continuous trade:
  `a_t = (underlying_trade, hedge_option_trade)`.

Reward:

- Hedged P&L minus underlying and option transaction costs.

SAC:

- Soft Actor-Critic, an off-policy actor-critic algorithm for continuous
  control with entropy regularization.

LSTM:

- Recurrent neural network used to encode market and portfolio history.

Dual-head architecture:

- Shared encoder with one head for hedge actions and another head for
  IV-factor forecasts.

Auxiliary loss:

- Forecasting loss added to the hedging objective:
  `L = L_hedge + lambda * L_forecast`.

Replay buffer:

- Stored transitions or sequences used for off-policy training.

## Conceptual Map

```mermaid
flowchart TD
    A["OptionMetrics SPX data"] --> B["Clean option chains and spot"]
    B --> C["Daily IV surface fitting"]
    C --> D["IV factors beta_t"]
    D --> E["JIVR calibration Psi_t"]
    E --> F["Joint S_t and beta_t simulation"]
    F --> G["Portfolio hedging environment"]
    G --> H["Shared LSTM encoder"]
    H --> I["Hedge head: trades"]
    H --> J["Forecast head: beta forecasts"]
    I --> K["Terminal hedging P&L"]
    J --> L["Forecasting metrics"]
    K --> M["CVaR, VRR, turnover"]
    A --> N["Walk-forward real-data backtest"]
    I --> N
    N --> M
```

## Research Claim Dependencies

For the final claim to be convincing, these dependencies must hold:

1. OptionMetrics cleaning and surface fitting must be reliable.
2. The `beta_t` factor representation must reconstruct market IV surfaces
   adequately.
3. JIVR simulations must produce plausible joint spot/surface dynamics.
4. Portfolio accounting and short-option sign conventions must be correct.
5. Classical and RL baselines must be evaluated fairly.
6. The `lambda > 0` ablation must improve hedging metrics relative to
   `lambda = 0`, not only forecasting metrics.
7. Results must survive regime stratification and robustness checks.

## Future Extensions

- Graph neural networks over volatility surface nodes.
- Rough volatility or jump-diffusion simulation.
- Direct historical bootstrapping of IV surfaces.
- Distributional critic for direct CVaR optimization.
- Dynamic bid-ask spread and market-impact models.
- Extension from SPX to multi-underlying portfolios.
