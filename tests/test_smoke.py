from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.iv_surface import BETA_COLUMNS, fit_iv_surface_factors, reconstruct_iv
from src.data.jivr import calibrate_jivr_fallback, simulate_jivr_paths
from src.envs.heston_env import HestonHedgingEnv, bs_call_price
from src.envs.portfolio_env import FactorPortfolioHedgingEnv


def test_black_scholes_price_is_positive() -> None:
    price = bs_call_price(s=100.0, k=100.0, tau=30 / 365, vol=0.2)
    assert 0.0 < price < 100.0


def test_heston_env_steps() -> None:
    env = HestonHedgingEnv(seed=7)
    obs, _ = env.reset(seed=7)
    next_obs, reward, terminated, truncated, info = env.step(np.array([0.0], dtype=np.float32))

    assert obs.shape == (8,)
    assert next_obs.shape == (8,)
    assert isinstance(reward, float)
    assert not terminated
    assert not truncated
    assert "pnl" in info


def test_surface_fit_and_reconstruction() -> None:
    rows = []
    for moneyness in [0.9, 0.95, 1.0, 1.05, 1.1, 1.15]:
        rows.append(
            {
                "date": pd.Timestamp("2024-01-02"),
                "spot": 100.0,
                "moneyness": moneyness,
                "dte": 30,
                "impl_volatility": 0.2 + 0.05 * (moneyness - 1.0) ** 2,
                "open_interest": 10,
            }
        )
    fit = fit_iv_surface_factors(pd.DataFrame(rows))

    assert fit is not None
    assert fit.beta.shape == (len(BETA_COLUMNS),)
    assert float(reconstruct_iv(1.0, 30, fit.beta)) > 0.0


def test_jivr_and_portfolio_env_smoke() -> None:
    factors = pd.DataFrame(
        {
            "return": [0.0, 0.002, -0.001, 0.001, 0.0],
            "beta_level": [0.20, 0.21, 0.205, 0.207, 0.206],
            "beta_term": [0.01, 0.011, 0.010, 0.012, 0.011],
            "beta_skew": [-0.20, -0.19, -0.21, -0.20, -0.19],
            "beta_smile": [0.10, 0.11, 0.10, 0.105, 0.11],
            "beta_smirk": [-0.03, -0.031, -0.030, -0.029, -0.028],
        }
    )
    params = calibrate_jivr_fallback(factors)
    sim = simulate_jivr_paths(
        params,
        start_spot=100.0,
        start_beta=factors[BETA_COLUMNS].iloc[-1].to_numpy(),
        n_steps=3,
        seed=1,
    )
    env = FactorPortfolioHedgingEnv(spot_path=sim["spot"][0], beta_path=sim["beta"][0])
    obs, _ = env.reset()
    next_obs, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))

    assert obs.shape == (15,)
    assert next_obs.shape == (15,)
    assert isinstance(reward, float)
    assert not terminated
    assert not truncated
    assert "costs" in info
