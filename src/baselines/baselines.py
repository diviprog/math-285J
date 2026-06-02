"""Classical hedging baselines on held-out synthetic Heston episodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.envs.heston_env import (
    EXPIRY_DAYS,
    STRIKE,
    TCOST,
    bs_call_delta,
    heston_call_price_fast,
    implied_vol_from_price,
    simulate_heston_path,
)


@dataclass
class BacktestResult:
    """Container for baseline PnL and turnover paths."""

    name: str
    pnl: np.ndarray
    turnover: np.ndarray
    cumulative_pnl: np.ndarray


def _episode_prices(s_path: np.ndarray, v_path: np.ndarray) -> np.ndarray:
    """Price the option along one simulated Heston episode."""
    return np.array(
        [heston_call_price_fast(s_path[i], v_path[i], max((EXPIRY_DAYS - i) / 252.0, 0.0)) for i in range(EXPIRY_DAYS + 1)],
        dtype=np.float64,
    )


def run_policy_episode(seed: int, policy: str, transaction_cost: float = TCOST) -> tuple[float, float]:
    """Run one baseline hedging policy episode."""
    s_path, v_path = simulate_heston_path(seed=seed)
    prices = _episode_prices(s_path, v_path)
    hedge = 0.0
    pnl = 0.0
    turnover = 0.0

    for t in range(EXPIRY_DAYS):
        s_t = float(s_path[t])
        tau = max((EXPIRY_DAYS - t) / 252.0, 0.0)
        if policy == "bs_delta":
            iv = implied_vol_from_price(float(prices[t]), s_t, STRIKE, tau)
            target_hedge = bs_call_delta(s_t, STRIKE, tau, iv)
        elif policy == "no_hedge":
            target_hedge = 0.0
        else:
            raise ValueError(f"Unknown baseline policy: {policy}")

        trade = target_hedge - hedge
        cost = transaction_cost * abs(trade) * s_t
        hedge = target_hedge
        turnover += abs(trade)
        option_pnl = -float(prices[t + 1]) + float(prices[t])
        hedge_pnl = hedge * (float(s_path[t + 1]) - s_t)
        pnl += option_pnl + hedge_pnl - cost
    return pnl, turnover


def run_baselines(n_episodes: int = 500, seed: int = 10_000) -> dict[str, BacktestResult]:
    """Run all classical baselines over a seed range."""
    seeds = np.arange(seed, seed + n_episodes)
    results: dict[str, BacktestResult] = {}
    for policy, name in [("bs_delta", "BS delta"), ("no_hedge", "No hedge")]:
        rows = np.array([run_policy_episode(int(s), policy) for s in seeds], dtype=np.float64)
        pnl = rows[:, 0]
        turnover = rows[:, 1]
        results[name] = BacktestResult(name=name, pnl=pnl, turnover=turnover, cumulative_pnl=np.cumsum(pnl))
    return results
