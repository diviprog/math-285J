"""JIVR portfolio hedging baselines for the two-action portfolio environment."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _reset_env(env, seed: int | None = None) -> np.ndarray:
    """Reset a Gymnasium/Gym-like environment and return its observation."""
    try:
        reset_out = env.reset(seed=seed)
    except TypeError:
        reset_out = env.reset()
    return np.asarray(reset_out[0] if isinstance(reset_out, tuple) else reset_out, dtype=np.float64)


def _step_env(env, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
    """Step a Gymnasium/Gym-like environment with normalized done handling."""
    step_out = env.step(action)
    if len(step_out) == 5:
        obs, reward, terminated, truncated, info = step_out
        done = bool(terminated or truncated)
    else:
        obs, reward, done, info = step_out
    return np.asarray(obs, dtype=np.float64), float(reward), bool(done), dict(info)


def _terminal_pnl(env, info: dict) -> float:
    """Read terminal P&L from step info, falling back to the env attribute."""
    if "pnl" in info:
        return float(info["pnl"])
    if hasattr(env, "pnl"):
        return float(env.pnl)
    raise KeyError("Could not find terminal P&L in step info or env.pnl.")


def _bs_call_delta(s: float, k: float, tau: float, vol: float) -> float:
    """Return Black-Scholes call delta with zero interest rate."""
    if tau <= 0.0:
        return 1.0 if s > k else 0.0
    s = max(float(s), 1e-12)
    k = max(float(k), 1e-12)
    vol = max(float(vol), 1e-6)
    d1 = (math.log(s / k) + 0.5 * vol * vol * tau) / (vol * math.sqrt(tau))
    return float(0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0))))


class NoDeltaHedge:
    """Baseline that keeps both hedge legs at zero throughout each episode."""

    def run(self, env, n_episodes: int, seed: int = 0) -> List[float]:
        """Run no-hedge episodes and return terminal P&L values."""
        pnls: list[float] = []
        for episode in range(int(n_episodes)):
            _reset_env(env, seed=int(seed) + episode)
            done = False
            info: dict = {}
            while not done:
                _, _, done, info = _step_env(env, np.array([0.0, 0.0], dtype=np.float32))
            pnls.append(_terminal_pnl(env, info))
        return pnls


class BSDeltaHedge:
    """Black-Scholes delta hedge using the JIVR ATM level factor as volatility."""

    def run(self, env, n_episodes: int, seed: int = 0) -> List[float]:
        """Run BS-delta hedge episodes and return terminal P&L values."""
        pnls: list[float] = []
        for episode in range(int(n_episodes)):
            obs = _reset_env(env, seed=int(seed) + episode)
            done = False
            info: dict = {}
            while not done:
                action = np.array([self._underlying_trade(env, obs), 0.0], dtype=np.float32)
                obs, _, done, info = _step_env(env, action)
            pnls.append(_terminal_pnl(env, info))
        return pnls

    @staticmethod
    def _underlying_trade(env, obs: np.ndarray) -> float:
        """Return the underlying trade needed to reach the BS delta hedge."""
        t = int(getattr(env, "t"))
        s_t = float(getattr(env, "spot_path")[t])
        beta_path = np.asarray(getattr(env, "beta_path"), dtype=np.float64)
        atm_vol = float(np.clip(beta_path[t, 0], 1e-4, 5.0))

        book_delta = 0.0
        for spec, strike in zip(getattr(env, "book"), getattr(env, "book_strikes")):
            tau = max(float(spec.dte) - float(t), 0.0) / 365.0
            call_delta = _bs_call_delta(s_t, float(strike), tau, atm_vol)
            if str(spec.cp_flag).upper().startswith("P"):
                option_delta = call_delta - 1.0 if tau > 0.0 else (-1.0 if s_t < float(strike) else 0.0)
            else:
                option_delta = call_delta
            book_delta += float(spec.quantity) * option_delta

        current_underlying = float(obs[3])
        target_underlying = -book_delta
        return float(target_underlying - current_underlying)


def compare_baselines(env, n_episodes: int, seed: int = 0) -> dict[str, list[float]]:
    """Run no-hedge and BS-delta baselines on the same environment."""
    return {
        "no_hedge": NoDeltaHedge().run(env, n_episodes=n_episodes, seed=seed),
        "bs_delta": BSDeltaHedge().run(env, n_episodes=n_episodes, seed=seed),
    }


def _make_sanity_env(seed: int):
    """Construct a small deterministic synthetic JIVR portfolio environment."""
    from src.envs.portfolio_env import FactorPortfolioHedgingEnv

    rng = np.random.default_rng(seed)
    n_steps = 30
    dt = 1.0 / 252.0
    returns = -0.5 * 0.20**2 * dt + 0.20 * np.sqrt(dt) * rng.normal(size=n_steps)
    spot_path = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))

    beta_path = np.empty((n_steps + 1, 5), dtype=np.float64)
    beta_path[:, 0] = 0.20 + 0.01 * rng.normal(size=n_steps + 1)
    beta_path[:, 1] = 0.01 + 0.002 * rng.normal(size=n_steps + 1)
    beta_path[:, 2] = -0.20 + 0.01 * rng.normal(size=n_steps + 1)
    beta_path[:, 3] = 0.10 + 0.005 * rng.normal(size=n_steps + 1)
    beta_path[:, 4] = -0.03 + 0.003 * rng.normal(size=n_steps + 1)
    beta_path[:, 0] = np.clip(beta_path[:, 0], 0.05, 1.0)
    return FactorPortfolioHedgingEnv(spot_path=spot_path, beta_path=beta_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run quick JIVR portfolio baseline sanity checks.")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes to run.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the synthetic sanity path.")
    return parser.parse_args()


def main() -> None:
    """Run a quick command-line sanity check."""
    args = _parse_args()
    env = _make_sanity_env(args.seed)
    results = compare_baselines(env, n_episodes=args.episodes, seed=args.seed)
    for name, pnls in results.items():
        print(f"{name}: mean_pnl={np.mean(pnls):.6f}")


if __name__ == "__main__":
    main()
