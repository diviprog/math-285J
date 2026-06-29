# Change audit:
# __init__: option_cost_bps only -> option_cost_bps plus kappa_position=0.0.
# step reward: mark-to-market PnL minus cost -> mark-to-market PnL minus cost and position penalty.
"""Portfolio hedging environment driven by simulated IV-surface factors."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.data.iv_surface import reconstruct_iv
from src.envs.heston_env import R, bs_call_delta, bs_call_gamma, bs_call_price, bs_call_vega


@dataclass(frozen=True)
class OptionSpec:
    """Static option contract specification for portfolio construction."""

    moneyness: float
    dte: int
    cp_flag: str
    quantity: float


DEFAULT_BOOK = (
    OptionSpec(0.90, 30, "P", -1.0),
    OptionSpec(1.00, 30, "C", -1.0),
    OptionSpec(1.10, 63, "C", -1.0),
)


def _bs_put_price(s: float, k: float, tau: float, vol: float, r: float = R) -> float:
    """Price a Black-Scholes put by put-call parity."""
    call = bs_call_price(s, k, tau, vol, r)
    return float(call - s + k * np.exp(-r * tau))


def _option_price_delta_gamma_vega(s: float, k: float, tau: float, vol: float, cp_flag: str) -> tuple[float, float, float, float]:
    """Return Black-Scholes price, delta, gamma, and vega for a call or put."""
    cp = cp_flag.upper()
    if cp.startswith("P"):
        price = _bs_put_price(s, k, tau, vol)
        delta = bs_call_delta(s, k, tau, vol) - 1.0 if tau > 0 else (-1.0 if s < k else 0.0)
    else:
        price = bs_call_price(s, k, tau, vol)
        delta = bs_call_delta(s, k, tau, vol)
    gamma = bs_call_gamma(s, k, tau, vol)
    vega = bs_call_vega(s, k, tau, vol)
    return price, delta, gamma, vega


class FactorPortfolioHedgingEnv(gym.Env):
    """Multi-option SPX portfolio with underlying and option hedge actions."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        spot_path: np.ndarray,
        beta_path: np.ndarray,
        book: tuple[OptionSpec, ...] = DEFAULT_BOOK,
        hedge_option: OptionSpec = OptionSpec(1.0, 45, "C", 1.0),
        underlying_cost_bps: float = 1.0,
        option_cost_bps: float = 60.0,
        kappa_position: float = 0.0,
    ):
        super().__init__()
        if len(spot_path) != len(beta_path):
            raise ValueError("spot_path and beta_path must have the same length.")
        if len(spot_path) < 2:
            raise ValueError("Need at least two path points for a hedging episode.")

        self.spot_path = np.asarray(spot_path, dtype=np.float64)
        self.beta_path = np.asarray(beta_path, dtype=np.float64)
        self.book = book
        self.hedge_option = hedge_option
        self.book_strikes = tuple(float(spec.moneyness * self.spot_path[0]) for spec in self.book)
        self.hedge_strike = float(self.hedge_option.moneyness * self.spot_path[0])
        self.underlying_cost = underlying_cost_bps / 10_000.0
        self.option_cost = option_cost_bps / 10_000.0
        self.kappa_position = float(kappa_position)
        self.max_trade = np.array([5.0, 5.0], dtype=np.float32)
        self.action_space = spaces.Box(low=-self.max_trade, high=self.max_trade, dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(15,), dtype=np.float32)
        self.reset()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.t = 0
        self.h_underlying = 0.0
        self.h_option = 0.0
        self.pnl = 0.0
        self.turnover_underlying = 0.0
        self.turnover_option = 0.0
        self.costs = 0.0
        return self._obs(), {}

    def step(self, action):
        trade = np.clip(np.asarray(action, dtype=np.float64).reshape(2), -self.max_trade, self.max_trade)
        s_t = float(self.spot_path[self.t])
        hedge_price_t = self._hedge_option_value(self.t)
        cost = self.underlying_cost * abs(trade[0]) * s_t + self.option_cost * abs(trade[1]) * hedge_price_t
        self.h_underlying += float(trade[0])
        self.h_option += float(trade[1])
        self.turnover_underlying += abs(float(trade[0]))
        self.turnover_option += abs(float(trade[1]))
        self.costs += cost

        book_value_t = self._book_value(self.t)
        hedge_value_t = self.h_option * hedge_price_t
        self.t += 1
        book_value_next = self._book_value(self.t)
        hedge_price_next = self._hedge_option_value(self.t)
        hedge_value_next = self.h_option * hedge_price_next
        spot_pnl = self.h_underlying * (float(self.spot_path[self.t]) - s_t)
        pos_penalty = self.kappa_position * (self.h_underlying ** 2 + self.h_option ** 2)
        reward = (book_value_next - book_value_t) + (hedge_value_next - hedge_value_t) + spot_pnl - cost - pos_penalty
        self.pnl += float(reward)
        terminated = self.t >= len(self.spot_path) - 1
        info = {
            "pnl": self.pnl,
            "costs": self.costs,
            "turnover_underlying": self.turnover_underlying,
            "turnover_option": self.turnover_option,
            "hedge_underlying": self.h_underlying,
            "hedge_option": self.h_option,
            "trade_underlying": float(trade[0]),
            "trade_option": float(trade[1]),
            "net_delta": self._greeks(self.t)[0] + self.h_underlying + self.h_option * self._hedge_greeks(self.t)[0],
        }
        return self._obs(), float(reward), terminated, False, info

    def _option_state(self, spec: OptionSpec, idx: int, strike: float) -> tuple[float, float, float, float]:
        s = float(self.spot_path[idx])
        dte = max(spec.dte - idx, 0)
        tau = dte / 365.0
        moneyness = strike / max(s, 1e-8)
        vol = float(reconstruct_iv(moneyness, max(dte, 1), self.beta_path[idx]))
        return _option_price_delta_gamma_vega(s, strike, tau, vol, spec.cp_flag)

    def _book_value(self, idx: int) -> float:
        return float(sum(spec.quantity * self._option_state(spec, idx, strike)[0] for spec, strike in zip(self.book, self.book_strikes)))

    def _hedge_option_value(self, idx: int) -> float:
        return float(self._option_state(self.hedge_option, idx, self.hedge_strike)[0])

    def _greeks(self, idx: int) -> np.ndarray:
        greeks = np.zeros(3, dtype=np.float64)
        for spec, strike in zip(self.book, self.book_strikes):
            _, delta, gamma, vega = self._option_state(spec, idx, strike)
            greeks += spec.quantity * np.array([delta, gamma, vega], dtype=np.float64)
        return greeks

    def _hedge_greeks(self, idx: int) -> np.ndarray:
        _, delta, gamma, vega = self._option_state(self.hedge_option, idx, self.hedge_strike)
        return np.array([delta, gamma, vega], dtype=np.float64)

    def _obs(self) -> np.ndarray:
        s = float(self.spot_path[self.t])
        beta = self.beta_path[self.t]
        book_greeks = self._greeks(self.t)
        hedge_greeks = self._hedge_greeks(self.t)
        net_greeks = book_greeks + self.h_option * hedge_greeks + np.array([self.h_underlying, 0.0, 0.0])
        realized_vol = 0.0
        if self.t >= 2:
            rets = np.diff(np.log(self.spot_path[max(0, self.t - 21) : self.t + 1]))
            realized_vol = float(np.std(rets, ddof=1) * np.sqrt(252.0)) if len(rets) > 1 else 0.0
        obs = np.array(
            [
                net_greeks[0],
                net_greeks[1],
                net_greeks[2] / 100.0,
                self.h_underlying,
                self.h_option,
                s / self.spot_path[0],
                realized_vol,
                self._hedge_option_value(self.t) / max(s, 1e-8),
                *beta.tolist(),
                (len(self.spot_path) - 1 - self.t) / 252.0,
                self.costs,
            ],
            dtype=np.float32,
        )
        return obs

    def render(self):
        return {
            "step": self.t,
            "spot": float(self.spot_path[self.t]),
            "pnl": self.pnl,
            "costs": self.costs,
            "hedge_underlying": self.h_underlying,
            "hedge_option": self.h_option,
        }
