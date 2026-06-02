"""Gymnasium environment for one-option Heston hedging experiments."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.optimize import brentq
from scipy.special import roots_laguerre
from scipy.stats import norm


KAPPA = 2.0
THETA = 0.04
SIGMA_V = 0.3
RHO = -0.7
V0 = 0.04
S0 = 100.0
R = 0.0
STRIKE = 100.0
EXPIRY_DAYS = 30
DT = 1.0 / 252.0
TCOST = 1e-4

_GL_X, _GL_W = roots_laguerre(64)


@dataclass(frozen=True)
class HestonParams:
    """Risk-neutral Heston model parameters."""

    kappa: float = KAPPA
    theta: float = THETA
    sigma_v: float = SIGMA_V
    rho: float = RHO
    v0: float = V0
    s0: float = S0
    r: float = R


def bs_call_price(s: float, k: float, tau: float, vol: float, r: float = R) -> float:
    """Price a Black-Scholes call option."""
    if tau <= 0:
        return max(s - k, 0.0)
    vol = max(float(vol), 1e-6)
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(s / k) + (r + 0.5 * vol * vol) * tau) / (vol * sqrt_tau)
    d2 = d1 - vol * sqrt_tau
    return float(s * norm.cdf(d1) - k * np.exp(-r * tau) * norm.cdf(d2))


def bs_call_delta(s: float, k: float, tau: float, vol: float, r: float = R) -> float:
    """Return the Black-Scholes call delta."""
    if tau <= 0:
        return 1.0 if s > k else 0.0
    vol = max(float(vol), 1e-6)
    d1 = (np.log(s / k) + (r + 0.5 * vol * vol) * tau) / (vol * np.sqrt(tau))
    return float(norm.cdf(d1))


def bs_call_gamma(s: float, k: float, tau: float, vol: float, r: float = R) -> float:
    """Return the Black-Scholes call gamma."""
    if tau <= 0:
        return 0.0
    vol = max(float(vol), 1e-6)
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(s / k) + (r + 0.5 * vol * vol) * tau) / (vol * sqrt_tau)
    return float(norm.pdf(d1) / (s * vol * sqrt_tau))


def bs_call_vega(s: float, k: float, tau: float, vol: float, r: float = R) -> float:
    """Return the Black-Scholes call vega."""
    if tau <= 0:
        return 0.0
    vol = max(float(vol), 1e-6)
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(s / k) + (r + 0.5 * vol * vol) * tau) / (vol * sqrt_tau)
    return float(s * norm.pdf(d1) * sqrt_tau)


def heston_cf(u: np.ndarray | complex, s: float, v: float, tau: float, params: HestonParams) -> np.ndarray:
    """Characteristic function of log(S_T) under risk-neutral Heston."""
    u = np.asarray(u, dtype=np.complex128)
    if tau <= 0:
        return np.exp(1j * u * np.log(s))

    kappa, theta, sigma, rho, r = (
        params.kappa,
        params.theta,
        params.sigma_v,
        params.rho,
        params.r,
    )
    x = np.log(s)
    iu = 1j * u
    d = np.sqrt((rho * sigma * iu - kappa) ** 2 + sigma * sigma * (iu + u * u))
    g = (kappa - rho * sigma * iu - d) / (kappa - rho * sigma * iu + d)
    exp_dt = np.exp(-d * tau)
    one_minus_g_exp = np.maximum(np.abs(1.0 - g * exp_dt), 1e-14) * np.exp(
        1j * np.angle(1.0 - g * exp_dt)
    )
    one_minus_g = np.maximum(np.abs(1.0 - g), 1e-14) * np.exp(1j * np.angle(1.0 - g))
    c = r * iu * tau + (kappa * theta / (sigma * sigma)) * (
        (kappa - rho * sigma * iu - d) * tau - 2.0 * np.log(one_minus_g_exp / one_minus_g)
    )
    d_term = ((kappa - rho * sigma * iu - d) / (sigma * sigma)) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))
    return np.exp(c + d_term * max(v, 1e-10) + iu * x)


@lru_cache(maxsize=200_000)
def heston_call_price_cached(s_key: int, v_key: int, tau_key: int, k_key: int = 10000) -> float:
    """Look up a rounded Heston call price through the LRU cache."""
    s = s_key / 100.0
    v = v_key / 10000.0
    tau = tau_key / 100000.0
    k = k_key / 100.0
    return heston_call_price(s, k, tau, v)


def heston_call_price(s: float, k: float, tau: float, v: float, params: HestonParams | None = None) -> float:
    """Semi-analytic Heston call price using Fourier inversion and Gauss-Laguerre quadrature."""
    params = params or HestonParams()
    if tau <= 0:
        return max(s - k, 0.0)

    u = _GL_X
    cf_u = heston_cf(u, s, v, tau, params)
    cf_u_minus_i = heston_cf(u - 1j, s, v, tau, params)
    cf_minus_i = heston_cf(-1j, s, v, tau, params)
    log_k = np.log(k)
    p2_integrand = np.real(np.exp(-1j * u * log_k) * cf_u / (1j * u))
    p1_integrand = np.real(np.exp(-1j * u * log_k) * cf_u_minus_i / (1j * u * cf_minus_i))
    p1 = 0.5 + np.sum(_GL_W * np.exp(u) * p1_integrand) / np.pi
    p2 = 0.5 + np.sum(_GL_W * np.exp(u) * p2_integrand) / np.pi
    price = s * p1 - k * np.exp(-params.r * tau) * p2
    return float(np.clip(np.real(price), max(s - k * np.exp(-params.r * tau), 0.0), s))


def heston_call_price_fast(s: float, v: float, tau: float, k: float = STRIKE) -> float:
    """Price a Heston call using rounded cached inputs."""
    return heston_call_price_cached(int(round(s * 100)), int(round(v * 10000)), int(round(tau * 100000)), int(round(k * 100)))


def implied_vol_from_price(price: float, s: float, k: float, tau: float, r: float = R) -> float:
    """Invert a call price to Black-Scholes implied volatility."""
    if tau <= 0:
        return max(np.sqrt(V0), 1e-6)
    intrinsic = max(s - k * np.exp(-r * tau), 0.0)
    price = float(np.clip(price, intrinsic + 1e-8, s - 1e-8))
    try:
        return float(brentq(lambda vol: bs_call_price(s, k, tau, vol, r) - price, 1e-4, 3.0, maxiter=50))
    except ValueError:
        return float(np.sqrt(max(V0, 1e-8)))


def simulate_heston_path(
    seed: int | None = None,
    n_steps: int = EXPIRY_DAYS,
    params: HestonParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Euler-Maruyama Heston path with full-truncation variance."""
    params = params or HestonParams()
    rng = np.random.default_rng(seed)
    s = np.empty(n_steps + 1, dtype=np.float64)
    v = np.empty(n_steps + 1, dtype=np.float64)
    s[0], v[0] = params.s0, params.v0

    for t in range(n_steps):
        z1 = rng.normal()
        z2 = params.rho * z1 + np.sqrt(1.0 - params.rho * params.rho) * rng.normal()
        vt = max(v[t], 0.0)
        v[t + 1] = max(v[t] + params.kappa * (params.theta - vt) * DT + params.sigma_v * np.sqrt(vt * DT) * z2, 1e-8)
        s[t + 1] = max(s[t] * np.exp((params.r - 0.5 * vt) * DT + np.sqrt(vt * DT) * z1), 1e-8)
    return s, v


class HestonHedgingEnv(gym.Env):
    """One short ATM call hedged with the underlying."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        seed: int | None = None,
        transaction_cost: float = TCOST,
        episode_seed: int | None = None,
        psi_override: dict | None = None,
        H: int = 5,
    ):
        super().__init__()
        self.params = HestonParams(**psi_override) if psi_override is not None else HestonParams()
        self.psi_override = psi_override
        self.transaction_cost = transaction_cost
        self.episode_seed = episode_seed
        self.H = int(H)
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(low=np.array([-5.0], dtype=np.float32), high=np.array([5.0], dtype=np.float32))
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32)
        self.reset()

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        path_seed = self.episode_seed if self.episode_seed is not None else int(self.rng.integers(0, 2**31 - 1))
        self.s_path, self.v_path = simulate_heston_path(path_seed, EXPIRY_DAYS, self.params)
        self.t = 0
        self.hedge = 0.0
        self.total_pnl = 0.0
        self.turnover = 0.0
        self.pnl_path = [0.0]
        if self.psi_override is None:
            self.prices = np.array([heston_call_price_fast(self.s_path[i], self.v_path[i], self._tau(i)) for i in range(EXPIRY_DAYS + 1)])
        else:
            self.prices = np.array(
                [heston_call_price(self.s_path[i], STRIKE, self._tau(i), self.v_path[i], self.params) for i in range(EXPIRY_DAYS + 1)]
            )
        self.beta_path = self._build_beta_path()
        return self._obs(), {}

    def step(self, action):
        trade = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -5.0, 5.0))
        forecast_t = self.t
        s_t = float(self.s_path[self.t])
        cost = self.transaction_cost * abs(trade) * s_t
        self.hedge += trade
        self.turnover += abs(trade)

        option_value_t = -float(self.prices[self.t])
        self.t += 1
        s_next = float(self.s_path[self.t])
        option_value_next = -float(self.prices[self.t])
        reward = (option_value_next - option_value_t) + self.hedge * (s_next - s_t) - cost
        self.total_pnl += reward
        terminal_pnl = self.total_pnl
        self.pnl_path.append(terminal_pnl)
        terminated = self.t >= EXPIRY_DAYS
        info = {
            "pnl": terminal_pnl,
            "turnover": self.turnover,
            "hedge": self.hedge,
            "trade": trade,
            "option_price": float(self.prices[self.t]),
            "future_betas": self._get_future_betas(forecast_t, self.H),
        }
        return self._obs(), float(reward), terminated, False, info

    def _build_beta_path(self) -> np.ndarray:
        betas = np.zeros((EXPIRY_DAYS + 1, 5), dtype=np.float64)
        for i in range(EXPIRY_DAYS + 1):
            s = float(self.s_path[i])
            v = float(self.v_path[i])
            tau = self._tau(i)
            price = float(self.prices[i])
            iv = implied_vol_from_price(price, s, STRIKE, tau)
            vol_of_vol = self.params.sigma_v * np.sqrt(max(v, 1e-8))
            betas[i] = np.array(
                [
                    iv,
                    np.log1p(max(tau, 0.0)),
                    self.params.rho * iv,
                    vol_of_vol,
                    self.params.rho * vol_of_vol,
                ],
                dtype=np.float64,
            )
        return betas

    def _get_future_betas(self, t: int, H: int) -> np.ndarray:
        if not hasattr(self, "beta_path"):
            raise RuntimeError("beta_path is unavailable; call reset() before stepping.")

        horizon = int(H)
        if horizon < 0:
            raise ValueError("H must be non-negative.")

        start = int(t) + 1
        end = start + horizon
        idx = np.arange(start, end)
        idx = np.minimum(idx, len(self.beta_path) - 1)
        return self.beta_path[idx].T.copy()

    def _tau(self, idx: int | None = None) -> float:
        idx = self.t if idx is None else idx
        return max((EXPIRY_DAYS - idx) / 252.0, 0.0)

    def _obs(self) -> np.ndarray:
        s = float(self.s_path[self.t])
        v = float(self.v_path[self.t])
        tau = self._tau()
        price = float(self.prices[self.t]) if hasattr(self, "prices") else heston_call_price_fast(s, v, tau)
        iv = implied_vol_from_price(price, s, STRIKE, tau)
        option_delta = bs_call_delta(s, STRIKE, tau, iv)
        delta_net = self.hedge - option_delta
        gamma_net = -bs_call_gamma(s, STRIKE, tau, iv)
        vega_net = -bs_call_vega(s, STRIKE, tau, iv)
        start = max(0, self.t - 5)
        if self.t - start >= 2:
            rets = np.diff(np.log(self.s_path[start : self.t + 1]))
            rv = float(np.std(rets, ddof=1) * np.sqrt(252.0))
        else:
            rv = float(np.sqrt(max(v, 1e-8)))
        obs = np.array([delta_net, gamma_net, vega_net / 100.0, tau, self.hedge, s / S0, iv, rv], dtype=np.float32)
        return obs

    def render(self):
        return {
            "step": self.t,
            "spot": float(self.s_path[self.t]),
            "variance": float(self.v_path[self.t]),
            "hedge": self.hedge,
            "pnl": self.pnl_path[-1],
        }


HestonEnv = HestonHedgingEnv


if __name__ == "__main__":
    env = HestonEnv(H=5)
    env.reset()
    for _ in range(3):
        _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
        assert info["future_betas"].shape == (5, 5)
