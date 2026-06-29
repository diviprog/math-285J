"""Standalone JIVR simulation environment for option portfolio hedging."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


S0 = 100.0
R = 0.0
MONEYNESS_GRID = np.array([0.90, 0.95, 1.00, 1.05, 1.10], dtype=np.float64)
MATURITY_GRID = np.array([7 / 252, 30 / 252, 60 / 252, 90 / 252], dtype=np.float64)
MIN_SURFACE_VOL = 0.01


@dataclass(frozen=True)
class BoxSpace:
    """Small Gym-like Box replacement to avoid a hard gym dependency."""

    low: np.ndarray | float
    high: np.ndarray | float
    shape: tuple[int, ...]
    dtype: type = np.float32

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        low = np.broadcast_to(self.low, self.shape).astype(np.float64)
        high = np.broadcast_to(self.high, self.shape).astype(np.float64)
        return rng.uniform(low, high).astype(self.dtype)


def bs_price(S: float, K: float, tau: float, sigma: float, r: float = R, flag: str = "call") -> float:
    """Black-Scholes call or put price."""
    S = max(float(S), 1e-12)
    K = max(float(K), 1e-12)
    tau = max(float(tau), 0.0)
    sigma = max(float(sigma), 1e-8)
    flag = flag.lower()

    if tau <= 0.0:
        if flag == "call":
            return float(max(S - K, 0.0))
        if flag == "put":
            return float(max(K - S, 0.0))
        raise ValueError("flag must be 'call' or 'put'.")

    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    if flag == "call":
        return float(S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2))
    if flag == "put":
        return float(K * np.exp(-r * tau) * norm.cdf(-d2) - S * norm.cdf(-d1))
    raise ValueError("flag must be 'call' or 'put'.")


def bs_greeks(S: float, K: float, tau: float, sigma: float, r: float = R) -> dict[str, float]:
    """Analytic Black-Scholes delta and gamma for one call and one put."""
    S = max(float(S), 1e-12)
    K = max(float(K), 1e-12)
    tau = max(float(tau), 0.0)
    sigma = max(float(sigma), 1e-8)

    if tau <= 0.0:
        call_delta = 1.0 if S > K else 0.0
        put_delta = -1.0 if S < K else 0.0
        return {"call_delta": call_delta, "put_delta": put_delta, "gamma": 0.0}

    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * tau) / (sigma * sqrt_tau)
    gamma = norm.pdf(d1) / (S * sigma * sqrt_tau)
    return {
        "call_delta": float(norm.cdf(d1)),
        "put_delta": float(norm.cdf(d1) - 1.0),
        "gamma": float(gamma),
    }


class JIVREnv:
    """Joint Implied Volatility and Return environment for short-straddle hedging."""

    DEFAULT_PARAMS = {
        "omega": 0.000002,
        "alpha": 0.04,
        "gamma_gjr": 0.06,
        "b_garch": 0.90,
        "mu": 0.0003,
        "lambda_r": 2.0,
        "A_diag": np.array([-0.02, -0.015, -0.01, -0.012, -0.008], dtype=np.float64),
        "B": np.array([2.5, 0.8, -1.2, 0.5, -0.3], dtype=np.float64),
        "Sigma_beta_diag": np.array([0.0004, 0.0002, 0.0003, 0.0002, 0.0001], dtype=np.float64),
        "rho_lev": -0.65,
        "beta_0": np.array([0.20, -0.05, -0.08, 0.03, 0.02], dtype=np.float64),
    }

    def __init__(
        self,
        T: int = 60,
        dt: float = 1 / 252,
        H: int = 5,
        transaction_cost: float = 0.001,
        cvar_alpha: float = 0.95,
        beta_bar: np.ndarray = np.array([0.20, -0.05, -0.08, 0.03, 0.02]),
        psi_override: dict | None = None,
        seed: int | None = 42,
    ):
        self.T = int(T)
        self.dt = float(dt)
        self.H = int(H)
        self.transaction_cost = float(transaction_cost)
        self.cvar_alpha = float(cvar_alpha)
        self.rng = np.random.default_rng(seed)
        self.params = self._make_params(psi_override)
        self.beta_bar = np.array(beta_bar, dtype=np.float32).reshape(5)
        self.A = np.diag(self.params["A_diag"])
        assert np.all(np.abs(np.linalg.eigvals(np.eye(5) + self.A)) < 1.0), \
            "JIVR factor dynamics are non-stationary: eigenvalues of (I+A) outside unit circle"
        self._action_space = BoxSpace(
            low=np.array([-2.0], dtype=np.float32),
            high=np.array([2.0], dtype=np.float32),
            shape=(1,),
            dtype=np.float32,
        )
        self._observation_space = BoxSpace(
            low=np.full(9, -np.inf, dtype=np.float32),
            high=np.full(9, np.inf, dtype=np.float32),
            shape=(9,),
            dtype=np.float32,
        )

    @property
    def observation_space(self) -> BoxSpace:
        return self._observation_space

    @property
    def action_space(self) -> BoxSpace:
        return self._action_space

    def reset(self) -> np.ndarray:
        self._simulate_trajectory()
        self.t = 0
        self.position = 0.0
        self.pnl_history: list[float] = []
        self.cumulative_pnl = 0.0
        self.strike = float(self.S_path[0])
        self.option_values = np.array([self._short_straddle_value(i) for i in range(self.T + 1)], dtype=np.float64)
        return self._obs()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        if self.t >= self.T:
            raise RuntimeError("Episode is done; call reset() before stepping again.")

        trade = float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -2.0, 2.0))
        s_prev = float(self.S_path[self.t])
        option_prev = float(self.option_values[self.t])

        self.position += trade
        cost = self.transaction_cost * abs(trade) * s_prev

        self.t += 1
        s_next = float(self.S_path[self.t])
        option_next = float(self.option_values[self.t])

        pnl_t = (option_next - option_prev) + self.position * (s_next - s_prev) - cost
        self.pnl_history.append(float(pnl_t))
        self.cumulative_pnl += float(pnl_t)

        done = self.t >= self.T
        reward = -self._cvar(self.pnl_history) if done else 0.0
        info = {
            "pnl": self.cumulative_pnl,
            "instant_pnl": float(pnl_t),
            "trade": trade,
            "position": self.position,
            "transaction_cost": float(cost),
            "option_value": option_next,
            "spot": s_next,
            "h": float(self.h_path[self.t]),
            "future_betas": self._get_future_betas(self.t, self.H),
        }
        return self._obs(), float(reward), done, info

    def validate_surface(self, beta: np.ndarray) -> bool:
        surface = self.iv_surface(np.asarray(beta, dtype=np.float64), MONEYNESS_GRID, MATURITY_GRID)
        return bool(np.all(np.isfinite(surface)) and np.min(surface) >= MIN_SURFACE_VOL)

    def iv_surface(self, beta: np.ndarray, moneyness: np.ndarray, maturities: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64)
        m = np.asarray(moneyness, dtype=np.float64)[:, None]
        tau = np.asarray(maturities, dtype=np.float64)[None, :]
        x = m - 1.0
        return beta[0] + beta[1] * tau + beta[2] * x + beta[3] * x * x + beta[4] * x * tau

    def iv_at(self, beta: np.ndarray, moneyness: float, tau: float) -> float:
        x = float(moneyness) - 1.0
        vol = beta[0] + beta[1] * tau + beta[2] * x + beta[3] * x * x + beta[4] * x * tau
        return float(max(vol, MIN_SURFACE_VOL))

    def _make_params(self, psi_override: dict | None) -> dict:
        params = {}
        for key, value in self.DEFAULT_PARAMS.items():
            params[key] = np.array(value, dtype=np.float64).copy() if isinstance(value, np.ndarray) else value
        if psi_override:
            for key, value in psi_override.items():
                if key not in params:
                    continue
                params[key] = np.array(value, dtype=np.float64).copy() if key in {"A_diag", "B", "Sigma_beta_diag", "beta_0"} else value
        params["A_diag"] = np.asarray(params["A_diag"], dtype=np.float64).reshape(5)
        params["B"] = np.asarray(params["B"], dtype=np.float64).reshape(5)
        params["Sigma_beta_diag"] = np.asarray(params["Sigma_beta_diag"], dtype=np.float64).reshape(5)
        params["beta_0"] = np.asarray(params["beta_0"], dtype=np.float64).reshape(5)
        return params

    def _simulate_trajectory(self) -> None:
        p = self.params
        self.S_path = np.empty(self.T + 1, dtype=np.float64)
        self.beta_path = np.empty((self.T + 1, 5), dtype=np.float64)
        self.h_path = np.empty(self.T + 1, dtype=np.float64)
        self.return_path = np.zeros(self.T + 1, dtype=np.float64)

        self.S_path[0] = S0
        self.beta_path[0] = self._project_beta(p["beta_0"])
        unc_var = p["omega"] / max(1.0 - p["alpha"] - 0.5 * p["gamma_gjr"] - p["b_garch"], 1e-6)
        self.h_path[0] = max(float(unc_var), 1e-8)

        chol = np.linalg.cholesky(self._joint_covariance())
        for t in range(1, self.T + 1):
            r_prev = float(self.return_path[t - 1])
            h_prev = float(self.h_path[t - 1])
            h_t = p["omega"] + (p["alpha"] + p["gamma_gjr"] * (r_prev < 0.0)) * r_prev * r_prev + p["b_garch"] * h_prev
            h_t = max(float(h_t), 1e-10)

            shocks = chol @ self.rng.normal(size=6)
            z_s = float(shocks[0])
            eps_beta = shocks[1:]
            r_t = p["mu"] + p["lambda_r"] * h_t + np.sqrt(h_t) * z_s
            delta_beta = p["A_diag"] * (self.beta_path[t - 1] - self.beta_bar) + p["B"] * h_t + eps_beta

            self.h_path[t] = h_t
            self.return_path[t] = r_t
            self.S_path[t] = max(self.S_path[t - 1] * np.exp(r_t), 1e-8)
            self.beta_path[t] = self._project_beta(self.beta_path[t - 1] + delta_beta)

    def _joint_covariance(self) -> np.ndarray:
        sigma_diag = np.asarray(self.params["Sigma_beta_diag"], dtype=np.float64)
        cov = np.zeros((6, 6), dtype=np.float64)
        cov[0, 0] = 1.0
        cov[1:, 1:] = np.diag(sigma_diag)
        cov_01 = float(self.params["rho_lev"]) * np.sqrt(sigma_diag[0])
        cov[0, 1] = cov[1, 0] = cov_01
        return cov + np.eye(6) * 1e-15

    def _project_beta(self, beta: np.ndarray) -> np.ndarray:
        beta = np.asarray(beta, dtype=np.float64).copy()
        surface = self.iv_surface(beta, MONEYNESS_GRID, MATURITY_GRID)
        min_vol = float(np.min(surface))
        if min_vol < MIN_SURFACE_VOL:
            beta[0] += MIN_SURFACE_VOL - min_vol
        return beta

    def _tau(self, idx: int | None = None) -> float:
        idx = self.t if idx is None else idx
        return max((self.T - int(idx)) * self.dt, 0.0)

    def _short_straddle_value(self, idx: int) -> float:
        s = float(self.S_path[idx])
        tau = self._tau(idx)
        m = self.strike / s
        sigma = self.iv_at(self.beta_path[idx], m, tau)
        call = bs_price(s, self.strike, tau, sigma, flag="call")
        put = bs_price(s, self.strike, tau, sigma, flag="put")
        return -float(call + put)

    def _obs(self) -> np.ndarray:
        s = float(self.S_path[self.t])
        beta = self.beta_path[self.t]
        tau = self._tau()
        sigma = self.iv_at(beta, 1.0, tau)
        greeks = bs_greeks(s, self.strike, tau, sigma)
        straddle_delta = greeks["call_delta"] + greeks["put_delta"]
        delta_net = self.position - straddle_delta
        gamma_net = -2.0 * greeks["gamma"]
        return np.concatenate(
            [
                beta.astype(np.float64),
                np.array([delta_net, gamma_net, self.position, self.t / self.T], dtype=np.float64),
            ]
        ).astype(np.float32)

    def _get_future_betas(self, t: int, H: int) -> np.ndarray:
        if H < 0:
            raise ValueError("H must be non-negative.")
        start = int(t) + 1
        idx = np.arange(start, start + int(H))
        idx = np.minimum(idx, len(self.beta_path) - 1)
        return self.beta_path[idx].T.copy()

    def _cvar(self, pnl_series: list[float]) -> float:
        pnl = np.asarray(pnl_series, dtype=np.float64)
        if pnl.size == 0:
            return 0.0
        cutoff = np.quantile(pnl, 1.0 - self.cvar_alpha)
        tail = pnl[pnl <= cutoff]
        return float(np.mean(tail if tail.size else pnl))


if __name__ == "__main__":
    env = JIVREnv()
    obs = env.reset()
    assert obs.shape == (9,)
    reward = 0.0
    info = {"future_betas": np.zeros((5, 5))}
    done = False
    for _ in range(60):
        action = env.action_space.sample(env.rng)
        obs, reward, done, info = env.step(action)
        assert obs.shape == (9,)
        assert info["future_betas"].shape == (5, 5)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
    assert done
    print("JIVR env self-test passed")
