"""Lightweight JIVR-style factor dynamics for dry runs and scaffolding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.iv_surface import BETA_COLUMNS


@dataclass(frozen=True)
class JIVRParams:
    """Parameters for fallback JIVR-style factor dynamics."""

    mu: np.ndarray
    transition: np.ndarray
    shock_chol: np.ndarray
    beta_columns: tuple[str, ...] = tuple(BETA_COLUMNS)

    def as_dict(self) -> dict:
        return {
            "mu": self.mu.tolist(),
            "transition": self.transition.tolist(),
            "shock_chol": self.shock_chol.tolist(),
            "beta_columns": list(self.beta_columns),
        }


def calibrate_jivr_fallback(factors_df: pd.DataFrame, ridge: float = 1e-6) -> JIVRParams:
    """Fit a VAR(1)-style fallback for joint returns and IV factors."""
    required = {"return", *BETA_COLUMNS}
    missing = required.difference(factors_df.columns)
    if missing:
        raise ValueError(f"Missing required JIVR calibration columns: {sorted(missing)}")

    data = factors_df[["return", *BETA_COLUMNS]].dropna().astype(float)
    if len(data) < 3:
        raise ValueError("Need at least three factor observations to calibrate fallback JIVR dynamics.")

    y = data.iloc[1:].to_numpy()
    x_state = data.iloc[:-1].to_numpy()
    x = np.column_stack([np.ones(len(x_state)), x_state])
    xtx = x.T @ x + ridge * np.eye(x.shape[1])
    coef = np.linalg.solve(xtx, x.T @ y)
    fitted = x @ coef
    resid = y - fitted
    cov = np.cov(resid.T, ddof=1)
    cov = np.atleast_2d(cov) + ridge * np.eye(y.shape[1])
    shock_chol = np.linalg.cholesky(cov)
    return JIVRParams(mu=coef[0], transition=coef[1:].T, shock_chol=shock_chol)


def simulate_jivr_paths(
    params: JIVRParams,
    start_spot: float,
    start_beta: np.ndarray,
    n_steps: int,
    n_paths: int = 1,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Simulate joint SPX and IV-factor paths from fallback JIVR dynamics."""
    rng = np.random.default_rng(seed)
    dim = 1 + len(params.beta_columns)
    paths = np.empty((n_paths, n_steps + 1, dim), dtype=np.float64)
    paths[:, 0, 0] = 0.0
    paths[:, 0, 1:] = np.asarray(start_beta, dtype=np.float64)

    for p in range(n_paths):
        for t in range(n_steps):
            shock = params.shock_chol @ rng.normal(size=dim)
            paths[p, t + 1] = params.mu + params.transition @ paths[p, t] + shock

    log_spot = np.cumsum(paths[:, :, 0], axis=1) + np.log(float(start_spot))
    spot = np.exp(log_spot)
    beta = paths[:, :, 1:]
    return {"spot": spot, "beta": beta, "returns": paths[:, :, 0]}
