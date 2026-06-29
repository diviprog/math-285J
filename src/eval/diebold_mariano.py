"""Diebold-Mariano forecast comparison utilities."""

from __future__ import annotations

import math

import numpy as np


def _normal_cdf(x: float) -> float:
    """Standard normal CDF without requiring scipy."""
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def _as_1d_float(name: str, values: np.ndarray) -> np.ndarray:
    """Convert an input array to a one-dimensional float array."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must have shape (T,).")
    return array


def _as_2d_float(name: str, values: np.ndarray) -> np.ndarray:
    """Convert an input array to a two-dimensional float array."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must have shape (T, 5).")
    return array


def _validate_horizon(h: int) -> int:
    """Validate and normalize a forecast horizon."""
    h = int(h)
    if h < 1:
        raise ValueError("h must be a positive integer.")
    return h


def dm_test(e1: np.ndarray, e2: np.ndarray, h: int = 1, max_lag: int | None = None) -> dict:
    """Compare paired forecast errors with the Diebold-Mariano test.

    The loss differential is squared error from model 1 minus squared error
    from model 2. Negative mean loss differential means model 1 is better.
    """
    _validate_horizon(h)
    e1 = _as_1d_float("e1", e1)
    e2 = _as_1d_float("e2", e2)
    if e1.shape != e2.shape:
        raise ValueError("e1 and e2 must have the same shape.")

    finite = np.isfinite(e1) & np.isfinite(e2)
    e1 = e1[finite]
    e2 = e2[finite]
    t_obs = int(e1.shape[0])
    if t_obs < 2:
        raise ValueError("Need at least two paired finite forecast errors.")

    if max_lag is None:
        lag = int(math.floor(t_obs ** (1.0 / 3.0)))
    else:
        lag = int(max_lag)
        if lag < 0:
            raise ValueError("max_lag must be nonnegative.")
    lag = min(lag, t_obs - 1)

    d = e1 * e1 - e2 * e2
    d_bar = float(np.mean(d))
    centered = d - d_bar

    v_hat = float(np.mean(centered * centered))
    for j in range(1, lag + 1):
        gamma_j = float(np.mean(centered[j:] * centered[:-j]))
        weight = 1.0 - j / (lag + 1.0)
        v_hat += 2.0 * weight * gamma_j

    v_hat = max(v_hat, 0.0)
    hac_se = float(math.sqrt(v_hat / t_obs))
    if hac_se == 0.0:
        if d_bar == 0.0:
            dm_stat = float("nan")
            p_value = float("nan")
        else:
            dm_stat = math.copysign(float("inf"), d_bar)
            p_value = 0.0
    else:
        dm_stat = float(d_bar / hac_se)
        p_value = float(2.0 * (1.0 - _normal_cdf(abs(dm_stat))))

    return {
        "dm_stat": dm_stat,
        "p_value": p_value,
        "reject_h0_5pct": bool(abs(dm_stat) > 1.96) if math.isfinite(dm_stat) else bool(p_value == 0.0),
        "mean_loss_diff": d_bar,
        "hac_se": hac_se,
    }


def dm_test_per_factor(
    beta_hat: np.ndarray,
    beta_true: np.ndarray,
    baseline_hat: np.ndarray,
    h: int = 5,
) -> list[dict]:
    """Run the Diebold-Mariano test independently for each IV surface factor."""
    beta_hat = _as_2d_float("beta_hat", beta_hat)
    beta_true = _as_2d_float("beta_true", beta_true)
    baseline_hat = _as_2d_float("baseline_hat", baseline_hat)
    if beta_hat.shape != beta_true.shape or beta_hat.shape != baseline_hat.shape:
        raise ValueError("beta_hat, beta_true, and baseline_hat must have the same shape.")
    if beta_hat.shape[1] != 5:
        raise ValueError("beta_hat, beta_true, and baseline_hat must have shape (T, 5).")

    results: list[dict] = []
    for factor_index in range(5):
        e1 = beta_hat[:, factor_index] - beta_true[:, factor_index]
        e2 = baseline_hat[:, factor_index] - beta_true[:, factor_index]
        result = dm_test(e1, e2, h=h)
        result["factor_index"] = factor_index
        results.append(result)
    return results


def random_walk_forecast(series: np.ndarray, h: int = 5) -> np.ndarray:
    """Forecast each value h steps ahead with the last observed value."""
    h = _validate_horizon(h)
    series = _as_1d_float("series", series)
    if series.shape[0] <= h:
        raise ValueError("series length must be greater than h.")
    return series[:-h].copy()


def ar1_forecast(series: np.ndarray, h: int = 5, train_frac: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Fit AR(1) on the training segment and forecast h steps ahead in the test segment."""
    h = _validate_horizon(h)
    series = _as_1d_float("series", series)
    train_frac = float(train_frac)
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be between 0 and 1.")

    split = int(math.floor(series.shape[0] * train_frac))
    if split < 2:
        raise ValueError("Training segment must contain at least two observations.")
    test = series[split:]
    if test.shape[0] <= h:
        raise ValueError("Test segment length must be greater than h.")

    x_train = series[: split - 1]
    y_train = series[1:split]
    design = np.column_stack([np.ones_like(x_train), x_train])
    intercept, phi = np.linalg.lstsq(design, y_train, rcond=None)[0]

    starts = test[:-h]
    predictions = starts.astype(np.float64, copy=True)
    for _ in range(h):
        predictions = intercept + phi * predictions
    actuals = test[h:].copy()
    return predictions, actuals


def var1_forecast(
    series_matrix: np.ndarray,
    h: int = 5,
    train_frac: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit VAR(1) with numpy OLS and forecast h steps ahead in the test segment."""
    h = _validate_horizon(h)
    series_matrix = _as_2d_float("series_matrix", series_matrix)
    if series_matrix.shape[1] != 5:
        raise ValueError("series_matrix must have shape (T, 5).")
    train_frac = float(train_frac)
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be between 0 and 1.")

    split = int(math.floor(series_matrix.shape[0] * train_frac))
    if split < 2:
        raise ValueError("Training segment must contain at least two observations.")
    test = series_matrix[split:]
    if test.shape[0] <= h:
        raise ValueError("Test segment length must be greater than h.")

    x_train = series_matrix[: split - 1]
    y_train = series_matrix[1:split]
    design = np.column_stack([np.ones(x_train.shape[0], dtype=np.float64), x_train])
    coef = np.linalg.lstsq(design, y_train, rcond=None)[0]
    intercept = coef[0]
    transition = coef[1:]

    predictions = test[:-h].astype(np.float64, copy=True)
    for _ in range(h):
        predictions = intercept + predictions @ transition
    actuals = test[h:].copy()
    return predictions, actuals
