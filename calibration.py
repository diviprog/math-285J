"""Heston calibration utilities for OptionMetrics IV surfaces."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from heston_env import HestonParams, bs_call_price, heston_call_price


def _bs_put_price(s: float, k: float, tau: float, vol: float, r: float) -> float:
    if tau <= 0:
        return max(k - s, 0.0)
    vol = max(float(vol), 1e-6)
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(s / k) + (r + 0.5 * vol * vol) * tau) / (vol * sqrt_tau)
    d2 = d1 - vol * sqrt_tau
    return float(k * np.exp(-r * tau) * norm.cdf(-d2) - s * norm.cdf(-d1))


def _implied_vol_from_price(price: float, s: float, k: float, tau: float, cp_flag: str, r: float) -> float:
    if tau <= 0:
        return np.nan

    is_put = str(cp_flag).upper().startswith("P")
    price_fn = _bs_put_price if is_put else bs_call_price
    intrinsic = max(k * np.exp(-r * tau) - s, 0.0) if is_put else max(s - k * np.exp(-r * tau), 0.0)
    upper = k * np.exp(-r * tau) if is_put else s
    price = float(np.clip(price, intrinsic + 1e-8, upper - 1e-8))

    lo, hi = 1e-4, 5.0
    f_lo = price_fn(s, k, tau, lo, r) - price
    f_hi = price_fn(s, k, tau, hi, r) - price
    if f_lo * f_hi > 0:
        return np.nan

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f_mid = price_fn(s, k, tau, mid, r) - price
        if abs(f_mid) < 1e-8:
            return float(mid)
        if f_lo * f_mid <= 0:
            hi = mid
            f_hi = f_mid
        else:
            lo = mid
            f_lo = f_mid
    return float(0.5 * (lo + hi))


def _params_from_vector(x: np.ndarray) -> HestonParams | None:
    kappa, theta, sigma_v, rho, v0 = map(float, x)
    if kappa <= 0 or theta <= 0 or sigma_v <= 0 or v0 <= 0 or not -0.999 < rho < 0.999:
        return None
    if sigma_v > 5.0 or kappa > 20.0 or theta > 2.0 or v0 > 2.0:
        return None
    return HestonParams(kappa=kappa, theta=theta, sigma_v=sigma_v, rho=rho, v0=v0)


def calibrate_heston(iv_surface_df: pd.DataFrame, spot: float) -> dict:
    """Fit Heston parameters by matching model IVs to market IVs."""
    required = {"strike_price", "dte", "impl_volatility"}
    missing = required.difference(iv_surface_df.columns)
    if missing:
        raise ValueError(f"Missing required calibration columns: {sorted(missing)}")

    surface = iv_surface_df.dropna(subset=["strike_price", "dte", "impl_volatility"]).copy()
    if surface.empty:
        raise ValueError("Cannot calibrate Heston parameters on an empty IV surface.")

    cp_flags = surface["cp_flag"].to_numpy() if "cp_flag" in surface.columns else np.repeat("C", len(surface))
    spots = surface["spot"].astype(float).to_numpy() if "spot" in surface.columns else np.repeat(float(spot), len(surface))
    strikes = surface["strike_price"].astype(float).to_numpy()
    taus = surface["dte"].astype(float).to_numpy() / 252.0
    market_ivs = surface["impl_volatility"].astype(float).to_numpy()

    def objective(x: np.ndarray) -> float:
        params = _params_from_vector(x)
        if params is None:
            return 1e6

        errors = []
        for row_spot, k, tau, market_iv, cp_flag in zip(spots, strikes, taus, market_ivs, cp_flags):
            call_price = heston_call_price(float(row_spot), float(k), float(tau), params.v0, params)
            if str(cp_flag).upper().startswith("P"):
                model_price = call_price - row_spot + k * np.exp(-params.r * tau)
            else:
                model_price = call_price
            model_iv = _implied_vol_from_price(model_price, float(row_spot), float(k), float(tau), str(cp_flag), params.r)
            if np.isfinite(model_iv):
                errors.append((model_iv - market_iv) ** 2)

        if not errors:
            return 1e6
        return float(np.mean(errors))

    rng = np.random.default_rng(123)
    starts = [np.array([2.0, 0.04, 0.3, -0.7, 0.04], dtype=np.float64)]
    starts.extend(
        np.column_stack(
            [
                rng.uniform(0.5, 5.0, 5),
                rng.uniform(0.01, 0.25, 5),
                rng.uniform(0.1, 1.0, 5),
                rng.uniform(-0.9, -0.1, 5),
                rng.uniform(0.01, 0.25, 5),
            ]
        )
    )

    best_result = None
    for start in starts:
        result = minimize(objective, start, method="Nelder-Mead", options={"maxiter": 1000, "xatol": 1e-4, "fatol": 1e-6})
        if best_result is None or result.fun < best_result.fun:
            best_result = result

    if best_result is None or _params_from_vector(best_result.x) is None:
        raise RuntimeError("Heston calibration failed to find valid parameters.")

    params = _params_from_vector(best_result.x)
    return {
        "kappa": params.kappa,
        "theta": params.theta,
        "sigma_v": params.sigma_v,
        "rho": params.rho,
        "v0": params.v0,
    }
