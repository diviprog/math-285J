"""Heston calibration utilities for OptionMetrics IV surfaces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.data_loader import get_calibration_window, load_options, load_spot

try:
    from src.envs.heston_env import HestonParams, heston_cf
except ModuleNotFoundError as exc:
    if exc.name != "gymnasium":
        raise

    gymnasium_stub = types.ModuleType("gymnasium")

    class _Env:
        pass

    class _Box:
        def __init__(self, *args, **kwargs):
            pass

    gymnasium_stub.Env = _Env
    gymnasium_stub.spaces = types.SimpleNamespace(Box=_Box)
    sys.modules["gymnasium"] = gymnasium_stub
    from src.envs.heston_env import HestonParams, heston_cf

BOUNDS = np.array(
    [
        (0.1, 10.0),
        (0.01, 1.0),
        (0.01, 1.5),
        (-0.99, -0.01),
        (0.01, 1.0),
    ],
    dtype=np.float64,
)


def _bs_call_price(s: float, k: float, tau: float, vol: float, r: float = 0.0) -> float:
    """Price a Black-Scholes call option."""
    if tau <= 0:
        return max(s - k, 0.0)
    vol = max(float(vol), 1e-8)
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(s / k) + (r + 0.5 * vol * vol) * tau) / (vol * sqrt_tau)
    d2 = d1 - vol * sqrt_tau
    return float(s * norm.cdf(d1) - k * np.exp(-r * tau) * norm.cdf(d2))


def _bs_put_price(s: float, k: float, tau: float, vol: float, r: float = 0.0) -> float:
    """Price a Black-Scholes put option."""
    if tau <= 0:
        return max(k - s, 0.0)
    vol = max(float(vol), 1e-8)
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(s / k) + (r + 0.5 * vol * vol) * tau) / (vol * sqrt_tau)
    d2 = d1 - vol * sqrt_tau
    return float(k * np.exp(-r * tau) * norm.cdf(-d2) - s * norm.cdf(-d1))


def _implied_vol(price: float, s: float, k: float, tau: float, cp_flag: str, r: float = 0.0) -> float:
    """Invert a call or put option price to implied volatility."""
    if tau <= 0:
        return np.nan

    is_put = str(cp_flag).upper().startswith("P")
    price_fn = _bs_put_price if is_put else _bs_call_price
    intrinsic = max(k * np.exp(-r * tau) - s, 0.0) if is_put else max(s - k * np.exp(-r * tau), 0.0)
    upper = k * np.exp(-r * tau) if is_put else s
    price = float(np.clip(price, intrinsic + 1e-10, upper - 1e-10))

    try:
        return float(brentq(lambda vol: price_fn(s, k, tau, vol, r) - price, 1e-4, 5.0, maxiter=100))
    except ValueError:
        return np.nan


def _params_from_vector(x: np.ndarray) -> HestonParams | None:
    """Convert a bounded optimizer vector to Heston parameters."""
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (5,) or not np.all(np.isfinite(x)):
        return None
    if np.any(x < BOUNDS[:, 0]) or np.any(x > BOUNDS[:, 1]):
        return None
    return HestonParams(
        kappa=float(x[0]),
        theta=float(x[1]),
        sigma_v=float(x[2]),
        rho=float(x[3]),
        v0=float(x[4]),
    )


def _heston_call_price(s: float, k: float, tau: float, params: HestonParams) -> float:
    """Price a call through Fourier inversion using heston_env.heston_cf."""
    if tau <= 0:
        return max(s - k, 0.0)

    cf_minus_i = heston_cf(-1j, s, params.v0, tau, params)
    log_k = np.log(k)

    def p1_integrand(u: float) -> float:
        numerator = np.exp(-1j * u * log_k) * heston_cf(u - 1j, s, params.v0, tau, params)
        return float(np.real(numerator / (1j * u * cf_minus_i)))

    def p2_integrand(u: float) -> float:
        numerator = np.exp(-1j * u * log_k) * heston_cf(u, s, params.v0, tau, params)
        return float(np.real(numerator / (1j * u)))

    p1 = 0.5 + quad(p1_integrand, 1e-8, 100.0, epsabs=1e-5, epsrel=1e-5, limit=100)[0] / np.pi
    p2 = 0.5 + quad(p2_integrand, 1e-8, 100.0, epsabs=1e-5, epsrel=1e-5, limit=100)[0] / np.pi
    intrinsic = max(s - k * np.exp(-params.r * tau), 0.0)
    price = s * p1 - k * np.exp(-params.r * tau) * p2
    return float(np.clip(np.real(price), intrinsic, s))


def _heston_option_iv(s: float, k: float, tau: float, cp_flag: str, params: HestonParams) -> float:
    """Return the Heston model implied volatility for one option."""
    call_price = _heston_call_price(s, k, tau, params)
    if str(cp_flag).upper().startswith("P"):
        price = call_price - s + k * np.exp(-params.r * tau)
    else:
        price = call_price
    return _implied_vol(price, s, k, tau, cp_flag, params.r)


def calibrate_heston(iv_surface_df: pd.DataFrame, spot: float, seed: int = 42) -> dict:
    """Fit Heston parameters by minimizing model-vs-market implied-vol MSE."""
    required = {"strike_price", "dte", "impl_volatility"}
    missing = required.difference(iv_surface_df.columns)
    if missing:
        raise ValueError(f"Missing required calibration columns: {sorted(missing)}")

    surface = iv_surface_df.dropna(subset=["strike_price", "dte", "impl_volatility"]).copy()
    surface = surface[(surface["dte"] > 0) & (surface["impl_volatility"] > 0)]
    if surface.empty:
        raise ValueError("Cannot calibrate Heston parameters on an empty IV surface.")

    spots = surface["spot"].astype(float).to_numpy() if "spot" in surface.columns else np.full(len(surface), float(spot))
    strikes = surface["strike_price"].astype(float).to_numpy()
    taus = surface["dte"].astype(float).to_numpy() / 252.0
    market_ivs = surface["impl_volatility"].astype(float).to_numpy()
    cp_flags = surface["cp_flag"].to_numpy() if "cp_flag" in surface.columns else np.full(len(surface), "C")

    def objective(x: np.ndarray) -> float:
        params = _params_from_vector(x)
        if params is None:
            return 1e6

        errors = []
        for row_spot, strike, tau, cp_flag, market_iv in zip(spots, strikes, taus, cp_flags, market_ivs):
            model_iv = _heston_option_iv(float(row_spot), float(strike), float(tau), str(cp_flag), params)
            if np.isfinite(model_iv):
                errors.append((model_iv - float(market_iv)) ** 2)

        if not errors:
            return 1e6
        return float(np.mean(errors))

    rng = np.random.default_rng(seed)
    starts = rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1], size=(5, len(BOUNDS)))

    best_x: np.ndarray | None = None
    best_mse = np.inf
    bounds = [(float(lo), float(hi)) for lo, hi in BOUNDS]
    for start in starts:
        result = minimize(
            objective,
            start,
            method="Nelder-Mead",
            bounds=bounds,
            options={"maxiter": 1000, "xatol": 1e-4, "fatol": 1e-6},
        )
        if np.isfinite(result.fun) and result.fun < best_mse:
            best_x = np.asarray(result.x, dtype=np.float64)
            best_mse = float(result.fun)

    params = _params_from_vector(best_x) if best_x is not None else None
    if params is None or not np.isfinite(best_mse):
        raise RuntimeError("Heston calibration failed to find valid parameters.")

    return {
        "kappa": float(params.kappa),
        "theta": float(params.theta),
        "sigma_v": float(params.sigma_v),
        "rho": float(params.rho),
        "v0": float(params.v0),
        "fit_mse": float(best_mse),
    }


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for Heston calibration."""
    parser = argparse.ArgumentParser(description="Calibrate Heston parameters to an OptionMetrics IV window.")
    parser.add_argument("--options", required=True, help="Path to options CSV.")
    parser.add_argument("--spot", required=True, help="Path to spot/security prices CSV.")
    parser.add_argument("--end_date", required=True, help="Calibration window end date, YYYY-MM-DD.")
    parser.add_argument("--output", required=True, help="Path to output JSON file.")
    parser.add_argument("--months", type=int, default=6, help="Number of calendar months in the calibration window.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Nelder-Mead restarts.")
    return parser.parse_args()


def main() -> None:
    """Run Heston calibration and write a JSON parameter file."""
    args = _parse_args()
    options_df = load_options(args.options)
    spot_df = load_spot(args.spot)
    cal_window = get_calibration_window(options_df, spot_df, end_date=args.end_date, months=args.months)
    if cal_window.empty:
        raise ValueError(f"No usable IV surfaces found for the {args.months}-month window ending {args.end_date}.")

    spot_at_end = float(spot_df.loc[pd.Timestamp(args.end_date)])
    psi = calibrate_heston(cal_window, spot=spot_at_end, seed=args.seed)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(psi, indent=2) + "\n")


if __name__ == "__main__":
    main()
