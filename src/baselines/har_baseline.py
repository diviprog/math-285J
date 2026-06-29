"""HAR-RV-Heston volatility baseline for forecast comparison."""

from __future__ import annotations

import argparse
import json
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _statsmodels_api():
    """Import statsmodels lazily because it is only needed by legacy helpers."""
    import statsmodels.api as sm

    return sm


def _heston_env_api():
    """Import Heston pricing utilities, stubbing gymnasium when unavailable."""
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

    return HestonParams, heston_cf


def calibrate_heston(*args, **kwargs):
    """Lazy compatibility wrapper for calibration imports."""
    from src.data.calibration import calibrate_heston as _calibrate_heston

    return _calibrate_heston(*args, **kwargs)


class _NumpyOLSResult:
    """Minimal OLS result with a statsmodels-like predict method."""

    def __init__(self, params: np.ndarray, columns: list[str]):
        self.params = params
        self.columns = columns

    def predict(self, x) -> np.ndarray:
        if isinstance(x, pd.DataFrame):
            matrix = x[self.columns].to_numpy(dtype=float)
        else:
            matrix = np.asarray(x, dtype=float)
        return matrix @ self.params


def _fit_numpy_ols(y, x: pd.DataFrame) -> _NumpyOLSResult:
    """Fit OLS with NumPy for lightweight baseline class usage."""
    design = x.to_numpy(dtype=float)
    target = np.asarray(y, dtype=float)
    params = np.linalg.lstsq(design, target, rcond=None)[0]
    return _NumpyOLSResult(params=params, columns=list(x.columns))


def _add_constant(features: pd.DataFrame) -> pd.DataFrame:
    """Add an intercept column to a feature matrix."""
    return pd.concat([pd.Series(1.0, index=features.index, name="const"), features], axis=1)


def compute_sigma_heston_from_jivr_params(jivr_params: dict) -> float:
    """Compute Heston-implied ATM volatility from calibrated JIVR parameters."""
    omega = float(jivr_params["omega"])
    alpha = float(jivr_params["alpha"])
    gamma = float(jivr_params["gamma"])
    b_garch = float(jivr_params["b_garch"])
    denominator = 1.0 - alpha - gamma / 2.0 - b_garch
    if denominator <= 0:
        warnings.warn(
            "Invalid JIVR long-run variance denominator; returning np.nan.",
            RuntimeWarning,
            stacklevel=2,
        )
        return float(np.nan)
    return float(np.sqrt(omega / denominator))


class HARRVModel:
    """Plain HAR-RV model for h-step-ahead realized-volatility forecasts."""

    def __init__(self, h: int = 5, weekly_window: int = 5, monthly_window: int = 22):
        self.h = int(h)
        self.weekly_window = int(weekly_window)
        self.monthly_window = int(monthly_window)
        self.model = None

    def _features(self, rv_series) -> pd.DataFrame:
        rv = pd.Series(rv_series, dtype=float)
        return pd.DataFrame(
            {
                "RV_d": rv,
                "RV_w": rv.rolling(self.weekly_window, min_periods=1).mean(),
                "RV_m": rv.rolling(self.monthly_window, min_periods=1).mean(),
            },
            index=rv.index,
        )

    def fit(self, rv_series):
        """Fit OLS: RV_{t+h} on daily, weekly, and monthly HAR features."""
        features = self._features(rv_series)
        data = features.assign(target=pd.Series(rv_series, dtype=float).shift(-self.h))
        data = data.dropna(subset=["RV_d", "RV_w", "RV_m", "target"])
        if data.empty:
            raise ValueError("Need more observations than the forecast horizon to fit HARRVModel.")
        x = _add_constant(data[["RV_d", "RV_w", "RV_m"]])
        self.model = _fit_numpy_ols(data["target"], x)
        return self

    def predict(self, rv_series) -> np.ndarray:
        """Predict h-step-ahead realized volatility from current RV features."""
        if self.model is None:
            raise RuntimeError("HARRVModel must be fit before predict.")
        features = self._features(rv_series)
        x = _add_constant(features[["RV_d", "RV_w", "RV_m"]])
        return np.asarray(self.model.predict(x), dtype=float)


class HARRVHestonModel(HARRVModel):
    """HAR-RV-Heston model with Heston-implied volatility as an extra predictor."""

    def fit(self, rv_series, sigma_heston_series):
        """Fit OLS: RV_{t+h} on HAR features plus sigma_heston_t."""
        rv = pd.Series(rv_series, dtype=float)
        sigma_heston = pd.Series(sigma_heston_series, dtype=float, index=rv.index)
        features = self._features(rv)
        data = features.assign(sigma_heston=sigma_heston, target=rv.shift(-self.h))
        data = data.dropna(subset=["RV_d", "RV_w", "RV_m", "sigma_heston", "target"])
        if data.empty:
            raise ValueError("Need more observations than the forecast horizon to fit HARRVHestonModel.")
        x = _add_constant(data[["RV_d", "RV_w", "RV_m", "sigma_heston"]])
        self.model = _fit_numpy_ols(data["target"], x)
        return self

    def predict(self, rv_series, sigma_heston_series) -> np.ndarray:
        """Predict h-step-ahead realized volatility using HAR and Heston features."""
        if self.model is None:
            raise RuntimeError("HARRVHestonModel must be fit before predict.")
        rv = pd.Series(rv_series, dtype=float)
        sigma_heston = pd.Series(sigma_heston_series, dtype=float, index=rv.index)
        features = self._features(rv).assign(sigma_heston=sigma_heston)
        x = _add_constant(features[["RV_d", "RV_w", "RV_m", "sigma_heston"]])
        return np.asarray(self.model.predict(x), dtype=float)


def compare_har_models(rv_series, sigma_heston_series, h: int = 5) -> dict:
    """Fit plain HAR and HAR-Heston models on 80% of data and compare test MSE."""
    rv = np.asarray(rv_series, dtype=float)
    sigma_heston = np.asarray(sigma_heston_series, dtype=float)
    if len(rv) != len(sigma_heston):
        raise ValueError("rv_series and sigma_heston_series must have the same length.")
    if len(rv) <= h + 1:
        raise ValueError("Need more observations than the forecast horizon to compare models.")

    split = int(0.8 * len(rv))
    har = HARRVModel(h=h).fit(rv[:split])
    har_heston = HARRVHestonModel(h=h).fit(rv[:split], sigma_heston[:split])

    test_rv = rv[split:]
    test_sigma = sigma_heston[split:]
    if len(test_rv) <= h:
        raise ValueError("Test split must contain more observations than the forecast horizon.")

    realized = test_rv[h:]
    har_pred = har.predict(test_rv[:-h])
    har_heston_pred = har_heston.predict(test_rv[:-h], test_sigma[:-h])
    har_mse = float(np.mean((realized - har_pred) ** 2))
    har_heston_mse = float(np.mean((realized - har_heston_pred) ** 2))
    return {
        "har_mse": har_mse,
        "har_heston_mse": har_heston_mse,
        "har_mse_improvement": float((har_mse - har_heston_mse) / har_mse) if har_mse > 0 else float(np.nan),
    }


def compute_realized_vol(
    spot_df: pd.Series,
    window_daily: int = 1,
    window_weekly: int = 5,
    window_monthly: int = 22,
) -> pd.DataFrame:
    """Compute daily, weekly, and monthly realized-volatility features."""
    spot = spot_df.sort_index().astype(float)
    squared_returns = np.log(spot / spot.shift(1)).pow(2)
    return pd.DataFrame(
        {
            "RV_d": squared_returns.rolling(window_daily).mean(),
            "RV_w": squared_returns.rolling(window_weekly).mean(),
            "RV_m": squared_returns.rolling(window_monthly).mean(),
        },
        index=spot.index,
    )


def _bs_call_price(s: float, k: float, tau: float, vol: float, r: float = 0.0) -> float:
    """Price a Black-Scholes call option."""
    from scipy.stats import norm

    if tau <= 0:
        return max(s - k, 0.0)
    vol = max(float(vol), 1e-8)
    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(s / k) + (r + 0.5 * vol * vol) * tau) / (vol * sqrt_tau)
    d2 = d1 - vol * sqrt_tau
    return float(s * norm.cdf(d1) - k * np.exp(-r * tau) * norm.cdf(d2))


def _heston_atm_call_price(params, tau: float) -> float:
    """Price a normalized ATM Heston call."""
    from scipy.integrate import quad

    _, heston_cf = _heston_env_api()
    s = 1.0
    k = 1.0
    if tau <= 0:
        return 0.0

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
    return float(np.clip(s * p1 - k * np.exp(-params.r * tau) * p2, 0.0, s))


def extract_heston_implied_vol(psi: dict, tau: float = 0.0833) -> float:
    """Convert calibrated Heston parameters into an ATM implied volatility."""
    from scipy.optimize import brentq

    HestonParams, _ = _heston_env_api()
    params = HestonParams(
        kappa=float(psi["kappa"]),
        theta=float(psi["theta"]),
        sigma_v=float(psi["sigma_v"]),
        rho=float(psi["rho"]),
        v0=float(psi["v0"]),
        r=float(psi.get("r", 0.0)),
    )
    price = _heston_atm_call_price(params, tau)
    upper = 1.0 - 1e-10
    price = float(np.clip(price, 1e-10, upper))
    return float(brentq(lambda vol: _bs_call_price(1.0, 1.0, tau, vol, params.r) - price, 1e-4, 5.0, maxiter=100))


def fit_har_heston(rv_df: pd.DataFrame, heston_vols: pd.Series) -> dict:
    """Fit the HAR model augmented with Heston-implied volatility."""
    sm = _statsmodels_api()
    target = rv_df["RV_d"].shift(-1).rename("target")
    aligned = rv_df.join([heston_vols.rename("sigma_heston"), target], how="inner").sort_index()
    data = aligned.dropna(subset=["RV_d", "RV_w", "RV_m", "sigma_heston", "target"])
    x = sm.add_constant(data[["RV_d", "RV_w", "RV_m", "sigma_heston"]], has_constant="add")
    model = sm.OLS(data["target"], x).fit()
    return {
        "alpha": float(model.params["const"]),
        "beta_d": float(model.params["RV_d"]),
        "beta_w": float(model.params["RV_w"]),
        "beta_m": float(model.params["RV_m"]),
        "beta_heston": float(model.params["sigma_heston"]),
        "r_squared": float(model.rsquared),
        "model": model,
    }


def har_heston_forecast(model_dict: dict, rv_row: pd.Series, sigma_heston: float) -> float:
    """Forecast next realized variance from HAR-Heston coefficients."""
    return float(
        model_dict["alpha"]
        + model_dict["beta_d"] * float(rv_row["RV_d"])
        + model_dict["beta_w"] * float(rv_row["RV_w"])
        + model_dict["beta_m"] * float(rv_row["RV_m"])
        + model_dict["beta_heston"] * float(sigma_heston)
    )


def diebold_mariano_test(e1: np.ndarray, e2: np.ndarray, h: int = 1) -> dict:
    """Compare two paired forecast-error series with the Diebold-Mariano test."""
    from scipy.stats import t as student_t

    errors = pd.DataFrame({"e1": np.asarray(e1, dtype=float), "e2": np.asarray(e2, dtype=float)}).dropna()
    if len(errors) < 2:
        raise ValueError("Need at least two paired forecast errors for the Diebold-Mariano test.")

    loss_diff = errors["e1"].to_numpy() ** 2 - errors["e2"].to_numpy() ** 2
    n = len(loss_diff)
    d_bar = float(np.mean(loss_diff))
    gamma = float(np.mean((loss_diff - d_bar) ** 2))
    for lag in range(1, min(int(h), n)):
        cov = float(np.mean((loss_diff[lag:] - d_bar) * (loss_diff[:-lag] - d_bar)))
        gamma += 2.0 * cov
    gamma = max(gamma, 1e-16)

    dm = d_bar / np.sqrt(gamma / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_stat = float(dm * hln)
    p_value = float(2.0 * student_t.sf(abs(dm_stat), df=n - 1))
    better = "model1" if float(np.mean(errors["e1"] ** 2)) < float(np.mean(errors["e2"] ** 2)) else "model2"
    return {"dm_stat": dm_stat, "p_value": p_value, "better": better}


def _load_spot(path: str) -> pd.Series:
    """Load spot closes from a CSV file."""
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date").set_index("date")["close"].astype(float)


def _json_date(path: Path, payload: dict) -> pd.Timestamp:
    """Infer a calibration date from JSON payload metadata or filename."""
    for key in ("date", "end_date", "calibration_date"):
        if key in payload:
            return pd.Timestamp(payload[key])
    return pd.Timestamp(path.stem)


def _load_heston_vols(psi_dir: str) -> pd.Series:
    """Load dated Heston-implied volatilities from calibration JSON files."""
    rows = []
    for path in sorted(Path(psi_dir).glob("*.json")):
        payload = json.loads(path.read_text())
        rows.append((_json_date(path, payload), extract_heston_implied_vol(payload)))
    if not rows:
        raise ValueError(f"No JSON calibration files found in {psi_dir}.")
    return pd.Series(dict(rows), name="sigma_heston").sort_index()


def _fit_plain_har(train: pd.DataFrame):
    """Fit a plain HAR model without the Heston feature."""
    sm = _statsmodels_api()
    data = train.copy()
    if "realized_next" in data:
        data["target"] = data["realized_next"]
    else:
        data["target"] = data["RV_d"].shift(-1)
    data = data.dropna(subset=["RV_d", "RV_w", "RV_m", "target"])
    return sm.OLS(data["target"], sm.add_constant(data[["RV_d", "RV_w", "RV_m"]], has_constant="add")).fit()


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the HAR-Heston baseline."""
    parser = argparse.ArgumentParser(description="Fit and evaluate HAR-RV-Heston volatility forecasts.")
    parser.add_argument("--spot", required=True, help="CSV with date and close columns.")
    parser.add_argument("--psi_dir", required=True, help="Directory of dated Heston calibration JSON files.")
    parser.add_argument("--output", required=True, help="Forecast error CSV path.")
    return parser.parse_args()


def main() -> None:
    """Run HAR-Heston fitting, evaluation, and output writing."""
    args = _parse_args()
    rv = compute_realized_vol(_load_spot(args.spot))
    rv["realized_next"] = rv["RV_d"].shift(-1)
    heston_vols = _load_heston_vols(args.psi_dir)
    data = rv.join(heston_vols, how="inner").sort_index()
    data = data.dropna(subset=["RV_d", "RV_w", "RV_m", "sigma_heston", "realized_next"])
    split = max(1, int(0.7 * len(data)))

    train = data.iloc[:split]
    test = data.iloc[split:]
    har_heston = fit_har_heston(train[["RV_d", "RV_w", "RV_m"]], train["sigma_heston"])
    plain_har = _fit_plain_har(train[["RV_d", "RV_w", "RV_m"]])

    rows = []
    for date, row in test.iterrows():
        rv_row = row[["RV_d", "RV_w", "RV_m"]]
        pred_heston = har_heston_forecast(har_heston, rv_row, float(row["sigma_heston"]))
        pred_plain = float(plain_har.predict([1.0, row["RV_d"], row["RV_w"], row["RV_m"]])[0])
        realized = float(row["realized_next"])
        rows.append(
            {
                "date": date,
                "realized_rv": realized,
                "har_heston_forecast": pred_heston,
                "har_forecast": pred_plain,
                "error_har_heston": realized - pred_heston,
                "error_har": realized - pred_plain,
            }
        )

    output = pd.DataFrame(rows)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    dm = diebold_mariano_test(output["error_har_heston"].to_numpy(), output["error_har"].to_numpy())
    print(json.dumps(dm, indent=2))


if __name__ == "__main__":
    main()
