"""IV-surface factor extraction for the JIVR-style pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


BETA_COLUMNS = ["beta_level", "beta_term", "beta_skew", "beta_smile", "beta_smirk"]


@dataclass(frozen=True)
class SurfaceFit:
    """Daily low-rank IV-surface fit summary."""

    date: pd.Timestamp
    spot: float
    n_options: int
    rmse: float
    beta: np.ndarray

    def as_dict(self) -> dict:
        row = {
            "date": self.date,
            "spot": self.spot,
            "n_options": self.n_options,
            "rmse": self.rmse,
        }
        row.update(dict(zip(BETA_COLUMNS, self.beta)))
        return row


def _surface_design_matrix(moneyness: np.ndarray, dte: np.ndarray) -> np.ndarray:
    """Five-factor low-rank surface basis used as a JIVR-compatible fallback."""
    x = np.atleast_1d(np.asarray(moneyness, dtype=np.float64)) - 1.0
    tau = np.maximum(np.atleast_1d(np.asarray(dte, dtype=np.float64)) / 365.0, 1.0 / 365.0)
    log_tau = np.log(tau)
    return np.column_stack(
        [
            np.ones_like(x),
            log_tau,
            x,
            x * x,
            x * np.log1p(tau),
        ]
    )


def fit_iv_surface_factors(surface_df: pd.DataFrame) -> SurfaceFit | None:
    """Fit five IV-surface factors to one cleaned daily surface snapshot."""
    if surface_df is None or surface_df.empty:
        return None

    required = {"date", "spot", "moneyness", "dte", "impl_volatility"}
    missing = required.difference(surface_df.columns)
    if missing:
        raise ValueError(f"Missing required surface columns: {sorted(missing)}")

    surface = surface_df.dropna(subset=["moneyness", "dte", "impl_volatility", "spot"]).copy()
    surface = surface[(surface["dte"] > 0) & (surface["impl_volatility"] > 0)]
    if len(surface) < 5:
        return None

    x = _surface_design_matrix(surface["moneyness"].to_numpy(), surface["dte"].to_numpy())
    y = surface["impl_volatility"].astype(float).to_numpy()
    if "open_interest" in surface.columns:
        weights = np.sqrt(np.maximum(surface["open_interest"].fillna(0.0).to_numpy(dtype=np.float64), 1.0))
    else:
        weights = np.ones(len(surface), dtype=np.float64)
    xw = x * weights[:, None]
    yw = y * weights
    beta, *_ = np.linalg.lstsq(xw, yw, rcond=None)
    fitted = x @ beta
    rmse = float(np.sqrt(np.mean((fitted - y) ** 2)))

    return SurfaceFit(
        date=pd.Timestamp(surface["date"].iloc[0]),
        spot=float(surface["spot"].iloc[0]),
        n_options=int(len(surface)),
        rmse=rmse,
        beta=beta.astype(np.float64),
    )


def reconstruct_iv(moneyness: float | np.ndarray, dte: float | np.ndarray, beta: np.ndarray) -> float | np.ndarray:
    """Reconstruct implied volatility from fitted factors."""
    moneyness_arr = np.asarray(moneyness)
    dte_arr = np.asarray(dte)
    scalar_input = moneyness_arr.ndim == 0 and dte_arr.ndim == 0
    x = _surface_design_matrix(moneyness_arr, dte_arr)
    iv = x @ np.asarray(beta, dtype=np.float64)
    clipped = np.clip(iv, 1e-4, 5.0)
    return clipped.item() if scalar_input else clipped


def build_factor_history(
    options_df: pd.DataFrame,
    spot_df: pd.Series,
    min_rows: int = 5,
) -> pd.DataFrame:
    """Fit surface factors for every date available in an in-memory option table."""
    from src.data.data_loader import get_iv_surface

    rows = []
    for date in options_df["date"].drop_duplicates().sort_values():
        surface = get_iv_surface(options_df, spot_df, str(pd.Timestamp(date).date()))
        if surface is None or len(surface) < min_rows:
            continue
        fit = fit_iv_surface_factors(surface)
        if fit is not None:
            rows.append(fit.as_dict())
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True) if rows else pd.DataFrame()


def build_factor_history_from_csv(
    options_path: str | Path,
    spot_path: str | Path,
    max_dates: int = 120,
    chunksize: int = 250_000,
    min_rows: int = 5,
    moneyness_bounds: tuple[float, float] = (0.9, 1.1),
    dte_bounds: tuple[int, int] = (7, 90),
) -> pd.DataFrame:
    """Chunked factor extraction from large OptionMetrics CSVs."""
    spot_df = pd.read_csv(spot_path, parse_dates=["date"]).sort_values("date")
    spot = spot_df.set_index("date")["close"]
    rows = []
    seen_dates: set[pd.Timestamp] = set()

    for chunk in pd.read_csv(options_path, parse_dates=["date", "exdate"], chunksize=chunksize):
        chunk = chunk.dropna(subset=["impl_volatility"]).copy()
        if chunk.empty:
            continue
        chunk["strike_price"] = chunk["strike_price"] / 1000.0
        chunk["mid_price"] = (chunk["best_bid"] + chunk["best_offer"]) / 2.0
        chunk["dte"] = (chunk["exdate"] - chunk["date"]).dt.days
        chunk = chunk[chunk["dte"].between(dte_bounds[0], dte_bounds[1], inclusive="both")]
        if chunk.empty:
            continue
        chunk = chunk.join(spot.rename("spot"), on="date").dropna(subset=["spot"])
        chunk["moneyness"] = chunk["strike_price"] / chunk["spot"]
        chunk = chunk[chunk["moneyness"].between(moneyness_bounds[0], moneyness_bounds[1], inclusive="both")]
        if chunk.empty:
            continue

        for date, surface in chunk.groupby("date", sort=True):
            date = pd.Timestamp(date)
            if date in seen_dates or len(surface) < min_rows:
                continue
            fit = fit_iv_surface_factors(surface)
            if fit is not None:
                rows.append(fit.as_dict())
                seen_dates.add(date)
            if len(rows) >= max_dates:
                return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True) if rows else pd.DataFrame()
