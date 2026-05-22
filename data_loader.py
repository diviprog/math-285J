"""OptionMetrics data loading and IV surface helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_options(path: str | Path) -> pd.DataFrame:
    """Load and clean SPX option records from OptionMetrics."""
    df = pd.read_csv(path, parse_dates=["date", "exdate"])
    df = df.copy()
    df["strike_price"] = df["strike_price"] / 1000.0
    df["mid_price"] = (df["best_bid"] + df["best_offer"]) / 2.0
    df["dte"] = (df["exdate"] - df["date"]).dt.days
    df = df.dropna(subset=["impl_volatility"])
    df = df[df["dte"] > 0]
    return df


def load_spot(path: str | Path) -> pd.Series:
    """Load SPX daily closes as a date-indexed Series."""
    df = pd.read_csv(path, parse_dates=["date"])
    close = df.sort_values("date").set_index("date")["close"]
    close.name = "close"
    return close


def get_iv_surface(options_df: pd.DataFrame, spot_df: pd.Series, date: str) -> pd.DataFrame | None:
    """Return the near-ATM IV surface snapshot for a single date."""
    asof = pd.Timestamp(date)
    try:
        spot = float(spot_df.loc[asof])
    except KeyError:
        return None

    surface = options_df.loc[options_df["date"] == asof].copy()
    if surface.empty:
        return None

    surface["spot"] = spot
    surface["moneyness"] = surface["strike_price"] / spot
    surface = surface.loc[
        surface["moneyness"].between(0.9, 1.1, inclusive="both")
        & surface["dte"].between(7, 90, inclusive="both")
    ]
    if len(surface) < 5:
        return None
    return surface


def get_calibration_window(
    options_df: pd.DataFrame,
    spot_df: pd.Series,
    end_date: str,
    months: int = 6,
) -> pd.DataFrame:
    """Concatenate IV surface snapshots in the window ending on end_date."""
    end = pd.Timestamp(end_date)
    start = end - pd.DateOffset(months=months)
    dates = (
        options_df.loc[options_df["date"].between(start, end, inclusive="both"), "date"]
        .drop_duplicates()
        .sort_values()
    )

    surfaces = []
    for date in dates:
        surface = get_iv_surface(options_df, spot_df, str(date.date()))
        if surface is not None:
            surfaces.append(surface)

    if not surfaces:
        return pd.DataFrame()
    return pd.concat(surfaces, ignore_index=True)
