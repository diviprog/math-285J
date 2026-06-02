"""OptionMetrics data loading and IV surface helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_SPOT_CANDIDATES = (
    "security_prices.csv",
    "ktt2jj0a8kliafsk.csv",
    "data/security_prices.csv",
    "data/ktt2jj0a8kliafsk.csv",
)


def _find_spot_path(options_path: Path) -> Path:
    """Infer a companion spot CSV path for an options CSV."""
    candidates = [options_path.with_name(name) for name in DEFAULT_SPOT_CANDIDATES[:2]]
    candidates.extend(Path(name) for name in DEFAULT_SPOT_CANDIDATES)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not infer a spot/security prices CSV. Pass spot_path explicitly to clean_options()."
    )


def _spot_frame(spot_df: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Normalize spot data to date and spot columns."""
    if isinstance(spot_df, pd.Series):
        spot = spot_df.rename("spot").reset_index()
        if "date" not in spot.columns:
            spot = spot.rename(columns={spot.columns[0]: "date"})
        return spot[["date", "spot"]]

    spot = spot_df.copy()
    if "date" not in spot.columns:
        spot = spot.reset_index()
    close_col = "spot" if "spot" in spot.columns else "close"
    if close_col not in spot.columns:
        raise ValueError("spot_df must contain a 'close' or 'spot' column.")
    spot["date"] = pd.to_datetime(spot["date"])
    return spot[["date", close_col]].rename(columns={close_col: "spot"})


def load_options(path: str, spot_path: str | None = None) -> pd.DataFrame:
    """Load SPX OptionMetrics option records.

    Passing ``spot_path`` applies the full analysis-ready cleaning rules from
    ``clean_options``. Without a spot file, this preserves the historical
    lightweight cleaning used by older scripts.
    """
    if spot_path is not None:
        return clean_options(path, spot_path=spot_path)

    df = pd.read_csv(Path(path), parse_dates=["date", "exdate"])
    df = df.copy()
    df["strike_price"] = df["strike_price"].astype(float) / 1000.0
    df["mid_price"] = (df["best_bid"] + df["best_offer"]) / 2.0
    df["dte"] = (df["exdate"] - df["date"]).dt.days

    df = df.dropna(subset=["impl_volatility"])
    df = df[(df["dte"] > 0) & (df["mid_price"] > 0)]
    return df.reset_index(drop=True)


def load_spot(path: str) -> pd.Series:
    """Load daily spot closes as a date-indexed Series."""
    df = pd.read_csv(Path(path), parse_dates=["date"])
    spot = df.sort_values("date").set_index("date")["close"]
    spot.name = "close"
    return spot


def clean_options(
    path: str,
    spot_path: str | None = None,
    *,
    spot_df: pd.Series | pd.DataFrame | None = None,
    secid: int = 108105,
    chunksize: int = 500_000,
    verbose: bool = True,
) -> pd.DataFrame:
    """Return an analysis-ready SPX options dataset from OptionMetrics CSVs."""
    options_path = Path(path)
    if spot_df is None:
        resolved_spot_path = Path(spot_path) if spot_path is not None else _find_spot_path(options_path)
        raw_spot = pd.read_csv(resolved_spot_path, parse_dates=["date"])
        if "secid" in raw_spot.columns:
            raw_spot = raw_spot.loc[raw_spot["secid"] == secid]
        spot = raw_spot[["date", "close"]].rename(columns={"close": "spot"})
    else:
        spot = _spot_frame(spot_df)
    spot = spot.dropna(subset=["date", "spot"]).drop_duplicates("date").copy()
    spot["date"] = pd.to_datetime(spot["date"])

    header = pd.read_csv(options_path, nrows=0).columns
    optional_cols = ["volume", "open_interest"]
    required_cols = [
        "secid",
        "date",
        "exdate",
        "cp_flag",
        "strike_price",
        "best_bid",
        "best_offer",
        "impl_volatility",
        "delta",
        "gamma",
        "vega",
        "optionid",
    ]
    missing = [col for col in required_cols if col not in header]
    if missing:
        raise ValueError(f"{options_path} is missing required column(s): {', '.join(missing)}")
    usecols = required_cols + [col for col in optional_cols if col in header]
    has_volume = "volume" in usecols
    dtype = {
        "secid": "int32",
        "cp_flag": "category",
        "strike_price": "float64",
        "best_bid": "float32",
        "best_offer": "float32",
        "impl_volatility": "float32",
        "delta": "float32",
        "gamma": "float32",
        "vega": "float32",
        "optionid": "int64",
    }
    if has_volume:
        dtype["volume"] = "float32"
    if "open_interest" in usecols:
        dtype["open_interest"] = "float32"

    dedupe_cols = ["date", "exdate", "strike_price", "cp_flag"]
    total_before = 0
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(options_path, usecols=usecols, dtype=dtype, chunksize=chunksize):
        total_before += len(chunk)
        if "secid" in chunk.columns:
            chunk = chunk.loc[chunk["secid"] == secid].copy()
        if chunk.empty:
            continue

        chunk["date"] = pd.to_datetime(chunk["date"])
        chunk["exdate"] = pd.to_datetime(chunk["exdate"])
        chunk["strike_price"] = chunk["strike_price"].astype(float) / 1000.0
        chunk["mid_price"] = (chunk["best_bid"] + chunk["best_offer"]) / 2.0
        chunk["dte"] = (chunk["exdate"] - chunk["date"]).dt.days
        chunk["spread_pct"] = (chunk["best_offer"] - chunk["best_bid"]) / chunk["mid_price"]

        chunk = chunk.merge(spot, on="date", how="inner")
        chunk["moneyness"] = chunk["strike_price"] / chunk["spot"]

        chunk = chunk.loc[
            chunk["impl_volatility"].notna()
            & (chunk["dte"] > 0)
            & (chunk["best_bid"] > 0)
            & (chunk["mid_price"] > 0)
            & (chunk["spread_pct"] <= 0.5)
            & chunk["moneyness"].between(0.85, 1.15, inclusive="both")
            & chunk["dte"].between(7, 90, inclusive="both")
        ].copy()
        if chunk.empty:
            continue
        if not has_volume:
            chunk["volume"] = 0
        chunk = chunk.sort_values(["volume", "optionid"], ascending=[False, True])
        chunk = chunk.drop_duplicates(dedupe_cols, keep="first")
        chunks.append(chunk)

    if chunks:
        cleaned = pd.concat(chunks, ignore_index=True)
    else:
        cleaned = pd.DataFrame(columns=usecols + ["mid_price", "dte", "spread_pct", "spot", "moneyness"])

    if not cleaned.empty:
        cleaned = cleaned.sort_values(["volume", "optionid"], ascending=[False, True])
        cleaned = cleaned.drop_duplicates(dedupe_cols, keep="first")
        cleaned = cleaned.sort_values(["date", "exdate", "strike_price", "cp_flag"]).reset_index(drop=True)

    if verbose:
        print_clean_options_summary(cleaned, total_before, has_volume=has_volume)
    return cleaned


def print_clean_options_summary(options_df: pd.DataFrame, total_before: int, *, has_volume: bool = True) -> None:
    """Print data-quality diagnostics for a cleaned options dataset."""
    total_after = len(options_df)
    print("Clean options summary")
    if options_df.empty:
        print("date_range: <empty>")
    else:
        print(f"date_range: {options_df['date'].min().date()} to {options_df['date'].max().date()}")
    print(f"total_rows_before: {total_before}")
    print(f"total_rows_after: {total_after}")
    print(f"unique_dates: {options_df['date'].nunique() if not options_df.empty else 0}")
    if not has_volume:
        print("warning: volume column not found; duplicate contracts kept by lowest optionid")

    if options_df.empty:
        sparse_dates = pd.Series(dtype=int)
    else:
        sparse_dates = options_df.groupby("date").size().loc[lambda counts: counts < 5]
    print(f"dates_with_fewer_than_5_options: {len(sparse_dates)}")
    for date_value, count in sparse_dates.items():
        print(f"  {date_value.date()}: {int(count)}")


def validate_calibration_windows(
    options_df: pd.DataFrame,
    spot_df: pd.Series | pd.DataFrame,
    start: str,
    end: str,
) -> list[pd.Period]:
    """Warn for months without a usable calibration date of at least 10 options."""
    del spot_df
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts > end_ts:
        raise ValueError("start must be on or before end.")

    options = options_df.copy()
    options["date"] = pd.to_datetime(options["date"])
    counts = options.groupby("date").size()
    usable_dates = counts.loc[counts >= 10].index
    months = pd.period_range(start_ts, end_ts, freq="M")

    gaps: list[pd.Period] = []
    for month in months:
        month_start = max(month.start_time, start_ts)
        month_end = min(month.end_time, end_ts)
        has_usable_date = ((usable_dates >= month_start) & (usable_dates <= month_end)).any()
        if not has_usable_date:
            gaps.append(month)

    if gaps:
        print("Calibration window warning: no usable calibration date (>= 10 options) in:")
        for month in gaps:
            print(f"  {month}")
    else:
        print(
            f"Calibration window check passed: every month from {start_ts.date()} "
            f"to {end_ts.date()} has at least one usable date (>= 10 options)."
        )
    return gaps


def get_iv_surface(options_df: pd.DataFrame, spot_df: pd.Series, date: str) -> pd.DataFrame | None:
    """Return the near-ATM IV surface for one date, or None if too sparse."""
    asof = pd.Timestamp(date)
    try:
        spot = float(spot_df.loc[asof])
    except KeyError:
        return None

    surface = options_df.loc[options_df["date"] == asof].copy()
    if surface.empty:
        return None

    surface["moneyness"] = surface["strike_price"] / spot
    surface = surface.loc[
        surface["moneyness"].between(0.90, 1.10, inclusive="both")
        & surface["dte"].between(7, 90, inclusive="both")
    ].copy()

    if len(surface) < 5:
        return None
    return surface


def get_calibration_window(
    options_df: pd.DataFrame,
    spot_df: pd.Series,
    end_date: str,
    months: int = 6,
) -> pd.DataFrame:
    """Concatenate usable IV surfaces in ``(end_date - months, end_date]``."""
    end = pd.Timestamp(end_date)
    start = end - pd.DateOffset(months=months)
    dates = (
        options_df.loc[(options_df["date"] > start) & (options_df["date"] <= end), "date"]
        .drop_duplicates()
        .sort_values()
    )

    surfaces = []
    for date_value in dates:
        surface = get_iv_surface(options_df, spot_df, str(date_value.date()))
        if surface is None:
            continue
        surface = surface.copy()
        surface["spot"] = float(spot_df.loc[pd.Timestamp(date_value)])
        surfaces.append(surface)

    if not surfaces:
        return pd.DataFrame()
    return pd.concat(surfaces, ignore_index=True)
