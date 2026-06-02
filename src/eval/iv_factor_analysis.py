"""Extract PCA factors from a daily SPX implied-volatility surface."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller
from tabulate import tabulate


OPTIONS_FILE = Path("options_data.csv")
SECURITY_FILE = Path("security_prices.csv")
FIGURES_DIR = Path("figures")

MONEYNESS_BINS = np.array([0.85, 0.90, 0.925, 0.95, 0.975, 1.00, 1.025, 1.05, 1.075, 1.10, 1.15])
MATURITY_BINS = np.array([7, 14, 30, 60, 90])
MONEYNESS_TOL = 0.03
DTE_TOL = 10
MIN_GRID_COVERAGE = 0.80
N_FACTORS = 5
N_SCREE_COMPONENTS = 15
CSV_CHUNKSIZE = 750_000


def require_inputs() -> None:
    """Verify that the expected local options and security CSVs exist."""
    missing = [str(path) for path in (OPTIONS_FILE, SECURITY_FILE) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required input file(s): "
            + ", ".join(missing)
            + ". Place options_data.csv and security_prices.csv in the current directory."
        )


def print_dataset_overview() -> None:
    """Print the option dataset date coverage."""
    require_inputs()
    option_dates = pd.read_csv(OPTIONS_FILE, usecols=["date"], parse_dates=["date"])["date"]
    trading_days = option_dates.dt.normalize().nunique()
    start = option_dates.min().date()
    end = option_dates.max().date()
    print(f"Dataset date range: {start} to {end}; trading days: {trading_days}")


def load_and_clean_data() -> pd.DataFrame:
    """Load and filter raw option records for PCA surface construction."""
    security = pd.read_csv(SECURITY_FILE, parse_dates=["date"])
    security = security[["date", "close"]].drop_duplicates(subset=["date"])

    available_cols = pd.read_csv(OPTIONS_FILE, nrows=0).columns
    wanted_cols = [
        "date",
        "exdate",
        "strike_price",
        "best_bid",
        "best_offer",
        "impl_volatility",
        "volume",
        "forward_price",
    ]
    usecols = [col for col in wanted_cols if col in available_cols]
    required_cols = {"date", "exdate", "strike_price", "best_bid", "best_offer", "impl_volatility", "volume"}
    missing_cols = sorted(required_cols - set(usecols))
    if missing_cols:
        raise ValueError(f"options_data.csv is missing required column(s): {', '.join(missing_cols)}")

    dtype = {
        "strike_price": "float64",
        "best_bid": "float32",
        "best_offer": "float32",
        "impl_volatility": "float32",
        "volume": "float32",
    }
    if "forward_price" in usecols:
        dtype["forward_price"] = "float64"

    cleaned_chunks = []
    for chunk in pd.read_csv(
        OPTIONS_FILE,
        usecols=usecols,
        dtype=dtype,
        parse_dates=["date", "exdate"],
        chunksize=CSV_CHUNKSIZE,
    ):
        chunk["strike_price"] = chunk["strike_price"] / 1000.0
        chunk["mid_price"] = (chunk["best_bid"] + chunk["best_offer"]) / 2.0
        chunk["dte"] = (chunk["exdate"] - chunk["date"]).dt.days
        chunk = chunk.merge(security, on="date", how="left")

        if "forward_price" in chunk.columns:
            forward = chunk["forward_price"].where(chunk["forward_price"].notna(), chunk["close"])
        else:
            forward = chunk["close"]
        chunk["moneyness"] = chunk["strike_price"] / forward

        keep = (
            chunk["impl_volatility"].notna()
            & (chunk["impl_volatility"] > 0)
            & (chunk["dte"] > 0)
            & (chunk["mid_price"] > 0)
            & (chunk["volume"] != 0)
            & (chunk["best_bid"] != 0)
            & chunk["moneyness"].notna()
            & np.isfinite(chunk["moneyness"])
            & (chunk["moneyness"] >= MONEYNESS_BINS.min() - MONEYNESS_TOL)
            & (chunk["moneyness"] <= MONEYNESS_BINS.max() + MONEYNESS_TOL)
            & (chunk["dte"] <= MATURITY_BINS.max() + DTE_TOL)
        )
        cleaned_chunk = chunk.loc[keep, ["date", "impl_volatility", "dte", "moneyness"]].copy()
        if not cleaned_chunk.empty:
            cleaned_chunk["impl_volatility"] = cleaned_chunk["impl_volatility"].astype("float32")
            cleaned_chunk["dte"] = cleaned_chunk["dte"].astype("int16")
            cleaned_chunk["moneyness"] = cleaned_chunk["moneyness"].astype("float32")
            cleaned_chunks.append(cleaned_chunk)

    if not cleaned_chunks:
        raise ValueError("No option rows survived cleaning and grid-range filtering.")

    cleaned = pd.concat(cleaned_chunks, ignore_index=True)
    cleaned.sort_values(["date", "dte", "moneyness"], inplace=True)
    print(f"Step 1 complete: loaded and cleaned {len(cleaned):,} option rows.")
    return cleaned


def build_daily_iv_surface(options: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[float, int]]]:
    """Map cleaned options onto a daily moneyness-by-maturity IV grid."""
    cell_labels = [(float(m), int(t)) for m in MONEYNESS_BINS for t in MATURITY_BINS]
    rows = []
    dates = []

    for date, day in options.groupby("date", sort=True):
        moneyness = day["moneyness"].to_numpy(dtype=float)
        dte = day["dte"].to_numpy(dtype=float)
        iv = day["impl_volatility"].to_numpy(dtype=float)
        row = []

        for m_node, t_node in cell_labels:
            within = (np.abs(moneyness - m_node) <= MONEYNESS_TOL) & (np.abs(dte - t_node) <= DTE_TOL)
            if not np.any(within):
                row.append(np.nan)
                continue
            distances = np.sqrt((moneyness[within] - m_node) ** 2 + (dte[within] - t_node) ** 2)
            closest_local_idx = int(np.argmin(distances))
            row.append(iv[within][closest_local_idx])

        rows.append(row)
        dates.append(date)

    surface = pd.DataFrame(rows, index=pd.DatetimeIndex(dates, name="date"), columns=pd.MultiIndex.from_tuples(cell_labels))
    min_non_nan = int(np.ceil(MIN_GRID_COVERAGE * len(cell_labels)))
    surface = surface.loc[surface.notna().sum(axis=1) >= min_non_nan].sort_index()
    dates_survived = len(surface)

    surface = surface.ffill(limit=3)
    before_cols = surface.shape[1]
    surface = surface.dropna(axis=1, how="any")
    cells_dropped = before_cols - surface.shape[1]

    if surface.empty:
        raise ValueError("No usable IV surface remains after coverage filtering and forward-fill.")

    retained_labels = [(float(m), int(t)) for m, t in surface.columns.to_list()]
    print(f"Step 2 complete: {dates_survived:,} dates survived; {cells_dropped:,} cells were dropped.")
    return surface, retained_labels


def fit_pca(surface: pd.DataFrame) -> tuple[PCA, pd.DataFrame, list[tuple[float, int]]]:
    """Fit PCA to standardized IV surface cells and save factor scores."""
    if surface.shape[0] < N_FACTORS or surface.shape[1] < N_FACTORS:
        raise ValueError(
            f"PCA requires at least {N_FACTORS} dates and {N_FACTORS} cells; got {surface.shape[0]} dates "
            f"and {surface.shape[1]} cells."
        )

    means = surface.mean(axis=0)
    stds = surface.std(axis=0, ddof=0).replace(0, np.nan)
    zero_std = int(stds.isna().sum())
    if zero_std:
        surface = surface.loc[:, stds.notna()]
        means = surface.mean(axis=0)
        stds = surface.std(axis=0, ddof=0)
        print(f"Step 3 note: dropped {zero_std:,} zero-variance cells before PCA.")
    retained_labels = [(float(m), int(t)) for m, t in surface.columns.to_list()]

    x = (surface - means) / stds
    pca = PCA()
    scores = pca.fit_transform(x.to_numpy())

    make_scree_plot(pca)

    factors = pd.DataFrame(
        scores[:, :N_FACTORS],
        index=surface.index,
        columns=[f"beta_{i}" for i in range(1, N_FACTORS + 1)],
    )
    factors.reset_index().to_csv("iv_factors.csv", index=False)
    print("Step 3 complete: PCA fit, scree plot saved, and iv_factors.csv written.")
    return pca, factors, retained_labels


def make_scree_plot(pca: PCA) -> None:
    """Save a PCA scree plot."""
    FIGURES_DIR.mkdir(exist_ok=True)
    explained = pca.explained_variance_ratio_ * 100.0
    n_plot = min(N_SCREE_COMPONENTS, len(explained))
    components = np.arange(1, n_plot + 1)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.bar(components, explained[:n_plot], color="#4C78A8", alpha=0.85)
    ax1.axvline(N_FACTORS, color="#D62728", linestyle="--", linewidth=1.5)
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Variance explained (%)")
    ax1.set_xticks(components)

    ax2 = ax1.twinx()
    ax2.plot(components, np.cumsum(explained)[:n_plot], color="#F58518", marker="o", linewidth=2)
    ax2.set_ylabel("Cumulative variance explained (%)")
    ax2.set_ylim(0, 105)

    ax1.set_title("PCA Scree Plot — SPX IV Surface")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pca_scree.png", dpi=200)
    plt.close(fig)


def validate_autocorrelation(factors: pd.DataFrame) -> pd.DataFrame:
    """Compute autocorrelation and stationarity diagnostics for factor scores."""
    results = []

    for col in factors.columns:
        series = factors[col].dropna()
        lb = acorr_ljungbox(series, lags=[1, 5, 10, 22], return_df=True)
        adf_stat, adf_pvalue, *_ = adfuller(series, autolag="AIC")
        ar1_coef = fit_ar1(series)
        half_life = mean_reversion_half_life(ar1_coef)
        learnable = ar1_coef > 0.05 and lb.loc[1, "lb_pvalue"] < 0.05 and adf_pvalue < 0.05

        results.append(
            {
                "Factor": col.replace("beta_", "beta_"),
                "AR(1) coef": ar1_coef,
                "Half-life (days)": half_life,
                "LB p-val (lag 1)": float(lb.loc[1, "lb_pvalue"]),
                "LB p-val (lag 5)": float(lb.loc[5, "lb_pvalue"]),
                "LB p-val (lag 10)": float(lb.loc[10, "lb_pvalue"]),
                "LB p-val (lag 22)": float(lb.loc[22, "lb_pvalue"]),
                "ADF stat": float(adf_stat),
                "ADF p-val": float(adf_pvalue),
                "Learnable?": "YES" if learnable else "NO",
            }
        )

    make_acf_pacf_plot(factors)
    print("Step 4 complete: autocorrelation diagnostics computed and ACF/PACF figure saved.")
    return pd.DataFrame(results)


def fit_ar1(series: pd.Series) -> float:
    """Fit an AR(1) coefficient by least squares."""
    y = series.iloc[1:].to_numpy(dtype=float)
    x_lag = series.iloc[:-1].to_numpy(dtype=float)
    x = np.column_stack([np.ones_like(x_lag), x_lag])
    _, coef = np.linalg.lstsq(x, y, rcond=None)[0]
    return float(coef)


def mean_reversion_half_life(ar1_coef: float) -> float:
    """Convert an AR(1) coefficient to mean-reversion half-life."""
    abs_coef = abs(ar1_coef)
    if abs_coef <= 0 or np.isclose(abs_coef, 1.0):
        return np.inf
    return float(-np.log(2.0) / np.log(abs_coef))


def make_acf_pacf_plot(factors: pd.DataFrame) -> None:
    """Save ACF and PACF plots for PCA factor scores."""
    fig, axes = plt.subplots(N_FACTORS, 2, figsize=(14, 18))
    beta_labels = ["β₁", "β₂", "β₃", "β₄", "β₅"]

    for i, col in enumerate(factors.columns[:N_FACTORS]):
        series = factors[col].dropna()
        max_lags = min(40, max(1, len(series) // 2 - 1))
        plot_acf(series, lags=max_lags, ax=axes[i, 0], zero=True)
        plot_pacf(series, lags=max_lags, ax=axes[i, 1], zero=True, method="ywm")
        axes[i, 0].set_title(f"{beta_labels[i]} ACF")
        axes[i, 1].set_title(f"{beta_labels[i]} PACF")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "factor_acf.png", dpi=200)
    plt.close(fig)


def print_summary(results: pd.DataFrame) -> None:
    """Print the factor learnability summary table."""
    display_cols = [
        "Factor",
        "AR(1) coef",
        "Half-life (days)",
        "LB p-val (lag 1)",
        "LB p-val (lag 5)",
        "ADF p-val",
        "Learnable?",
    ]
    display = results[display_cols].copy()
    display["Factor"] = [f"beta_{i}" for i in range(1, len(display) + 1)]

    float_cols = [col for col in display.columns if col not in {"Factor", "Learnable?"}]
    for col in float_cols:
        display[col] = display[col].map(format_float)

    print(tabulate(display, headers="keys", tablefmt="grid", showindex=False))

    n_learnable = int((results["Learnable?"] == "YES").sum())
    if n_learnable == N_FACTORS:
        verdict = "VERDICT: All 5 factors are learnable. Proceed with dual-head architecture."
    elif 2 <= n_learnable <= 4:
        verdict = f"VERDICT: {n_learnable}/5 factors are learnable. Forecasting head viable for learnable factors only."
    else:
        verdict = "VERDICT: Fewer than 2 factors are learnable. Revisit forecasting target choice."
    print(verdict)
    print("Step 5 complete: summary table and verdict printed.")


def format_float(value: float) -> str:
    """Format diagnostic floats for compact console tables."""
    if np.isinf(value):
        return "inf"
    if np.isnan(value):
        return "nan"
    return f"{value:.4f}"


def save_factor_loading_heatmaps(pca: PCA, retained_labels: list[tuple[float, int]]) -> None:
    """Save heatmaps of PCA loadings over the retained IV grid."""
    full_shape = (len(MONEYNESS_BINS), len(MATURITY_BINS))
    label_to_position = {(float(m), int(t)): (i, j) for i, m in enumerate(MONEYNESS_BINS) for j, t in enumerate(MATURITY_BINS)}

    loadings = pca.components_[:N_FACTORS]
    vmax = float(np.nanmax(np.abs(loadings)))
    vmax = vmax if vmax > 0 else 1.0

    fig, axes = plt.subplots(1, N_FACTORS, figsize=(22, 5), constrained_layout=True)
    beta_labels = ["β₁", "β₂", "β₃", "β₄", "β₅"]

    for factor_idx, ax in enumerate(axes):
        grid = np.full(full_shape, np.nan)
        for loading_value, label in zip(loadings[factor_idx], retained_labels):
            if label not in label_to_position:
                continue
            i, j = label_to_position[label]
            grid[i, j] = loading_value

        im = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"{beta_labels[factor_idx]} loading")
        ax.set_xticks(np.arange(len(MATURITY_BINS)))
        ax.set_xticklabels(MATURITY_BINS)
        ax.set_yticks(np.arange(len(MONEYNESS_BINS)))
        ax.set_yticklabels([f"{m:.3g}" for m in MONEYNESS_BINS])
        ax.set_xlabel("DTE")
        if factor_idx == 0:
            ax.set_ylabel("Moneyness")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.savefig(FIGURES_DIR / "factor_loadings.png", dpi=200)
    plt.close(fig)
    print("Step 6 complete: factor loading heatmaps saved.")


def main() -> None:
    """Run the full IV-factor PCA analysis workflow."""
    print_dataset_overview()
    for style in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid", "ggplot"):
        try:
            plt.style.use(style)
            break
        except OSError:
            continue
    FIGURES_DIR.mkdir(exist_ok=True)

    options = load_and_clean_data()
    surface, retained_labels = build_daily_iv_surface(options)
    pca, factors, retained_labels = fit_pca(surface)
    results = validate_autocorrelation(factors)
    print_summary(results)
    save_factor_loading_heatmaps(pca, retained_labels)


if __name__ == "__main__":
    main()
