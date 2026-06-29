"""Precompute IV-factor standard deviations for forecast-loss scaling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


BETA_COLUMNS = ("beta_1", "beta_2", "beta_3", "beta_4", "beta_5")
EXPECTED_RANGES = ((0.01, 0.05), (0.005, 0.03), (0.005, 0.03), (0.005, 0.03), (0.005, 0.03))
PERCENT_SCALE_THRESHOLD = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors_csv", required=True, help="CSV with date,beta_1,...,beta_5 columns.")
    parser.add_argument("--train_end_date", required=True, help="Last training date to include, as YYYY-MM-DD.")
    parser.add_argument("--output", required=True, help="JSON output path.")
    return parser.parse_args()


def compute_beta_std(factors_csv: str | Path, train_end_date: str) -> dict[str, Any]:
    data = np.genfromtxt(
        factors_csv,
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
    )
    names = data.dtype.names or ()
    missing = [column for column in ("date", *BETA_COLUMNS) if column not in names]
    if missing:
        raise ValueError(f"Missing required columns {missing} in {factors_csv}; saw {names}.")

    dates = np.asarray(data["date"], dtype="U10")
    train_mask = dates <= train_end_date
    if not np.any(train_mask):
        raise ValueError(f"No rows found with date <= {train_end_date}.")

    betas = np.column_stack([np.asarray(data[column][train_mask], dtype=np.float64) for column in BETA_COLUMNS])
    if np.nanmedian(np.abs(betas)) > PERCENT_SCALE_THRESHOLD:
        betas = betas / 100.0
    beta_std = np.clip(np.std(betas, axis=0), 1e-6, None)
    range_failures = [
        (column, float(value), low, high)
        for column, value, (low, high) in zip(BETA_COLUMNS, beta_std, EXPECTED_RANGES)
        if not low <= value <= high
    ]
    if range_failures:
        print(f"beta_std values outside expected ranges: {range_failures}")
        print(f"beta column raw values after scale normalization:\n{betas[:5]}")
        print(f"beta column means after scale normalization: {np.mean(betas, axis=0).tolist()}")
    return {
        "beta_std": [float(value) for value in beta_std],
        "computed_from": f"train data through {train_end_date}",
        "n_obs": int(betas.shape[0]),
    }


def main() -> None:
    args = parse_args()
    result = compute_beta_std(args.factors_csv, args.train_end_date)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
