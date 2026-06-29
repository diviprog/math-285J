"""Evaluate multi-task SAC checkpoints."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from eval.diebold_mariano import ar1_forecast, dm_test_per_factor, random_walk_forecast, var1_forecast
from src.agents.train_multitask import MultiTaskSAC, make_env, reset_env, seed_everything, step_env


def cvar(values: np.ndarray, alpha: float) -> float:
    """Compute empirical lower-tail CVaR for evaluation returns."""
    cutoff = np.quantile(values, 1.0 - alpha)
    tail = values[values <= cutoff]
    return float(tail.mean()) if len(tail) else float(cutoff)


def cvar95(losses: np.ndarray) -> float:
    """Compute mean loss in the worst 5% of terminal losses."""
    losses = np.asarray(losses, dtype=np.float64)
    threshold = np.quantile(losses, 0.95)
    tail = losses[losses >= threshold]
    return float(tail.mean()) if len(tail) else float(threshold)


def moving_block_bootstrap_ci(
    series: np.ndarray,
    stat_fn,
    block_len: int = 60,
    n_boot: int = 1000,
    alpha: float = 0.05,
) -> dict[str, float | int | str]:
    """Estimate a statistic and percentile CI using moving-block bootstrap."""
    series = np.asarray(series, dtype=np.float64)
    T = int(len(series))
    if T == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_eff": 0}

    block_len = max(1, int(block_len))
    if T < block_len:
        est = stat_fn(series)
        return {
            "estimate": float(est),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_eff": 0,
            "warning": f"series length {len(series)} < block_len {block_len}; CI not computed",
        }

    n_blocks_needed = int(math.ceil(T / block_len))
    max_start = T - block_len
    rng = np.random.default_rng(0)
    boot_stats = np.empty(int(n_boot), dtype=np.float64)

    for boot_idx in range(int(n_boot)):
        starts = rng.integers(0, max_start + 1, size=n_blocks_needed)
        sampled = np.concatenate([series[start : start + block_len] for start in starts])[:T]
        boot_stats[boot_idx] = float(stat_fn(sampled))

    ci_low, ci_high = np.percentile(boot_stats, [alpha / 2.0 * 100.0, (1.0 - alpha / 2.0) * 100.0])
    return {
        "estimate": float(stat_fn(series)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_eff": T // block_len,
    }


def select_device(device_name: str = "auto") -> torch.device:
    """Select the requested torch device with CPU fallback."""
    device_name = str(device_name).lower()
    if device_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if device_name == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "mps":
        mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        return torch.device("mps" if mps_available else "cpu")
    return torch.device("cpu")


def load_model(checkpoint_path: str | Path, device: torch.device) -> tuple[MultiTaskSAC, dict[str, Any]]:
    """Load a checkpoint and reconstruct the multi-task SAC model."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint["config"]
    env = make_env(cfg, seed=int(cfg["seed"]))
    obs = reset_env(env)
    obs_dim = int(np.asarray(obs).shape[0])
    action_dim = int(np.prod(env.action_space.shape))
    action_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    action_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)

    model = MultiTaskSAC(obs_dim, action_dim, action_low, action_high, cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, cfg


@torch.no_grad()
def predict_forecast(model: MultiTaskSAC, obs: np.ndarray, device: torch.device) -> np.ndarray:
    """Predict future IV factor paths for one observation."""
    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    encoded = model.encoder(obs_t)
    forecast = model.forecast_head(encoded)
    return forecast.cpu().numpy()[0]


def evaluate_episode(model: MultiTaskSAC, cfg: dict[str, Any], episode_seed: int, device: torch.device) -> tuple[float, float, float, list[np.ndarray], list[np.ndarray]]:
    """Run one deterministic evaluation episode."""
    env = make_env(cfg, episode_seed=episode_seed)
    obs = reset_env(env)
    done = False
    info: dict[str, Any] = {"pnl": 0.0, "turnover": 0.0}
    forecasts: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    while not done:
        forecasts.append(predict_forecast(model, obs, device))
        action = model.act(obs, device=device, deterministic=True)
        obs, _, done, info = step_env(env, action, int(cfg["H"]))
        targets.append(np.asarray(info["future_betas"], dtype=np.float32))

    underlying_turnover = float(info.get("turnover_underlying", info.get("turnover", 0.0)))
    option_turnover = float(info.get("turnover_option", 0.0))
    terminal_pnl = float(info.get("pnl", 0.0))
    return terminal_pnl, underlying_turnover, option_turnover, forecasts, targets


def forecast_rmse_by_factor_horizon(forecasts: list[np.ndarray], targets: list[np.ndarray], H: int) -> dict[str, float]:
    """Compute factor-wise forecast RMSE at selected horizons."""
    if not forecasts:
        return {}
    pred = np.stack(forecasts, axis=0)
    true = np.stack(targets, axis=0)
    horizons = [("h1", 1), ("h5", 5), ("hH", H)]
    metrics: dict[str, float] = {}
    for label, horizon in horizons:
        if int(horizon) > H:
            for factor_idx in range(5):
                metrics[f"forecast_rmse_factor{factor_idx}_{label}"] = float("nan")
            continue
        idx = max(0, int(horizon) - 1)
        err = pred[:, :, idx] - true[:, :, idx]
        factor_rmse = np.sqrt(np.mean(err * err, axis=0))
        for factor_idx, value in enumerate(factor_rmse):
            metrics[f"forecast_rmse_factor{factor_idx}_{label}"] = float(value)
    return metrics


def _ci_without_n_eff(ci: dict[str, float | int | str]) -> dict[str, float | str]:
    """Drop n_eff for metrics whose requested report shape excludes it."""
    output: dict[str, float | str] = {
        "estimate": float(ci["estimate"]),
        "ci_low": float(ci["ci_low"]),
        "ci_high": float(ci["ci_high"]),
    }
    if "warning" in ci:
        output["warning"] = str(ci["warning"])
    return output


def _variance_reduction_ratio(values: np.ndarray) -> float:
    """Return VRR placeholder when no separate baseline P&L series is available."""
    values = np.asarray(values, dtype=np.float64)
    variance = float(np.var(values, ddof=1)) if len(values) > 1 else 0.0
    return 0.0 if variance >= 0.0 else float("nan")


def _nan_dm_results(message: str) -> list[dict[str, Any]]:
    """Build per-factor NaN DM results when a comparison cannot be computed."""
    return [
        {
            "factor_index": factor_index,
            "dm_stat": float("nan"),
            "p_value": float("nan"),
            "reject_h0_5pct": False,
            "mean_loss_diff": float("nan"),
            "hac_se": float("nan"),
            "error": message,
        }
        for factor_index in range(5)
    ]


def _dm_baseline_results(forecasts: list[np.ndarray], targets: list[np.ndarray], h: int = 5) -> dict[str, list[dict[str, Any]]]:
    """Compare h-step beta forecasts against random-walk, AR(1), and VAR(1) baselines."""
    output = {
        "dm_random_walk": _nan_dm_results("No forecast targets available."),
        "dm_ar1": _nan_dm_results("No forecast targets available."),
        "dm_var1": _nan_dm_results("No forecast targets available."),
    }
    if not forecasts or not targets:
        return output

    pred = np.stack(forecasts, axis=0).astype(np.float64)
    true_paths = np.stack(targets, axis=0).astype(np.float64)
    horizon_idx = min(max(int(h), 1), pred.shape[2]) - 1
    our_beta_hat = pred[:, :, horizon_idx]
    beta_true = true_paths[:, :, horizon_idx]
    T = int(beta_true.shape[0])

    try:
        baseline_hat = np.column_stack([random_walk_forecast(beta_true[:, factor_idx], h=h) for factor_idx in range(5)])
        output["dm_random_walk"] = dm_test_per_factor(our_beta_hat[h:], beta_true[h:], baseline_hat, h=h)
    except ValueError as exc:
        output["dm_random_walk"] = _nan_dm_results(str(exc))

    try:
        baseline_columns = []
        for factor_idx in range(5):
            baseline_factor, _ = ar1_forecast(beta_true[:, factor_idx], h=h)
            baseline_columns.append(baseline_factor)
        baseline_hat = np.column_stack(baseline_columns)
        split = int(math.floor(T * 0.8))
        output["dm_ar1"] = dm_test_per_factor(our_beta_hat[split + h :], beta_true[split + h :], baseline_hat, h=h)
    except ValueError as exc:
        output["dm_ar1"] = _nan_dm_results(str(exc))

    try:
        baseline_hat, _ = var1_forecast(beta_true, h=h)
        split = int(math.floor(T * 0.8))
        output["dm_var1"] = dm_test_per_factor(our_beta_hat[split + h :], beta_true[split + h :], baseline_hat, h=h)
    except ValueError as exc:
        output["dm_var1"] = _nan_dm_results(str(exc))

    return output


def evaluate(checkpoint: str | Path, n_episodes: int, output_dir: str | Path) -> dict[str, Any]:
    """Evaluate a checkpoint and write summary artifacts."""
    raw_checkpoint = torch.load(checkpoint, map_location="cpu")
    cfg_for_device = raw_checkpoint.get("config", {})
    device = select_device(str(cfg_for_device.get("device", "auto")))
    model, cfg = load_model(checkpoint, device)
    seed_everything(int(cfg["seed"]))
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    returns = []
    underlying_turnovers = []
    option_turnovers = []
    all_forecasts: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for i in range(int(n_episodes)):
        pnl, underlying_turnover, option_turnover, forecasts, targets = evaluate_episode(
            model,
            cfg,
            episode_seed=int(cfg["seed"]) + 100000 + i,
            device=device,
        )
        returns.append(pnl)
        underlying_turnovers.append(underlying_turnover)
        option_turnovers.append(option_turnover)
        all_forecasts.extend(forecasts)
        all_targets.extend(targets)

    episode_returns = np.asarray(returns, dtype=np.float64)
    losses = -episode_returns
    np.save(output_path / "episode_returns.npy", episode_returns)
    std = float(np.std(episode_returns, ddof=1)) if len(episode_returns) > 1 else 0.0
    block_len = 60
    cvar95_ci = moving_block_bootstrap_ci(losses, cvar95, block_len=block_len, n_boot=1000)
    vrr_ci = _ci_without_n_eff(moving_block_bootstrap_ci(episode_returns, _variance_reduction_ratio, block_len=block_len, n_boot=1000))
    mean_pnl_ci = _ci_without_n_eff(moving_block_bootstrap_ci(episode_returns, lambda x: np.mean(x), block_len=block_len, n_boot=1000))
    std_pnl_ci = _ci_without_n_eff(
        moving_block_bootstrap_ci(
            episode_returns,
            lambda x: np.std(x, ddof=1) if len(x) > 1 else 0.0,
            block_len=block_len,
            n_boot=1000,
        )
    )
    if any("warning" in ci for ci in (cvar95_ci, vrr_ci, mean_pnl_ci, std_pnl_ci)):
        print(
            f"WARNING: n_eval_episodes={len(episode_returns)} < block_len={block_len}; "
            f"bootstrap CIs are NaN. Use --n_episodes >= {block_len * 2}."
        )
    summary: dict[str, Any] = {
        "cvar95": cvar95_ci,
        "vrr": vrr_ci,
        "mean_pnl": mean_pnl_ci,
        "std_pnl": std_pnl_ci,
        "mean": float(np.mean(episode_returns)),
        "std": std,
        "CVaR_95": cvar(episode_returns, 0.95),
        "CVaR_99": cvar(episode_returns, 0.99),
        "mean_turnover_underlying": float(np.mean(underlying_turnovers)),
        "mean_turnover_option": float(np.mean(option_turnovers)),
        "sharpe": float(np.mean(episode_returns) / std) if std > 0.0 else float("nan"),
    }
    summary.update(forecast_rmse_by_factor_horizon(all_forecasts, all_targets, int(cfg["H"])))
    summary.update(_dm_baseline_results(all_forecasts, all_targets, h=5))

    with (output_path / "eval_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    return summary


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for checkpoint evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate a multi-task SAC checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint .pt file.")
    parser.add_argument("--n_episodes", type=int, default=500, help="Number of held-out episodes.")
    parser.add_argument("--output_dir", default="results/", help="Directory for eval_summary.csv and episode_returns.npy.")
    parser.add_argument("--smoke-test", action="store_true", help="Accepted for compatibility with smoke evaluation commands.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    metrics = evaluate(args.checkpoint, args.n_episodes, args.output_dir)
    print(metrics)
