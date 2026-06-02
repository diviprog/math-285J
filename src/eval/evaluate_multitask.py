"""Evaluate multi-task SAC checkpoints."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.train_multitask import MultiTaskSAC, make_env, reset_env, seed_everything, step_env


def cvar(values: np.ndarray, alpha: float) -> float:
    """Compute empirical lower-tail CVaR for evaluation returns."""
    cutoff = np.quantile(values, 1.0 - alpha)
    tail = values[values <= cutoff]
    return float(tail.mean()) if len(tail) else float(cutoff)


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


def evaluate(checkpoint: str | Path, n_episodes: int, output_dir: str | Path) -> dict[str, float]:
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
    np.save(output_path / "episode_returns.npy", episode_returns)
    std = float(np.std(episode_returns, ddof=1)) if len(episode_returns) > 1 else 0.0
    summary: dict[str, float] = {
        "mean": float(np.mean(episode_returns)),
        "std": std,
        "CVaR_95": cvar(episode_returns, 0.95),
        "CVaR_99": cvar(episode_returns, 0.99),
        "mean_turnover_underlying": float(np.mean(underlying_turnovers)),
        "mean_turnover_option": float(np.mean(option_turnovers)),
        "sharpe": float(np.mean(episode_returns) / std) if std > 0.0 else float("nan"),
    }
    summary.update(forecast_rmse_by_factor_horizon(all_forecasts, all_targets, int(cfg["H"])))

    with (output_path / "eval_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    return summary


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for checkpoint evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate a multi-task SAC checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint .pt file.")
    parser.add_argument("--n_episodes", type=int, default=100, help="Number of held-out episodes.")
    parser.add_argument("--output_dir", default="results/", help="Directory for eval_summary.csv and episode_returns.npy.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    metrics = evaluate(args.checkpoint, args.n_episodes, args.output_dir)
    for key, value in metrics.items():
        print(f"{key}: {value}")
