"""Comparable JIVR portfolio hedging baselines for multitask SAC evaluation."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from src.agents.train_multitask import make_env, reset_env, seed_everything, step_env

DEFAULT_CHECKPOINT = "checkpoints/multitask_lambda00_H5_step1000000.pt"
SUMMARY_COLUMNS = [
    "method",
    "cvar95",
    "vrr",
    "mean_pnl",
    "std_pnl",
    "mean",
    "std",
    "CVaR_95",
    "CVaR_99",
    "mean_turnover_underlying",
    "mean_turnover_option",
    "sharpe",
    "forecast_rmse_factor0_h1",
    "forecast_rmse_factor1_h1",
    "forecast_rmse_factor2_h1",
    "forecast_rmse_factor3_h1",
    "forecast_rmse_factor4_h1",
    "forecast_rmse_factor0_h5",
    "forecast_rmse_factor1_h5",
    "forecast_rmse_factor2_h5",
    "forecast_rmse_factor3_h5",
    "forecast_rmse_factor4_h5",
    "forecast_rmse_factor0_hH",
    "forecast_rmse_factor1_hH",
    "forecast_rmse_factor2_hH",
    "forecast_rmse_factor3_hH",
    "forecast_rmse_factor4_hH",
    "dm_random_walk",
    "dm_ar1",
    "dm_var1",
]


def no_hedge(obs: np.ndarray, env: Any) -> np.ndarray:
    """Return the zero action: no underlying or hedge-option rebalancing."""
    return np.zeros(env.action_space.shape, dtype=np.float32)


def bs_delta_only(obs: np.ndarray, env: Any) -> np.ndarray:
    """Return a one-step Black-Scholes delta-neutralizing hedge action.

    FactorPortfolioHedgingEnv already computes Black-Scholes Greeks and exposes
    current net delta as obs[0], so this policy uses that instead of duplicating
    the Black-Scholes implementation here. The option hedge leg is left at zero.
    """
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    action[0] = -float(np.asarray(obs, dtype=np.float64).reshape(-1)[0])
    return np.clip(action, env.action_space.low, env.action_space.high).astype(np.float32)


bs_delta = bs_delta_only


def _finite_difference_hedge_greeks(env: Any) -> np.ndarray:
    """Approximate hedge-option delta/gamma/vega if the env lacks _hedge_greeks."""
    t = int(getattr(env, "t"))
    s0 = float(env.spot_path[t])
    if s0 <= 0.0:
        raise ValueError("Cannot finite-difference hedge greeks with non-positive spot.")

    bump = 0.01 * s0
    original_spot = float(env.spot_path[t])
    original_value = float(env._hedge_option_value(t))
    try:
        env.spot_path[t] = original_spot + bump
        up_value = float(env._hedge_option_value(t))
        env.spot_path[t] = max(original_spot - bump, 1e-8)
        down_value = float(env._hedge_option_value(t))
    finally:
        env.spot_path[t] = original_spot

    delta = (up_value - down_value) / (2.0 * bump)
    gamma = (up_value - 2.0 * original_value + down_value) / (bump * bump)
    return np.array([delta, gamma, np.nan], dtype=np.float64)


def _get_hedge_greeks(env: Any) -> tuple[np.ndarray, str]:
    if hasattr(env, "_hedge_greeks"):
        return np.asarray(env._hedge_greeks(env.t), dtype=np.float64), "env._hedge_greeks"
    return _finite_difference_hedge_greeks(env), "finite_difference"


def bs_delta_gamma(obs: np.ndarray, env: Any) -> np.ndarray:
    """Return trades that target zero net delta and zero net gamma."""
    obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1)
    net_delta = float(obs_arr[0])
    net_gamma = float(obs_arr[1])
    action = np.zeros(env.action_space.shape, dtype=np.float32)

    try:
        hedge_greeks, path = _get_hedge_greeks(env)
        bs_delta_gamma.greeks_path = path
        hedge_delta = float(hedge_greeks[0])
        hedge_gamma = float(hedge_greeks[1])
        if not np.isfinite(hedge_gamma) or abs(hedge_gamma) <= 1e-12:
            bs_delta_gamma.fallback_count += 1
            action[0] = -net_delta
            action[1] = 0.0
        else:
            units_needed = -net_gamma / hedge_gamma
            action[1] = units_needed
            action[0] = -(net_delta + units_needed * hedge_delta)
    except Exception:
        bs_delta_gamma.fallback_count += 1
        action[0] = -net_delta
        action[1] = 0.0

    return np.clip(action, env.action_space.low, env.action_space.high).astype(np.float32)


bs_delta_gamma.fallback_count = 0
bs_delta_gamma.greeks_path = "unknown"


def _load_eval_config(checkpoint_path: str | Path) -> dict[str, Any]:
    """Load the exact env config saved in the multitask SAC checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    return dict(checkpoint["config"])


def _cvar_pnl(values: np.ndarray, alpha: float) -> float:
    """Compute lower-tail CVaR on terminal PnL, matching RL eval CSV sign."""
    cutoff = np.quantile(values, 1.0 - alpha)
    tail = values[values <= cutoff]
    return float(tail.mean()) if len(tail) else float(cutoff)


def _cvar95_worst_loss(values: np.ndarray) -> float:
    """Mean loss in the worst 5% of terminal losses, where loss = -pnl."""
    sorted_pnl = np.sort(np.asarray(values, dtype=np.float64))
    n_tail = max(1, int(0.05 * len(sorted_pnl)))
    return float(-np.mean(sorted_pnl[:n_tail]))


def _nan_dm_results(message: str) -> list[dict[str, Any]]:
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


def run_policy(
    name: str,
    policy: Callable[[np.ndarray, Any], np.ndarray],
    cfg: dict[str, Any],
    num_episodes: int,
    seed: int,
) -> dict[str, Any]:
    """Run one baseline policy on the same env construction path as RL eval."""
    pnls: list[float] = []
    underlying_turnovers: list[float] = []
    option_turnovers: list[float] = []
    if hasattr(policy, "fallback_count"):
        policy.fallback_count = 0

    for episode in range(int(num_episodes)):
        env = make_env(cfg, episode_seed=int(seed) + episode)
        obs = reset_env(env)
        done = False
        info: dict[str, Any] = {"pnl": 0.0}

        while not done:
            action = policy(obs, env)
            obs, _, done, info = step_env(env, action, int(cfg["H"]))

        pnls.append(float(info.get("pnl", np.nan)))
        underlying_turnovers.append(float(info.get("turnover_underlying", np.nan)))
        # If a future env omits turnover_option from info, add it in env.step
        # so baselines and RL evaluation can share the same metric.
        option_turnovers.append(float(info.get("turnover_option", np.nan)))

    fallback_count = int(getattr(policy, "fallback_count", 0))
    greeks_path = str(getattr(policy, "greeks_path", "N/A"))
    print(f"{name}: hedge_greeks_path={greeks_path}, fallback_count={fallback_count}")

    episode_returns = np.asarray(pnls, dtype=np.float64)
    np.save(ROOT / "results" / "baselines" / f"{name}_episode_returns.npy", episode_returns)
    std = float(np.std(episode_returns, ddof=1)) if len(episode_returns) > 1 else 0.0
    mean = float(np.mean(episode_returns))
    nan_rmse = {col: float("nan") for col in SUMMARY_COLUMNS if col.startswith("forecast_rmse_")}

    row: dict[str, Any] = {
        "method": name,
        "cvar95": _cvar95_worst_loss(episode_returns),
        "vrr": float("nan"),
        "mean_pnl": mean,
        "std_pnl": std,
        "mean": mean,
        "std": std,
        "CVaR_95": _cvar_pnl(episode_returns, 0.95),
        "CVaR_99": _cvar_pnl(episode_returns, 0.99),
        "mean_turnover_underlying": float(np.nanmean(underlying_turnovers)),
        "mean_turnover_option": float(np.nanmean(option_turnovers)),
        "sharpe": float(mean / std) if std > 0.0 else float("nan"),
        "dm_random_walk": _nan_dm_results("Forecast RMSE/DM metrics are not defined for non-forecasting baselines."),
        "dm_ar1": _nan_dm_results("Forecast RMSE/DM metrics are not defined for non-forecasting baselines."),
        "dm_var1": _nan_dm_results("Forecast RMSE/DM metrics are not defined for non-forecasting baselines."),
    }
    row.update(nan_rmse)
    return row


def write_summary(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write baseline summary with RL eval CSV columns plus method."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, float("nan")) for col in SUMMARY_COLUMNS})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run comparable JIVR baseline evaluations.")
    parser.add_argument("--num_episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", default="results/baselines/eval_summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(int(args.seed))
    cfg = _load_eval_config(args.checkpoint)
    cfg["seed"] = int(args.seed)

    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        run_policy("no_hedge", no_hedge, cfg, int(args.num_episodes), int(args.seed)),
        run_policy("bs_delta_only", bs_delta_only, cfg, int(args.num_episodes), int(args.seed)),
        run_policy("bs_delta_gamma", bs_delta_gamma, cfg, int(args.num_episodes), int(args.seed)),
    ]
    write_summary(rows, output_path)

    for row in rows:
        method = row["method"]
        mean_pnl = row["mean_pnl"]
        std_pnl = row["std_pnl"]
        cvar_95 = row["CVaR_95"]
        sharpe = row["sharpe"]
        option_turnover = row["mean_turnover_option"]
        rmse_h5 = row["forecast_rmse_factor0_h5"]
        print(
            f"{method}: "
            f"mean_pnl={mean_pnl:.6f}, "
            f"std_pnl={std_pnl:.6f}, "
            f"CVaR_95={cvar_95:.6f}, "
            f"sharpe={sharpe:.6f}, "
            f"mean_turnover_option={option_turnover:.6f}, "
            f"forecast_rmse_factor0_h5={rmse_h5}"
        )
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
