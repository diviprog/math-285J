"""Dry-run the proposal-shaped SPX IV-factor hedging pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.iv_surface import BETA_COLUMNS, build_factor_history_from_csv
from src.data.jivr import calibrate_jivr_fallback, simulate_jivr_paths
from src.envs.portfolio_env import FactorPortfolioHedgingEnv


DEFAULT_OPTIONS = Path("data/linuuavjvzqvzeap.csv")
DEFAULT_SPOT = Path("data/ktt2jj0a8kliafsk.csv")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the dry-run pipeline."""
    parser = argparse.ArgumentParser(description="Run a small real-data-to-JIVR-factor hedging dry run.")
    parser.add_argument("--options", type=Path, default=DEFAULT_OPTIONS, help="OptionMetrics options CSV.")
    parser.add_argument("--spot", type=Path, default=DEFAULT_SPOT, help="SPX security prices CSV.")
    parser.add_argument("--max-dates", type=int, default=30, help="Maximum dates to fit IV factors for.")
    parser.add_argument("--steps", type=int, default=20, help="Number of simulated hedging steps.")
    parser.add_argument("--seed", type=int, default=123, help="Simulation seed.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dry_run"), help="Dry-run output directory.")
    parser.add_argument("--refresh-factors", action="store_true", help="Re-extract IV factors even if a cached dry-run file exists.")
    return parser.parse_args()


def add_returns(factors: pd.DataFrame) -> pd.DataFrame:
    """Add log spot returns to a fitted factor history."""
    factors = factors.sort_values("date").reset_index(drop=True).copy()
    factors["return"] = np.log(factors["spot"]).diff().fillna(0.0)
    return factors


def run_delta_heuristic(env: FactorPortfolioHedgingEnv) -> dict:
    """Run a simple delta-neutral underlying hedge heuristic."""
    obs, _ = env.reset()
    terminated = False
    truncated = False
    info = {}
    rewards = []
    while not (terminated or truncated):
        net_delta = float(obs[0])
        action = np.array([-net_delta, 0.0], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
    return {
        "pnl": float(info["pnl"]),
        "costs": float(info["costs"]),
        "turnover_underlying": float(info["turnover_underlying"]),
        "turnover_option": float(info["turnover_option"]),
        "mean_reward": float(np.mean(rewards)),
        "steps": len(rewards),
    }


def main() -> None:
    """Execute the dry-run factor extraction, simulation, and hedging pipeline."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    factor_path = args.output_dir / "iv_factors.csv"
    print("1) Extracting IV-surface factors from OptionMetrics slice", flush=True)
    if factor_path.exists() and not args.refresh_factors:
        factors = pd.read_csv(factor_path, parse_dates=["date"])
        print(f"   loaded_cached_factors={factor_path}", flush=True)
    else:
        factors = build_factor_history_from_csv(args.options, args.spot, max_dates=args.max_dates)
    if len(factors) < 3:
        raise SystemExit(f"Need at least 3 factor dates for dry-run calibration; found {len(factors)}.")
    if "return" not in factors.columns:
        factors = add_returns(factors)
    factors.to_csv(factor_path, index=False)
    print(f"   fitted_dates={len(factors)}", flush=True)
    print(f"   first_date={factors['date'].iloc[0].date()} last_date={factors['date'].iloc[-1].date()}", flush=True)
    print(f"   median_surface_rmse={factors['rmse'].median():.6f}", flush=True)
    print(f"   wrote={factor_path}", flush=True)

    print("\n2) Calibrating fallback JIVR factor dynamics", flush=True)
    params = calibrate_jivr_fallback(factors)
    print(f"   state_dim={1 + len(BETA_COLUMNS)}", flush=True)
    print(f"   transition_shape={params.transition.shape}", flush=True)
    print(f"   avg_abs_transition={np.mean(np.abs(params.transition)):.6f}", flush=True)

    print("\n3) Simulating joint SPX and IV-factor path", flush=True)
    start = factors.iloc[-1]
    sim = simulate_jivr_paths(
        params,
        start_spot=float(start["spot"]),
        start_beta=start[BETA_COLUMNS].to_numpy(dtype=np.float64),
        n_steps=args.steps,
        n_paths=1,
        seed=args.seed,
    )
    spot_path = sim["spot"][0]
    beta_path = sim["beta"][0]
    sim_df = pd.DataFrame(beta_path, columns=BETA_COLUMNS)
    sim_df.insert(0, "spot", spot_path)
    sim_path = args.output_dir / "simulated_path.csv"
    sim_df.to_csv(sim_path, index=False)
    print(f"   path_steps={args.steps}", flush=True)
    print(f"   start_spot={spot_path[0]:.4f} end_spot={spot_path[-1]:.4f}", flush=True)
    print(f"   wrote={sim_path}", flush=True)

    print("\n4) Running two-instrument portfolio hedging environment", flush=True)
    env = FactorPortfolioHedgingEnv(spot_path=spot_path, beta_path=beta_path)
    result = run_delta_heuristic(env)
    result_path = args.output_dir / "hedging_summary.csv"
    pd.DataFrame([result]).to_csv(result_path, index=False)
    print(f"   obs_shape={env.observation_space.shape}", flush=True)
    print(f"   action_shape={env.action_space.shape}", flush=True)
    print(f"   pnl={result['pnl']:.6f}", flush=True)
    print(f"   costs={result['costs']:.6f}", flush=True)
    print(f"   turnover_underlying={result['turnover_underlying']:.6f}", flush=True)
    print(f"   turnover_option={result['turnover_option']:.6f}", flush=True)
    print(f"   wrote={result_path}", flush=True)

    print("\nDry run complete.", flush=True)


if __name__ == "__main__":
    main()
