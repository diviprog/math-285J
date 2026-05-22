"""Evaluate SAC hedging against BS delta and no-hedge baselines."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agents import load_sac
from baselines import BacktestResult, run_baselines
from heston_env import HestonHedgingEnv


def cvar_95(pnl: np.ndarray) -> float:
    cutoff = np.quantile(pnl, 0.05)
    tail = pnl[pnl <= cutoff]
    return float(np.mean(tail)) if len(tail) else float(cutoff)


def summarize(results: dict[str, BacktestResult], bs_name: str = "BS delta") -> dict[str, dict[str, float]]:
    bs_var = float(np.var(results[bs_name].pnl, ddof=1))
    summary: dict[str, dict[str, float]] = {}
    for name, result in results.items():
        var = float(np.var(result.pnl, ddof=1))
        summary[name] = {
            "VRR": 1.0 - var / bs_var if bs_var > 0 else np.nan,
            "CVaR 95%": cvar_95(result.pnl),
            "Mean P&L": float(np.mean(result.pnl)),
            "Std P&L": float(np.std(result.pnl, ddof=1)),
            "Turnover": float(np.mean(result.turnover)),
        }
    return summary


def print_results_table(summary: dict[str, dict[str, float]]) -> None:
    headers = ["Strategy", "VRR", "CVaR 95%", "Mean P&L", "Std P&L", "Turnover"]
    print("\n" + " | ".join(f"{h:>12}" for h in headers))
    print("-" * 87)
    for name, metrics in summary.items():
        print(
            f"{name:>12} | "
            f"{metrics['VRR']:>12.4f} | "
            f"{metrics['CVaR 95%']:>12.4f} | "
            f"{metrics['Mean P&L']:>12.4f} | "
            f"{metrics['Std P&L']:>12.4f} | "
            f"{metrics['Turnover']:>12.4f}"
        )


def evaluate_sac_episode(model, seed: int) -> tuple[float, float]:
    env = HestonHedgingEnv(episode_seed=seed)
    obs, _ = env.reset()
    terminated = False
    truncated = False
    info = {"pnl": 0.0, "turnover": 0.0}
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
    return float(info["pnl"]), float(info["turnover"])


def evaluate(
    checkpoint_path: str | Path = "checkpoints/sac_heston",
    n_episodes: int = 500,
    seed: int = 10_000,
    results_path: str | Path = "results.png",
):
    model = load_sac(checkpoint_path)
    seeds = np.arange(seed, seed + n_episodes)
    rows = np.array([evaluate_sac_episode(model, int(s)) for s in seeds], dtype=np.float64)
    results = run_baselines(n_episodes=n_episodes, seed=seed)
    results = {
        "SAC": BacktestResult("SAC", rows[:, 0], rows[:, 1], np.cumsum(rows[:, 0])),
        **results,
    }
    summary = summarize(results)
    print_results_table(summary)
    plot_cumulative_pnl(results, results_path)
    return summary, results


def plot_cumulative_pnl(results: dict[str, BacktestResult], output_path: str | Path = "results.png") -> None:
    output_path = Path(output_path)
    plt.figure(figsize=(10, 6))
    for name, result in results.items():
        plt.plot(result.cumulative_pnl, label=name, linewidth=1.8)
    plt.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    plt.title("Cumulative terminal P&L across held-out Heston episodes")
    plt.xlabel("Held-out episode")
    plt.ylabel("Cumulative P&L")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()
    print(f"\nSaved cumulative P&L plot to {output_path}")


if __name__ == "__main__":
    evaluate()
