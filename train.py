"""End-to-end synthetic Heston hedging pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from agents import train_sac
from evaluate import evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate SAC for synthetic Heston option hedging.")
    parser.add_argument("--fast", action="store_true", help="Use 50k training steps for quick sanity checks.")
    parser.add_argument("--steps", type=int, default=None, help="Override total SAC training steps.")
    parser.add_argument("--eval-episodes", type=int, default=500, help="Number of held-out synthetic episodes.")
    parser.add_argument("--seed", type=int, default=123, help="Training seed.")
    parser.add_argument("--eval-seed", type=int, default=10_000, help="First deterministic held-out episode seed.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/sac_heston"), help="Model checkpoint path.")
    parser.add_argument("--plot", type=Path, default=Path("results.png"), help="Output cumulative P&L plot.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    total_steps = args.steps if args.steps is not None else (50_000 if args.fast else 200_000)
    print(f"Training SAC on synthetic Heston hedging environment for {total_steps:,} steps")
    train_sac(total_timesteps=total_steps, seed=args.seed, checkpoint_path=args.checkpoint)
    print("\nEvaluating SAC, BS delta, and no-hedge policies on held-out synthetic paths")
    evaluate(
        checkpoint_path=args.checkpoint,
        n_episodes=args.eval_episodes,
        seed=args.eval_seed,
        results_path=args.plot,
    )


if __name__ == "__main__":
    main()
