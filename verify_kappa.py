"""Verify kappa_position reward shaping for FactorPortfolioHedgingEnv."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs.portfolio_env import FactorPortfolioHedgingEnv


def _toy_paths() -> tuple[np.ndarray, np.ndarray]:
    spot_path = np.array([100.0, 101.0, 99.5, 100.5], dtype=np.float64)
    beta_path = np.tile(np.array([0.20, -0.05, -0.08, 0.03, 0.02], dtype=np.float64), (len(spot_path), 1))
    return spot_path, beta_path


def zero_action_episode() -> None:
    spot_path, beta_path = _toy_paths()
    env = FactorPortfolioHedgingEnv(spot_path=spot_path, beta_path=beta_path, kappa_position=0.05)
    env.reset()
    total_penalty = 0.0
    done = False
    while not done:
        _, _, terminated, truncated, _ = env.step(np.zeros(2, dtype=np.float32))
        total_penalty += 0.05 * (env.h_underlying**2 + env.h_option**2)
        done = bool(terminated or truncated)
    print(f"zero-action terminal pnl: {env.pnl:.12f}")
    print(f"zero-action summed pos_penalties: {total_penalty:.12f}")
    print(f"zero-action penalty is zero: {np.isclose(total_penalty, 0.0)}")


def manual_position_step() -> None:
    spot_path, beta_path = _toy_paths()
    env_penalty = FactorPortfolioHedgingEnv(spot_path=spot_path, beta_path=beta_path, kappa_position=0.05)
    env_plain = FactorPortfolioHedgingEnv(spot_path=spot_path, beta_path=beta_path, kappa_position=0.0)
    env_penalty.reset()
    env_plain.reset()
    for env in (env_penalty, env_plain):
        env.h_underlying = 3.0
        env.h_option = 4.0
    _, reward_penalty, _, _, _ = env_penalty.step(np.zeros(2, dtype=np.float32))
    _, reward_plain, _, _, _ = env_plain.step(np.zeros(2, dtype=np.float32))
    expected_diff = 0.05 * (3.0**2 + 4.0**2)
    actual_diff = reward_plain - reward_penalty
    print(f"manual reward with kappa=0.05: {reward_penalty:.12f}")
    print(f"manual reward with kappa=0.0: {reward_plain:.12f}")
    print(f"manual reward diff: {actual_diff:.12f} (expected {expected_diff:.12f})")
    print(f"manual diff matches expected: {np.isclose(actual_diff, expected_diff)}")


def old_checkpoint_make_env() -> None:
    import torch

    from src.agents.train_multitask import make_env

    ckpt_path = ROOT / "checkpoints" / "multitask_lambda00_H5_step1000000.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(ckpt["config"])
    env = make_env(cfg)
    print(f"kappa from old checkpoint cfg: {env.kappa_position} (expected 0.0)")


if __name__ == "__main__":
    zero_action_episode()
    manual_position_step()
    old_checkpoint_make_env()
