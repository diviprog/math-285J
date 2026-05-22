"""SAC training utilities for the Heston hedging environment."""

from __future__ import annotations

from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from heston_env import HestonHedgingEnv


def make_env(seed: int = 0):
    def _factory():
        return Monitor(HestonHedgingEnv(seed=seed))

    return _factory


def train_sac(
    total_timesteps: int = 200_000,
    seed: int = 123,
    checkpoint_path: str | Path = "checkpoints/sac_heston",
) -> SAC:
    """Train and save a stable-baselines3 SAC agent with an MLP policy."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    env = DummyVecEnv([make_env(seed)])
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=100_000,
        learning_starts=2_000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        verbose=1,
        seed=seed,
    )
    model.learn(total_timesteps=total_timesteps, progress_bar=True)
    model.save(checkpoint_path)
    env.close()
    return model


def load_sac(checkpoint_path: str | Path = "checkpoints/sac_heston") -> SAC:
    return SAC.load(str(checkpoint_path))
