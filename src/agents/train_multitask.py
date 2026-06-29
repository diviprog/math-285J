# Change audit:
# make_env kwargs: no position penalty -> kappa_position from env config, defaulting to 0.0.
# train logging: device only -> device plus kappa_position value.
"""Multi-task SAC training with shared LSTM hedging and beta forecasting."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs.portfolio_env import FactorPortfolioHedgingEnv as PortfolioEnv
from src.envs.portfolio_env import OptionSpec


LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0
EPS = 0.000001
DEFAULT_AR1_COEFFS = (0.9467, 0.7506, 0.7481, 0.7791, 0.2424)
DEFAULT_BETA_STD_WARMUP_STEPS = 10000
BETA_COLUMN_CANDIDATES = (
    ("beta_level", "beta_term", "beta_skew", "beta_smile", "beta_smirk"),
    ("beta_1", "beta_2", "beta_3", "beta_4", "beta_5"),
)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config and normalize sectioned research configs."""
    with Path(path).open("r") as f:
        cfg = yaml.safe_load(f)
    return normalize_config(cfg)


def normalize_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Flatten sectioned configs into the legacy training dictionary."""
    if not {"env", "agent", "training", "eval"}.issubset(cfg):
        return cfg

    agent = dict(cfg.get("agent", {}))
    training = dict(cfg.get("training", {}))
    eval_cfg = dict(cfg.get("eval", {}))
    normalized: dict[str, Any] = {
        "env": dict(cfg.get("env", {})),
        "seed": cfg.get("seed", training.get("seed", 42)),
        "device": cfg.get("device", training.get("device", "auto")),
        "iv_factors_path": cfg.get("iv_factors_path", "iv_factors.csv"),
        "checkpoint_dir": cfg.get("checkpoint_dir", training.get("checkpoint_dir", "checkpoints/")),
        "log_dir": cfg.get("log_dir", training.get("log_dir", "runs/")),
        "forecast_loss": dict(cfg.get("forecast_loss", {})),
        "eval": eval_cfg,
    }
    normalized.update(agent)
    normalized.update(training)
    return normalized


def _resolve_path(path: str | Path) -> Path:
    """Resolve paths relative to the current working directory or repo root."""
    candidate = Path(path)
    if candidate.exists():
        return candidate
    root_candidate = ROOT / candidate
    if root_candidate.exists():
        return root_candidate
    fallback = ROOT / candidate.name
    return fallback if fallback.exists() else candidate


def _load_beta_history(path: str | Path) -> np.ndarray:
    """Load five IV factor columns from a CSV file."""
    factor_path = _resolve_path(path)
    if not factor_path.exists():
        raise FileNotFoundError(f"IV-factor file not found: {path}")
    data = np.genfromtxt(factor_path, delimiter=",", names=True, dtype=np.float64, encoding=None)
    names = data.dtype.names or ()
    for columns in BETA_COLUMN_CANDIDATES:
        if all(col in names for col in columns):
            return np.column_stack([np.asarray(data[col], dtype=np.float64) for col in columns])
    raise ValueError(f"Could not find five beta columns in {factor_path}; saw columns {names}.")


def _forecast_loss_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read forecast-loss settings with proposal defaults."""
    loss_cfg = dict(cfg.get("forecast_loss", {}))
    loss_cfg.setdefault("ar1_coeffs", list(DEFAULT_AR1_COEFFS))
    loss_cfg.setdefault("beta_std_warmup_steps", DEFAULT_BETA_STD_WARMUP_STEPS)
    loss_cfg.setdefault("beta_std_override", None)
    return loss_cfg


def _factor_weights(ar1_coeffs: Any) -> np.ndarray:
    """Compute normalized inverse-persistence factor weights."""
    coeffs = np.asarray(ar1_coeffs, dtype=np.float64)
    if coeffs.shape != (5,):
        raise ValueError(f"forecast_loss.ar1_coeffs must have shape (5,), got {coeffs.shape}.")
    raw_weights = 1.0 - coeffs
    if np.any(raw_weights < 0.0) or raw_weights.sum() <= 0.0:
        raise ValueError("forecast_loss.ar1_coeffs must produce positive inverse-persistence weights.")
    return (raw_weights / raw_weights.sum()).astype(np.float32)


def _beta_std_from_override(beta_std_override: Any) -> np.ndarray | None:
    """Validate an optional fixed beta standard-deviation override."""
    if beta_std_override is None:
        return None
    beta_std = np.asarray(beta_std_override, dtype=np.float64)
    if beta_std.shape != (5,):
        raise ValueError(f"forecast_loss.beta_std_override must have shape (5,), got {beta_std.shape}.")
    return np.clip(beta_std, 1e-6, None).astype(np.float32)


def _beta_std_from_history(path: str | Path) -> np.ndarray:
    """Use the configured IV factor history as a fixed beta-std reference."""
    beta_history = _load_beta_history(path)
    return np.clip(np.std(beta_history, axis=0), 1e-6, None).astype(np.float32)


def _forecast_loss(
    beta_hat: torch.Tensor,
    beta_true: torch.Tensor,
    beta_std_t: torch.Tensor,
    factor_weights_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standardized, per-factor weighted forecast MSE."""
    std = beta_std_t.unsqueeze(0).unsqueeze(-1)
    beta_hat_std = beta_hat / std
    beta_true_std = beta_true / std
    sq_err = (beta_hat_std - beta_true_std) ** 2
    per_factor_mse = sq_err.mean(dim=(0, 2))
    return (factor_weights_t * per_factor_mse).sum(), per_factor_mse


def _sample_beta_path(beta_history: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """Sample or tile a contiguous beta path for one episode."""
    history = np.asarray(beta_history, dtype=np.float64)
    if history.ndim != 2 or history.shape[1] != 5:
        raise ValueError(f"Expected beta history with shape (n, 5), got {history.shape}.")
    if len(history) >= length:
        start = int(rng.integers(0, len(history) - length + 1))
        return history[start : start + length].copy()
    repeats = int(np.ceil(length / len(history)))
    return np.tile(history, (repeats, 1))[:length].copy()


def _simulate_spot_path(length: int, env_cfg: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """Simulate a geometric Brownian spot path for the portfolio environment."""
    start_spot = float(env_cfg.get("start_spot", 100.0))
    dt = float(env_cfg.get("dt", 1 / 252))
    mu = float(env_cfg.get("spot_mu", 0.0))
    sigma = float(env_cfg.get("spot_vol", 0.20))
    returns = (mu - 0.5 * sigma * sigma) * dt + sigma * np.sqrt(dt) * rng.normal(size=length - 1)
    return start_spot * np.exp(np.concatenate([[0.0], np.cumsum(returns)]))


def _option_spec(row: dict[str, Any]) -> OptionSpec:
    """Build an option specification from a config mapping."""
    return OptionSpec(
        moneyness=float(row["moneyness"]),
        dte=int(row["dte"]),
        cp_flag=str(row.get("cp_flag", "C")),
        quantity=float(row.get("quantity", 1.0)),
    )


def _future_betas(beta_path: np.ndarray, t: int, H: int) -> np.ndarray:
    """Return the H-step-ahead beta target in factor-by-horizon layout."""
    start = int(t) + 1
    idx = np.arange(start, start + int(H))
    idx = np.minimum(idx, len(beta_path) - 1)
    return np.asarray(beta_path, dtype=np.float64)[idx].T.copy()


def reset_env(env: PortfolioEnv) -> np.ndarray:
    """Reset a Gym/Gymnasium-style environment and return the observation."""
    reset_out = env.reset()
    return np.asarray(reset_out[0] if isinstance(reset_out, tuple) else reset_out, dtype=np.float32)


def step_env(env: PortfolioEnv, action: np.ndarray, H: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
    """Step an environment and attach forecast targets plus turnover."""
    step_out = env.step(action)
    if len(step_out) == 5:
        next_obs, reward, terminated, truncated, info = step_out
        done = bool(terminated or truncated)
    else:
        next_obs, reward, done, info = step_out
    info = dict(info)
    info["future_betas"] = _future_betas(env.beta_path, env.t, H)
    info["turnover"] = float(info.get("turnover_underlying", 0.0)) + float(info.get("turnover_option", 0.0))
    return np.asarray(next_obs, dtype=np.float32), float(reward), bool(done), info


def make_env(cfg: dict[str, Any], seed: int | None = None, episode_seed: int | None = None) -> PortfolioEnv:
    """Construct one seeded portfolio hedging environment from config."""
    env_seed = int(episode_seed if episode_seed is not None else (seed if seed is not None else cfg["seed"]))
    env_cfg = cfg.get("env", {})
    rng = np.random.default_rng(env_seed)
    path_length = int(env_cfg.get("T", 60)) + 1
    beta_path = _sample_beta_path(_load_beta_history(cfg["iv_factors_path"]), path_length, rng)
    spot_path = _simulate_spot_path(path_length, env_cfg, rng)
    book = tuple(_option_spec(row) for row in env_cfg.get("book", [])) or None
    hedge_option = _option_spec(env_cfg.get("hedge_option", {"moneyness": 1.0, "dte": 45, "cp_flag": "C", "quantity": 1.0}))
    kwargs: dict[str, Any] = {
        "spot_path": spot_path,
        "beta_path": beta_path,
        "hedge_option": hedge_option,
        "underlying_cost_bps": float(env_cfg.get("underlying_cost_bps", env_cfg.get("c_S", 0.0001) * 10_000.0)),
        "option_cost_bps": float(env_cfg.get("option_cost_bps", env_cfg.get("c_delta", 0.0005) * 10_000.0)),
        "kappa_position": float(env_cfg.get("kappa_position", 0.0)),
    }
    if book is not None:
        kwargs["book"] = book
    return PortfolioEnv(**kwargs)


class ReplayBuffer:
    """Circular numpy replay buffer for SAC plus beta forecast targets."""

    def __init__(self, capacity: int, obs_dim: int, action_dim: int, H: int):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        self.future_betas = np.zeros((self.capacity, 5, int(H)), dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(self, obs: np.ndarray, action: np.ndarray, reward: float, next_obs: np.ndarray, done: bool, future_betas: np.ndarray) -> None:
        self.obs[self.pos] = np.asarray(obs, dtype=np.float32)
        self.actions[self.pos] = np.asarray(action, dtype=np.float32).reshape(-1)
        self.rewards[self.pos, 0] = float(reward)
        self.next_obs[self.pos] = np.asarray(next_obs, dtype=np.float32)
        self.dones[self.pos, 0] = float(done)
        self.future_betas[self.pos] = np.asarray(future_betas, dtype=np.float32).reshape(5, -1)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        idx = np.random.randint(0, self.size, size=int(batch_size))
        return (
            torch.as_tensor(self.obs[idx], device=device),
            torch.as_tensor(self.actions[idx], device=device),
            torch.as_tensor(self.rewards[idx], device=device),
            torch.as_tensor(self.next_obs[idx], device=device),
            torch.as_tensor(self.dones[idx], device=device),
            torch.as_tensor(self.future_betas[idx], device=device),
        )


class SharedLSTMEncoder(nn.Module):
    """Shared LSTM encoder used by actor, critics, and forecast head."""

    def __init__(self, input_dim: int, hidden_size: int = 256, lstm_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_size, lstm_layers, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        out, _ = self.lstm(x)
        return out[:, -1, :]


class Actor(nn.Module):
    """Squashed Gaussian SAC actor with action bounds."""

    def __init__(self, encoder: SharedLSTMEncoder, hidden_size: int, action_dim: int, action_low: np.ndarray, action_high: np.ndarray):
        super().__init__()
        self.encoder = encoder
        self.net = nn.Sequential(nn.Linear(hidden_size, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.mean = nn.Linear(256, action_dim)
        self.log_std = nn.Linear(256, action_dim)
        self.register_buffer("action_scale", torch.as_tensor((action_high - action_low) / 2.0, dtype=torch.float32))
        self.register_buffer("action_bias", torch.as_tensor((action_high + action_low) / 2.0, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.net(self.encoder(obs))
        mean = self.mean(z)
        log_std = self.log_std(z).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self(obs)
        std = log_std.exp()
        dist = Normal(mean, std)
        x = dist.rsample()
        y = torch.tanh(x)
        action = y * self.action_scale + self.action_bias
        log_prob = dist.log_prob(x) - torch.log(self.action_scale * (1.0 - y.pow(2)) + EPS)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        deterministic = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, deterministic


class Critic(nn.Module):
    """SAC critic network sharing the sequence encoder."""

    def __init__(self, encoder: SharedLSTMEncoder, hidden_size: int, action_dim: int):
        super().__init__()
        self.encoder = encoder
        self.q = nn.Sequential(
            nn.Linear(hidden_size + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        z = self.encoder(obs)
        return self.q(torch.cat([z, action], dim=-1))


class ForecastHead(nn.Module):
    """Auxiliary head forecasting future IV surface factors."""

    def __init__(self, encoder: SharedLSTMEncoder, hidden_size: int, H: int):
        super().__init__()
        self.H = int(H)
        self.net = nn.Sequential(nn.Linear(hidden_size, 128), nn.ReLU(), nn.Linear(128, 5 * self.H))

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        return self.net(encoded).reshape(-1, 5, self.H)


class MultiTaskSAC(nn.Module):
    """Multi-task SAC module with shared hedging and forecasting features."""

    def __init__(self, obs_dim: int, action_dim: int, action_low: np.ndarray, action_high: np.ndarray, cfg: dict[str, Any]):
        super().__init__()
        hidden_size = int(cfg["hidden_size"])
        layers = int(cfg["lstm_layers"])
        self.encoder = SharedLSTMEncoder(obs_dim, hidden_size, layers)
        self.actor = Actor(self.encoder, hidden_size, action_dim, action_low, action_high)
        self.critic1 = Critic(self.encoder, hidden_size, action_dim)
        self.critic2 = Critic(self.encoder, hidden_size, action_dim)
        self.forecast_head = ForecastHead(self.encoder, hidden_size, int(cfg["H"]))
        assert self.actor.encoder is self.critic1.encoder
        assert self.actor.encoder is self.critic2.encoder

    @torch.no_grad()
    def act(self, obs: np.ndarray, device: torch.device, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        action, _, mean_action = self.actor.sample(obs_t)
        chosen = mean_action if deterministic else action
        return chosen.cpu().numpy()[0]


def soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    """Polyak-average parameters from source into target."""
    with torch.no_grad():
        for source_param, target_param in zip(source.parameters(), target.parameters()):
            target_param.data.mul_(1.0 - tau).add_(source_param.data, alpha=tau)


def cvar(values: list[float], alpha: float = 0.95) -> float:
    """Compute empirical lower-tail CVaR for episode returns."""
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=np.float64)
    cutoff = np.quantile(arr, 1.0 - alpha)
    tail = arr[arr <= cutoff]
    return float(tail.mean()) if len(tail) else float(cutoff)


def save_checkpoint(path: Path, model: MultiTaskSAC, target1: Critic, target2: Critic, log_alpha: torch.Tensor, cfg: dict[str, Any], step: int) -> None:
    """Persist model, target critics, entropy state, and config."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "target_critic1": target1.state_dict(),
            "target_critic2": target2.state_dict(),
            "log_alpha": log_alpha.detach().cpu(),
            "config": cfg,
            "step": int(step),
        },
        path,
    )


def train(cfg: dict[str, Any]) -> None:
    """Train the multi-task SAC agent according to a normalized config."""
    seed = int(cfg["seed"])
    seed_everything(seed)
    device_name = str(cfg.get("device", "auto")).lower()
    if device_name == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    elif device_name == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device_name == "mps":
        mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        device = torch.device("mps" if mps_available else "cpu")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}", flush=True)
    print(f"kappa_position: {float(cfg.get('env', {}).get('kappa_position', 0.0))}", flush=True)

    forecast_loss_cfg = _forecast_loss_config(cfg)
    factor_weights = _factor_weights(forecast_loss_cfg["ar1_coeffs"])
    factor_weights_t = torch.tensor(factor_weights, dtype=torch.float32, device=device)
    beta_std_from_override = forecast_loss_cfg["beta_std_override"] is not None
    beta_std = _beta_std_from_override(forecast_loss_cfg["beta_std_override"])
    beta_std_source = "override" if beta_std_from_override else "online (warmup)"
    if beta_std is None:
        beta_std = np.ones(5, dtype=np.float32)
    beta_std_t = torch.tensor(beta_std, dtype=torch.float32, device=device)
    beta_std_warmup_steps = int(forecast_loss_cfg["beta_std_warmup_steps"])
    print(f"beta_std source: {beta_std_source}", flush=True)
    print(f"beta_std values: {beta_std_t.detach().cpu().tolist()}", flush=True)

    env = make_env(cfg, seed=seed)
    obs = reset_env(env)
    obs_dim = env.observation_space.shape[0]
    action_dim = int(np.prod(env.action_space.shape))
    action_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    action_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)

    model = MultiTaskSAC(obs_dim, action_dim, action_low, action_high, cfg).to(device)
    target_encoder = SharedLSTMEncoder(obs_dim, int(cfg["hidden_size"]), int(cfg["lstm_layers"])).to(device)
    target_critic1 = Critic(target_encoder, int(cfg["hidden_size"]), action_dim).to(device)
    target_critic2 = Critic(target_encoder, int(cfg["hidden_size"]), action_dim).to(device)
    target_encoder.load_state_dict(model.encoder.state_dict())
    target_critic1.load_state_dict(model.critic1.state_dict())
    target_critic2.load_state_dict(model.critic2.state_dict())
    assert model.actor.encoder is model.critic1.encoder
    assert model.actor.encoder is model.critic2.encoder

    buffer = ReplayBuffer(int(cfg["replay_buffer_size"]), obs_dim, action_dim, int(cfg["H"]))
    actor_optimizer = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.actor.net.parameters()) + list(model.actor.mean.parameters()) + list(model.actor.log_std.parameters()),
        lr=float(cfg["lr_actor"]),
    )
    critic_optimizer = torch.optim.Adam(
        list(model.encoder.parameters()) + list(model.critic1.q.parameters()) + list(model.critic2.q.parameters()),
        lr=float(cfg["lr_critic"]),
    )
    forecast_optimizer = torch.optim.Adam(model.forecast_head.parameters(), lr=float(cfg["lr_forecast"]))
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    alpha_optimizer = torch.optim.Adam([log_alpha], lr=float(cfg["lr_actor"]))
    target_entropy = -float(action_dim)
    smoke_test = bool(cfg.get("smoke_test", False))
    writer = None if smoke_test else SummaryWriter(str(cfg["log_dir"]))

    episode_reward = 0.0
    episode_returns: list[float] = []
    episode_turnovers: list[float] = []
    current_info: dict[str, Any] = {"turnover": 0.0}
    n_steps = int(cfg["n_steps"])
    batch_size = int(cfg["batch_size"])
    gamma = float(cfg["gamma"])
    tau = float(cfg["tau"])
    lambda_forecast = float(cfg["lambda_forecast"])
    latest_logging: dict[str, float] = {}
    beta_std_samples: list[np.ndarray] | None = None if beta_std_from_override else []

    for step in range(1, n_steps + 1):
        if buffer.size < batch_size:
            action = env.action_space.sample()
        else:
            action = model.act(obs, device=device, deterministic=False)

        next_obs, reward, done, info = step_env(env, action, int(cfg["H"]))
        done = bool(done)
        buffer.add(obs, action, float(reward), next_obs, done, info["future_betas"])
        if beta_std_samples is not None and step <= beta_std_warmup_steps:
            beta_std_samples.append(np.asarray(info["future_betas"], dtype=np.float32).T.reshape(-1, 5))
            warmup_betas = np.concatenate(beta_std_samples, axis=0)
            beta_std_t = torch.tensor(np.clip(np.std(warmup_betas, axis=0), 1e-6, None), dtype=torch.float32, device=device)
            if step == beta_std_warmup_steps:
                beta_std_samples = None
        obs = next_obs
        episode_reward += float(reward)
        current_info = info

        if done:
            episode_returns.append(episode_reward)
            episode_turnovers.append(float(current_info.get("turnover", 0.0)))
            if writer is not None:
                writer.add_scalar("episode/reward", episode_reward, step)
                writer.add_scalar("episode/turnover", float(current_info.get("turnover", 0.0)), step)
                writer.add_scalar("risk/CVaR_95", cvar(episode_returns[-100:], 0.95), step)
            env = make_env(cfg, episode_seed=seed + step)
            obs = reset_env(env)
            episode_reward = 0.0

        if buffer.size >= batch_size:
            batch = buffer.sample(batch_size, device)
            obs_b, action_b, reward_b, next_obs_b, done_b, future_betas_b = batch

            with torch.no_grad():
                next_action, next_log_prob, _ = model.actor.sample(next_obs_b)
                q1_next = target_critic1(next_obs_b, next_action)
                q2_next = target_critic2(next_obs_b, next_action)
                alpha = log_alpha.exp()
                q_next = torch.min(q1_next, q2_next) - alpha * next_log_prob
                target_q = reward_b + (1.0 - done_b) * gamma * q_next

            q1 = model.critic1(obs_b, action_b)
            q2 = model.critic2(obs_b, action_b)
            critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic_optimizer.param_groups[0]["params"], max_norm=1.0)
            critic_optimizer.step()

            sampled_action, log_prob, _ = model.actor.sample(obs_b)
            q_pi = torch.min(model.critic1(obs_b, sampled_action), model.critic2(obs_b, sampled_action))
            actor_loss = (log_alpha.exp().detach() * log_prob - q_pi).mean()
            encoded = model.encoder(obs_b)
            forecast = model.forecast_head(encoded)
            forecast_loss, per_factor_mse_std = _forecast_loss(forecast, future_betas_b.detach(), beta_std_t, factor_weights_t)
            total_actor_loss = actor_loss + lambda_forecast * forecast_loss

            actor_optimizer.zero_grad()
            forecast_optimizer.zero_grad()
            total_actor_loss.backward()
            all_actor_params = actor_optimizer.param_groups[0]["params"] + forecast_optimizer.param_groups[0]["params"]
            torch.nn.utils.clip_grad_norm_(all_actor_params, max_norm=1.0)
            actor_optimizer.step()
            forecast_optimizer.step()

            alpha_loss = -(log_alpha * (log_prob.detach() + target_entropy)).mean()
            alpha_optimizer.zero_grad()
            alpha_loss.backward()
            torch.nn.utils.clip_grad_norm_([log_alpha], max_norm=1.0)
            alpha_optimizer.step()

            soft_update(model.critic1, target_critic1, tau)
            soft_update(model.critic2, target_critic2, tau)

            latest_logging = {
                "loss/critic": float(critic_loss.detach().cpu()),
                "loss/actor": float(actor_loss.detach().cpu()),
                "loss/hedge": float(actor_loss.detach().cpu()),
                "loss/forecast_mse": float(forecast_loss.detach().cpu()),
                "loss/forecast": float(forecast_loss.detach().cpu()),
                "forecast/weighted_mse": float(forecast_loss.detach().cpu()),
                "entropy/alpha": float(log_alpha.exp().detach().cpu()),
            }
            for i, value in enumerate(per_factor_mse_std.detach().cpu().numpy(), start=1):
                latest_logging[f"forecast/mse_beta{i}_std"] = float(value)

            log_interval = 100 if smoke_test else 1000
            if step % log_interval == 0:
                rmse = torch.sqrt(forecast_loss.detach()).item()
                per_factor = torch.sqrt(torch.mean((forecast.detach() - future_betas_b) ** 2, dim=(0, 2))).cpu().numpy()
                if writer is not None:
                    writer.add_scalar("loss/critic", latest_logging["loss/critic"], step)
                    writer.add_scalar("loss/actor", latest_logging["loss/actor"], step)
                    writer.add_scalar("loss/forecast_mse", latest_logging["loss/forecast_mse"], step)
                    writer.add_scalar("forecast/rmse_overall", rmse, step)
                    writer.add_scalar("forecast/weighted_mse", latest_logging["forecast/weighted_mse"], step)
                    writer.add_scalar("entropy/alpha", latest_logging["entropy/alpha"], step)
                    for i, value in enumerate(per_factor):
                        writer.add_scalar(f"forecast/rmse_factor_{i}", float(value), step)
                    for i in range(1, 6):
                        writer.add_scalar(f"forecast/mse_beta{i}_std", latest_logging[f"forecast/mse_beta{i}_std"], step)
                if smoke_test:
                    print(
                        "step {step} | loss/hedge: {hedge:.6f} | loss/forecast: {forecast_loss:.6f} | "
                        "forecast/weighted_mse: {weighted:.6f} | forecast/mse_beta1_std: {b1:.6f} | "
                        "forecast/mse_beta2_std: {b2:.6f} | forecast/mse_beta3_std: {b3:.6f} | "
                        "forecast/mse_beta4_std: {b4:.6f} | forecast/mse_beta5_std: {b5:.6f}".format(
                            step=step,
                            hedge=latest_logging["loss/hedge"],
                            forecast_loss=latest_logging["loss/forecast"],
                            weighted=latest_logging["forecast/weighted_mse"],
                            b1=latest_logging["forecast/mse_beta1_std"],
                            b2=latest_logging["forecast/mse_beta2_std"],
                            b3=latest_logging["forecast/mse_beta3_std"],
                            b4=latest_logging["forecast/mse_beta4_std"],
                            b5=latest_logging["forecast/mse_beta5_std"],
                        ),
                        flush=True,
                    )

        if not smoke_test and step % 100000 == 0:
            lambda_tag = str(lambda_forecast).replace(".", "")
            path = Path(cfg["checkpoint_dir"]) / f"multitask_lambda{lambda_tag}_H{int(cfg['H'])}_step{step}.pt"
            save_checkpoint(path, model, target_critic1, target_critic2, log_alpha, cfg, step)

    if smoke_test and latest_logging:
        print(
            "step {step} | loss/hedge: {hedge:.6f} | loss/forecast: {forecast_loss:.6f} | "
            "forecast/weighted_mse: {weighted:.6f}".format(
                step=n_steps,
                hedge=latest_logging["loss/hedge"],
                forecast_loss=latest_logging["loss/forecast"],
                weighted=latest_logging["forecast/weighted_mse"],
            ),
            flush=True,
        )
        print(
            "forecast/mse_beta1_std: {b1:.6f} | forecast/mse_beta2_std: {b2:.6f} | "
            "forecast/mse_beta3_std: {b3:.6f} | forecast/mse_beta4_std: {b4:.6f} | "
            "forecast/mse_beta5_std: {b5:.6f}".format(
                b1=latest_logging["forecast/mse_beta1_std"],
                b2=latest_logging["forecast/mse_beta2_std"],
                b3=latest_logging["forecast/mse_beta3_std"],
                b4=latest_logging["forecast/mse_beta4_std"],
                b5=latest_logging["forecast/mse_beta5_std"],
            ),
            flush=True,
        )

        return

    final_path = Path(cfg["checkpoint_dir"]) / f"multitask_lambda{str(lambda_forecast).replace('.', '')}_H{int(cfg['H'])}_step{n_steps}.pt"
    save_checkpoint(final_path, model, target_critic1, target_critic2, log_alpha, cfg, n_steps)
    if writer is not None:
        writer.close()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for multi-task SAC training."""
    parser = argparse.ArgumentParser(description="Train multi-task SAC with an auxiliary IV-beta forecast head.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--steps", type=int, default=None, help="Override n_steps from the config.")
    parser.add_argument("--smoke-test", action="store_true", help="Print compact training metrics and skip logs/checkpoints.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config)
    if args.steps is not None:
        config["n_steps"] = int(args.steps)
    if args.smoke_test:
        config["smoke_test"] = True
    train(config)
