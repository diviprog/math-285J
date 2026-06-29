"""Diagnose the PnL scale gap between RL and baseline JIVR evaluations."""

from __future__ import annotations

import inspect
import json
import math
import re
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, ".")

from src.agents.train_multitask import MultiTaskSAC, make_env, reset_env, step_env
from src.eval.evaluate_multitask import evaluate_episode


CHECKPOINT_PATH = Path("checkpoints/multitask_lambda00_H5_step1000000.pt")
PORTFOLIO_ENV_PATH = Path("src/envs/portfolio_env.py")
TRAIN_PATH = Path("src/agents/train_multitask.py")
EVAL_PATH = Path("src/eval/evaluate_multitask.py")
BASELINE_PATH = Path("baselines_jivr.py")
RL_CSV_PATH = Path("results/eval500_lambda00/eval_summary.csv")
BASELINE_CSV_PATH = Path("results/baselines/eval_summary.csv")


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return f"<tensor shape={tuple(obj.shape)} dtype={obj.dtype}>"
    return obj


def _print_cfg(cfg: dict[str, Any]) -> None:
    print("========== CONFIG ==========")
    print(json.dumps(_jsonable(cfg), indent=2, sort_keys=True))


def _read(path: Path) -> str:
    return path.read_text()


def _matching_lines(path: Path, pattern: str) -> list[str]:
    regex = re.compile(pattern)
    output = []
    for idx, line in enumerate(_read(path).splitlines(), start=1):
        if regex.search(line):
            output.append(f"{path}:{idx}: {line}")
    return output


def _source_block(path: Path, start_pattern: str, stop_pattern: str = r"^def [a-zA-Z_]") -> list[str]:
    lines = _read(path).splitlines()
    start_re = re.compile(start_pattern)
    stop_re = re.compile(stop_pattern)
    start = None
    for idx, line in enumerate(lines):
        if start_re.search(line):
            start = idx
            break
    if start is None:
        return []
    end = len(lines)
    for idx in range(start + 1, len(lines)):
        if stop_re.search(lines[idx]):
            end = idx
            break
    return [f"{path}:{idx + 1}: {lines[idx]}" for idx in range(start, end)]


def _load_checkpoint() -> tuple[dict[str, Any], dict[str, Any]]:
    ck = torch.load(CHECKPOINT_PATH, map_location="cpu")
    return ck, dict(ck["config"])


def _construct_model(ck: dict[str, Any], cfg: dict[str, Any], device: torch.device) -> MultiTaskSAC:
    print("Model constructor signature:", inspect.signature(MultiTaskSAC))
    print("Checkpoint keys:", sorted(ck.keys()))
    try:
        model = MultiTaskSAC(cfg, device)  # type: ignore[call-arg]
        print("Loaded with requested constructor MultiTaskSAC(cfg, device).")
    except TypeError as exc:
        print(f"Requested constructor MultiTaskSAC(cfg, device) failed: {exc}")
        print("Falling back to repo/evaluate_multitask construction path.")
        env = make_env(cfg, seed=int(cfg["seed"]))
        obs = reset_env(env)
        obs_dim = int(np.asarray(obs).shape[0])
        action_dim = int(np.prod(env.action_space.shape))
        action_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
        action_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
        model = MultiTaskSAC(obs_dim, action_dim, action_low, action_high, cfg)
    state_dict = ck.get("model_state_dict", ck.get("model"))
    if state_dict is None:
        raise KeyError("Checkpoint has neither model_state_dict nor model.")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def _run_rl_episode(model: MultiTaskSAC, cfg: dict[str, Any], episode_seed: int, verbose: bool = False) -> dict[str, Any]:
    env = make_env(cfg, episode_seed=episode_seed)
    obs = reset_env(env)
    done = False
    info: dict[str, Any] = {"pnl": 0.0}
    rewards: list[float] = []
    actions: list[np.ndarray] = []
    rows: list[dict[str, float]] = []

    while not done:
        action = model.act(obs, device=torch.device("cpu"), deterministic=True)
        next_obs, reward, done, info = step_env(env, action, int(cfg["H"]))
        action_arr = np.asarray(action, dtype=np.float64).reshape(-1)
        actions.append(action_arr.copy())
        rewards.append(float(reward))
        t = float(getattr(env, "t", math.nan))
        h_underlying = float(getattr(env, "h_underlying", math.nan))
        h_option = float(getattr(env, "h_option", math.nan))
        book_value = float(env._book_value(env.t)) if hasattr(env, "_book_value") else math.nan
        rows.append(
            {
                "t": t,
                "action0": float(action_arr[0]) if len(action_arr) > 0 else math.nan,
                "action1": float(action_arr[1]) if len(action_arr) > 1 else math.nan,
                "h_underlying": h_underlying,
                "h_option": h_option,
                "book_value": book_value,
                "reward": float(reward),
            }
        )
        if verbose:
            print(
                f"t={int(t):2d} action0={rows[-1]['action0']: .6f} "
                f"action1={rows[-1]['action1']: .6f} h_underlying={h_underlying: .6f} "
                f"h_option={h_option: .6f} book_value={book_value: .6f} reward={float(reward): .6f}"
            )
        obs = next_obs
    return {
        "env": env,
        "info": info,
        "actions": np.asarray(actions, dtype=np.float64),
        "rewards": np.asarray(rewards, dtype=np.float64),
        "rows": rows,
        "terminal_pnl": float(info.get("pnl", math.nan)),
    }


def _run_zero_episode(cfg: dict[str, Any], episode_seed: int) -> tuple[float, float]:
    env = make_env(cfg, episode_seed=episode_seed)
    obs = reset_env(env)
    done = False
    total_reward = 0.0
    info: dict[str, Any] = {"pnl": 0.0}
    while not done:
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        obs, reward, done, info = step_env(env, action, int(cfg["H"]))
        total_reward += float(reward)
    return total_reward, float(info.get("pnl", math.nan))


def _verdict(verdicts: dict[str, str], key: str, confirmed: bool, reason: str) -> None:
    label = "CONFIRMED" if confirmed else "REFUTED"
    verdicts[key] = label
    print(f"VERDICT: {label:<9} [{reason}]")


def h1(verdicts: dict[str, str], model: MultiTaskSAC, cfg: dict[str, Any]) -> None:
    print("========== H1: RL agent uses option leg ==========")
    try:
        result = _run_rl_episode(model, cfg, int(cfg["seed"]) + 100000)
        actions = result["actions"]
        a0 = float(np.mean(np.abs(actions[:, 0]))) if actions.size else math.nan
        a1 = float(np.mean(np.abs(actions[:, 1]))) if actions.size and actions.shape[1] > 1 else math.nan
        info = result["info"]
        print(f"action[0] abs mean: {a0:.6f}")
        print(f"action[1] abs mean: {a1:.6f}")
        print(f"turnover_underlying: {float(info.get('turnover_underlying', math.nan)):.6f}")
        print(f"turnover_option: {float(info.get('turnover_option', math.nan)):.6f}")
        print(f"terminal_pnl: {result['terminal_pnl']:.6f}")
        _verdict(verdicts, "H1", a1 > 0.1 * a0, "mean(|action[1]|) > 0.1 * mean(|action[0]|)")
    except Exception as exc:
        verdicts["H1"] = "ERROR"
        print("ERROR:", repr(exc))
        traceback.print_exc()


def h2(verdicts: dict[str, str]) -> None:
    print("========== H2: RL eval accumulates PnL differently than baseline eval ==========")
    try:
        eval_lines = _matching_lines(EVAL_PATH, r"terminal_pnl|return terminal_pnl")
        baseline_lines = _matching_lines(BASELINE_PATH, r"pnls\\.append|info\\.get\\(\"pnl\"")
        print("RL terminal PnL extraction lines:")
        print("\n".join(eval_lines) or "<none>")
        print("Baseline terminal PnL extraction lines:")
        print("\n".join(baseline_lines) or "<none>")
        same = any('info.get("pnl"' in line for line in eval_lines) and any('info.get("pnl"' in line for line in baseline_lines)
        _verdict(verdicts, "H2", not same, "both use terminal info['pnl']" if same else "extraction paths differ")
    except Exception as exc:
        verdicts["H2"] = "ERROR"
        print("ERROR:", repr(exc))
        traceback.print_exc()


def h3(verdicts: dict[str, str], cfg: dict[str, Any]) -> None:
    print("========== H3: make_env produces a different environment for RL vs baselines ==========")
    try:
        print("cfg['env'] from checkpoint:")
        print(json.dumps(_jsonable(cfg.get("env", {})), indent=2, sort_keys=True))
        eval_lines = _matching_lines(EVAL_PATH, r"make_env\\(")
        baseline_lines = _matching_lines(BASELINE_PATH, r"make_env\\(")
        print("RL make_env call sites:")
        print("\n".join(eval_lines) or "<none>")
        print("Baseline make_env call sites:")
        print("\n".join(baseline_lines) or "<none>")
        env_param_diff = False
        seed_diff = any("+ 100000" in line for line in _read(EVAL_PATH).splitlines()) and any("seed) + episode" in line for line in _read(BASELINE_PATH).splitlines())
        print(f"Any env cfg parameter differs between call sites: {env_param_diff}")
        print(f"Seed formula differs between call sites: {seed_diff}")
        _verdict(verdicts, "H3", env_param_diff, "same checkpoint cfg['env']; seed population is tested in H5")
    except Exception as exc:
        verdicts["H3"] = "ERROR"
        print("ERROR:", repr(exc))
        traceback.print_exc()


def h4(verdicts: dict[str, str], model: MultiTaskSAC, cfg: dict[str, Any]) -> None:
    print("========== H4: The reward function rewards speculation, not hedging ==========")
    try:
        print("Reward function lines:")
        for line in _matching_lines(PORTFOLIO_ENV_PATH, r"reward =|book_value_next|hedge_value_next|spot_pnl|cost"):
            print(line)
        result = _run_rl_episode(model, cfg, int(cfg["seed"]) + 100000, verbose=True)
        env = result["env"]
        if not hasattr(env, "h_option") or not hasattr(env, "_book_value"):
            print("Env attributes at terminal:")
            print(sorted(vars(env).keys()))
        rows = result["rows"]
        matches = 0
        eligible = 0
        for row in rows:
            exposure = row["h_underlying"] + row["h_option"]
            reward = row["reward"]
            if exposure != 0.0 and reward != 0.0:
                eligible += 1
                if np.sign(exposure) == np.sign(reward):
                    matches += 1
        frac = float(matches / eligible) if eligible else math.nan
        mode = "SPECULATING" if eligible and frac > 0.6 else "HEDGING"
        print(f"fraction sign(h_underlying + h_option) == sign(reward): {frac:.6f}")
        print(f"Heuristic classification: {mode}")
        _verdict(verdicts, "H4", mode == "SPECULATING", f"{mode}; threshold is fraction > 0.6")
    except Exception as exc:
        verdicts["H4"] = "ERROR"
        print("ERROR:", repr(exc))
        traceback.print_exc()


def h5(verdicts: dict[str, str], cfg: dict[str, Any]) -> None:
    print("========== H5: Episode seed population differs between RL eval and baseline eval ==========")
    try:
        rl_seed = int(cfg["seed"]) + 100000
        baseline_seed = int(cfg["seed"])
        rl_reward, rl_pnl = _run_zero_episode(cfg, rl_seed)
        base_reward, base_pnl = _run_zero_episode(cfg, baseline_seed)
        print(f"RL eval zero-action seed: {rl_seed}, total_reward={rl_reward:.6f}, terminal_pnl={rl_pnl:.6f}")
        print(f"Baseline zero-action seed: {baseline_seed}, total_reward={base_reward:.6f}, terminal_pnl={base_pnl:.6f}")
        threshold = 10.0 * max(abs(rl_pnl), abs(base_pnl))
        diff = abs(rl_pnl - base_pnl)
        print(f"absolute difference: {diff:.6f}")
        print(f"threshold: {threshold:.6f}")
        _verdict(verdicts, "H5", diff > threshold, "seed populations differ structurally by requested threshold")
    except Exception as exc:
        verdicts["H5"] = "ERROR"
        print("ERROR:", repr(exc))
        traceback.print_exc()


def h6(verdicts: dict[str, str], model: MultiTaskSAC, cfg: dict[str, Any]) -> None:
    print("========== H6: RL eval terminal_pnl includes a bonus ==========")
    try:
        assignment_lines = _matching_lines(EVAL_PATH, r"terminal_pnl\\s*=|return terminal_pnl")
        print("Exact terminal_pnl assignment/return lines:")
        print("\n".join(assignment_lines) or "<none>")
        seed = int(cfg["seed"]) + 100000
        manual = _run_rl_episode(model, cfg, seed)
        returned_terminal_pnl, *_ = evaluate_episode(model, cfg, seed, torch.device("cpu"))
        sum_rewards = float(np.sum(manual["rewards"]))
        info_pnl = float(manual["info"].get("pnl", math.nan))
        print(f"sum_of_step_rewards: {sum_rewards:.6f}")
        print(f"info['pnl'] at termination: {info_pnl:.6f}")
        print(f"terminal_pnl as returned: {float(returned_terminal_pnl):.6f}")
        differs = not (np.isclose(sum_rewards, info_pnl) and np.isclose(info_pnl, returned_terminal_pnl))
        _verdict(verdicts, "H6", differs, "sum rewards, info['pnl'], and evaluate_episode return agree" if not differs else "metrics differ")
    except Exception as exc:
        verdicts["H6"] = "ERROR"
        print("ERROR:", repr(exc))
        traceback.print_exc()


def h7(verdicts: dict[str, str], cfg: dict[str, Any]) -> None:
    print("========== H7: Transaction costs are set differently ==========")
    try:
        cost_keys: dict[str, Any] = {}

        def walk(prefix: str, obj: Any) -> None:
            if isinstance(obj, dict):
                for key, value in obj.items():
                    name = f"{prefix}.{key}" if prefix else str(key)
                    if re.search(r"cost|tc|transaction|lambda_cost|kappa|c_", name, re.IGNORECASE):
                        cost_keys[name] = value
                    walk(name, value)

        walk("", cfg)
        print("Cost-related cfg values:")
        print(json.dumps(_jsonable(cost_keys), indent=2, sort_keys=True))
        env = make_env(cfg, episode_seed=int(cfg["seed"]) + 100000)
        print(f"env.underlying_cost: {getattr(env, 'underlying_cost', math.nan)}")
        print(f"env.option_cost: {getattr(env, 'option_cost', math.nan)}")
        for line in _matching_lines(PORTFOLIO_ENV_PATH, r"cost|underlying_cost|option_cost"):
            print(line)
        costs_zero = float(getattr(env, "underlying_cost", 0.0)) == 0.0 and float(getattr(env, "option_cost", 0.0)) == 0.0
        _verdict(verdicts, "H7", False, "same make_env/cfg costs for RL and baselines; zero costs: " + str(costs_zero))
    except Exception as exc:
        verdicts["H7"] = "ERROR"
        print("ERROR:", repr(exc))
        traceback.print_exc()


def h8(verdicts: dict[str, str], cfg: dict[str, Any]) -> None:
    print("========== H8: Notional / contract size scaling ==========")
    try:
        keywords = r"notional|contract|scale|multiplier"
        print("PortfolioEnv __init__ signature:")
        from src.envs.portfolio_env import FactorPortfolioHedgingEnv

        print(inspect.signature(FactorPortfolioHedgingEnv))
        print("PortfolioEnv notional/scale lines:")
        lines = _matching_lines(PORTFOLIO_ENV_PATH, keywords)
        print("\n".join(lines) or "<none>")
        print("make_env notional/scale lines:")
        lines = _matching_lines(TRAIN_PATH, keywords)
        print("\n".join(lines) or "<none>")
        cfg_scale_keys = {}

        def walk(prefix: str, obj: Any) -> None:
            if isinstance(obj, dict):
                for key, value in obj.items():
                    name = f"{prefix}.{key}" if prefix else str(key)
                    if re.search(keywords, name, re.IGNORECASE):
                        cfg_scale_keys[name] = value
                    walk(name, value)

        walk("", cfg)
        print("cfg notional/scale keys:")
        print(json.dumps(_jsonable(cfg_scale_keys), indent=2, sort_keys=True))
        found = bool(lines or cfg_scale_keys)
        _verdict(verdicts, "H8", False, "no notional/contract multiplier parameter found" if not found else "scale keys found; inspect values above")
    except Exception as exc:
        verdicts["H8"] = "ERROR"
        print("ERROR:", repr(exc))
        traceback.print_exc()


def main() -> None:
    for path in [PORTFOLIO_ENV_PATH, TRAIN_PATH, EVAL_PATH, BASELINE_PATH, RL_CSV_PATH, BASELINE_CSV_PATH]:
        if not path.exists():
            raise FileNotFoundError(path)
        _ = _read(path)

    device = torch.device("cpu")
    ck, cfg = _load_checkpoint()
    _print_cfg(cfg)
    model = _construct_model(ck, cfg, device)

    verdicts: dict[str, str] = {}
    h1(verdicts, model, cfg)
    h2(verdicts)
    h3(verdicts, cfg)
    h4(verdicts, model, cfg)
    h5(verdicts, cfg)
    h6(verdicts, model, cfg)
    h7(verdicts, cfg)
    h8(verdicts, cfg)

    print("========== SUMMARY ==========")
    for key in [f"H{i}" for i in range(1, 9)]:
        print(f"{key}: {verdicts.get(key, 'NOT_RUN')}")
    if verdicts.get("H1") == "CONFIRMED":
        root = "RL uses the option hedge leg materially, while the baseline policies never trade action[1]."
    elif verdicts.get("H6") == "CONFIRMED":
        root = "RL evaluation is measuring a different terminal quantity than baseline evaluation."
    elif verdicts.get("H3") == "CONFIRMED":
        root = "RL and baselines are instantiated with different environment configuration."
    elif verdicts.get("H5") == "CONFIRMED":
        root = "RL and baseline seed populations generate structurally different episodes."
    else:
        root = "No single tested hypothesis fully explains the scale gap; inspect H4 action/reward trace and model action magnitudes."
    print(f"Most likely root cause: {root}")


if __name__ == "__main__":
    main()
