"""Evaluation on separate episodes, without exploration, with seed-level CIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import Config
from .env import ElevatorEnv
from .policies import Policy, make_policy

EVAL_SEED_BASE = 2_000_000
TRAIN_SEED_BASE = 1_000_000

METRICS: tuple[str, ...] = (
    "return",
    "mean_wait",
    "p95_wait",
    "max_wait",
    "abandon_rate",
    "mean_ride",
    "stops_per_pax",
    "wait_per_arrival",
    "fairness",
    "served",
    "abandoned",
    "stops",
    "wait_cost",
    "abandon_cost",
    "stop_cost",
)

_T_CRITICAL = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
}


def eval_seed(seed: int, episode: int) -> int:
    return EVAL_SEED_BASE + seed * 1000 + episode


def train_seed(seed: int, episode: int) -> int:
    return TRAIN_SEED_BASE + seed * 1000 + episode


def t_critical(n: int) -> float:
    if n <= 1:
        return 0.0
    df = n - 1
    return _T_CRITICAL.get(df, 1.96)


def aggregate(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    n = len(array)
    mean = float(array.mean()) if n else 0.0
    std = float(array.std(ddof=1)) if n > 1 else 0.0
    half = t_critical(n) * std / np.sqrt(n) if n > 1 else 0.0
    return {
        "mean": mean,
        "std": std,
        "ci_low": mean - float(half),
        "ci_high": mean + float(half),
        "n": float(n),
    }


def run_episode(env: ElevatorEnv, act: Callable[[ElevatorEnv], int], seed: int) -> dict[str, float]:
    """One full episode; ``act`` must be greedy (no exploration)."""
    env.reset(seed=seed)
    steps = 0
    shaped = 0.0
    while True:
        if env.decision is None:
            break
        _, reward, terminated, truncated, _ = env.step(act(env))
        shaped += reward
        steps += 1
        if terminated or truncated:
            break
    metrics = env.metrics()
    metrics["return"] = env.reward_total()
    metrics["shaped_return"] = shaped
    metrics["steps"] = float(steps)
    return metrics


def _slices(results: list[dict[str, float]], seeds: list[int], episodes: int) -> dict[str, Any]:
    per_seed: dict[str, dict[str, float]] = {}
    for index, seed in enumerate(seeds):
        chunk = results[index * episodes : (index + 1) * episodes]
        per_seed[str(seed)] = {
            metric: float(np.mean([row[metric] for row in chunk])) for metric in METRICS
        }
    metrics = {
        metric: aggregate([per_seed[str(seed)][metric] for seed in seeds]) for metric in METRICS
    }
    return {"metrics": metrics, "per_seed": per_seed}


def evaluate_policy(
    cfg: Config, name: str, seeds: tuple[int, ...], episodes: int
) -> dict[str, Any]:
    env = ElevatorEnv(cfg)
    results: list[dict[str, float]] = []
    for seed in seeds:
        policy: Policy = make_policy(name, seed)
        for episode in range(episodes):
            results.append(run_episode(env, policy, eval_seed(seed, episode)))
    out: dict[str, Any] = {"name": name, "kind": "policy", "episodes": episodes, "seeds": list(seeds)}
    out.update(_slices(results, list(seeds), episodes))
    return out


def evaluate_agent(
    cfg: Config, agent: Any, name: str, seeds: tuple[int, ...], episodes: int
) -> dict[str, Any]:
    env = ElevatorEnv(cfg)

    def act(environment: ElevatorEnv) -> int:
        return int(agent.act(agent.encode(environment), explore=False))

    results: list[dict[str, float]] = []
    for seed in seeds:
        for episode in range(episodes):
            results.append(run_episode(env, act, eval_seed(seed, episode)))
    out: dict[str, Any] = {"name": name, "kind": "agent", "episodes": episodes, "seeds": list(seeds)}
    out.update(_slices(results, list(seeds), episodes))
    return out


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
