"""Evaluation: aggregation, confidence intervals and the no-exploration protocol."""

from __future__ import annotations

import numpy as np

from elevrl.config import Config
from elevrl.env import ElevatorEnv
from elevrl.evaluate import aggregate, evaluate_policy, run_episode, t_critical
from elevrl.policies import make_policy


def test_aggregate_ci() -> None:
    stats = aggregate([1.0, 2.0, 3.0])
    assert stats["mean"] == 2.0
    assert stats["n"] == 3
    assert stats["ci_low"] < stats["mean"] < stats["ci_high"]
    assert t_critical(3) > 0
    assert aggregate([5.0])["std"] == 0.0


def test_run_episode(tiny_config: Config) -> None:
    metrics = run_episode(ElevatorEnv(tiny_config), make_policy("nearest"), 0)
    for key in ("return", "mean_wait", "p95_wait", "abandon_rate", "stops", "steps"):
        assert key in metrics
        assert np.isfinite(metrics[key])
    assert metrics["steps"] > 0
    assert metrics["return"] <= 0


def test_evaluate_policy_seeds(tiny_config: Config) -> None:
    evaluation = evaluate_policy(tiny_config, "random", (0, 1, 2), 1)
    assert set(evaluation["per_seed"]) == {"0", "1", "2"}
    assert evaluation["metrics"]["return"]["n"] == 3
    assert evaluation["metrics"]["return"]["ci_low"] <= evaluation["metrics"]["return"]["mean"]


def test_eval_does_not_explore(tiny_config: Config) -> None:
    import dataclasses

    from elevrl.agents import make_agent

    env = ElevatorEnv(tiny_config)
    env.reset(seed=0)
    agent = make_agent(tiny_config, env, "tabular", seed=0)
    agent.cfg = dataclasses.replace(agent.cfg, epsilon_start=1.0, epsilon_end=1.0)
    state = agent.encode(env)
    assert all(agent.act(state, explore=False) == agent.act(state, explore=False) for _ in range(5))
