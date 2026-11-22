"""Environment contract, determinism, reward bounds and simulator invariants."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from elevrl.config import Config
from elevrl.env import ElevatorEnv


def _run(env: ElevatorEnv, seed: int, actions: list[int]) -> list[dict[str, object]]:
    env.reset(seed=seed)
    snapshots = [env.snapshot()]
    for action in actions:
        if env.decision is None:
            break
        env.step(action)
        snapshots.append(env.snapshot())
        if env.terminated or env.truncated:
            break
    return snapshots


def test_reset_contract(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    obs, info = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    assert env.action_space.contains(0)
    assert obs.shape == (env.obs_dim,)
    assert "decision" in info
    assert env.decision is not None


def test_step_contract_and_reward_parts(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=1)
    rng = np.random.default_rng(0)
    total = 0.0
    for _ in range(80):
        if env.decision is None:
            break
        action = int(rng.integers(0, env.action_space.n))
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        assert abs(reward) < 2000
        parts = info["reward_parts"]
        assert abs(sum(parts.values()) - reward) < 1e-9
        assert isinstance(terminated, bool) and isinstance(truncated, bool)
        if terminated or truncated:
            break
    assert total < 0
    assert not (env.terminated and env.truncated)


def test_rejects_action_outside_space(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(env.action_space.n)


def test_determinism_by_seed(tiny_config: Config) -> None:
    rng = np.random.default_rng(5)
    actions = [int(rng.integers(0, 2)) for _ in range(200)]
    first = _run(ElevatorEnv(tiny_config), 11, actions)
    second = _run(ElevatorEnv(tiny_config), 11, actions)
    assert first[-1]["t"] == second[-1]["t"]
    assert first[-1]["wait_integral"] == second[-1]["wait_integral"]
    assert first[-1]["served"] == second[-1]["served"]
    other = _run(ElevatorEnv(tiny_config), 12, actions)
    assert other[-1]["wait_integral"] != first[-1]["wait_integral"]


def test_invariants_hold_every_step(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=3)
    rng = np.random.default_rng(3)
    while env.decision is not None:
        env.step(int(rng.integers(0, env.action_space.n)))
        spawned = env.arrival_idx
        onboard = sum(car.load for car in env.cars)
        assert len(env.waiting) + onboard + len(env.served) + len(env.abandoned) == spawned
        for car in env.cars:
            assert 1 <= car.floor <= tiny_config.building.floors
            assert car.load <= tiny_config.building.capacity
            assert all(p.dest == p.dest for p in car.passengers)
        for passenger in env.served:
            assert passenger.exit_floor == passenger.dest
            assert passenger.board_time is not None
            assert passenger.exit_time is not None
            assert passenger.exit_time >= passenger.board_time >= passenger.arrive
        for passenger in env.abandoned:
            assert passenger.assigned is None or passenger.assigned >= 0
        assert env.lower_bound() <= 0
        if env.terminated or env.truncated:
            break


def test_terminates_or_truncates(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=4)
    while env.decision is not None:
        env.step(0)
        if env.terminated or env.truncated:
            break
    assert env.terminated or env.truncated
    assert env.now <= env.horizon + 1e-6


def test_direction_can_be_removed_from_observations(tiny_config: Config) -> None:
    ablated = dataclasses.replace(
        tiny_config, sim=dataclasses.replace(tiny_config.sim, obs_use_direction=False)
    )
    env = ElevatorEnv(ablated)
    obs, _ = env.reset(seed=0)
    car_count = ablated.building.cars
    direction_entries = [obs[i * 7 + 1] for i in range(car_count)]
    assert all(value == 0.0 for value in direction_entries)


def test_metrics_are_finite(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=7)
    while env.decision is not None:
        env.step(0)
        if env.terminated or env.truncated:
            break
    metrics = env.metrics()
    for value in metrics.values():
        assert np.isfinite(value)
    assert metrics["spawned"] > 0
    assert metrics["mean_wait"] >= 0
    assert metrics["abandon_rate"] >= 0
