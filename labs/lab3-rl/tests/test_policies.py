"""Baselines: valid actions, expected preferences, ETA sanity."""

from __future__ import annotations

import pytest

from elevrl.config import BASELINES, Config
from elevrl.env import ElevatorEnv
from elevrl.env.model import Passenger
from elevrl.policies import collective, eta_seconds, make_policy, nearest


@pytest.mark.parametrize("name", BASELINES)
def test_policy_returns_valid_actions(tiny_config: Config, name: str) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=0)
    policy = make_policy(name, 0)
    steps = 0
    while env.decision is not None:
        action = policy(env)
        assert 0 <= action < env.action_space.n
        env.step(action)
        steps += 1
        if env.terminated or env.truncated:
            break
    assert steps > 0


def test_nearest_picks_closest_car(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=0)
    env.cars[0].floor = 5
    env.cars[1].floor = 2
    env.cars[0].stops = set()
    env.cars[1].stops = set()
    env.decision = Passenger(pid=999, arrive=0.0, origin=3, dest=1, patience=100.0)
    assert nearest(env) == 1


def test_collective_prefers_car_heading_that_way(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=0)
    env.cars[0].floor = 2
    env.cars[0].direction = 1
    env.cars[1].floor = 4
    env.cars[1].direction = 0
    env.decision = Passenger(pid=999, arrive=0.0, origin=4, dest=5, patience=100.0)
    assert collective(env) == 0


def test_eta_is_non_negative_and_ordered(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=0)
    env.cars[0].floor = 1
    env.cars[1].floor = 5
    env.cars[0].stops = set()
    env.cars[1].stops = set()
    assert eta_seconds(env, env.cars[0], 2) < eta_seconds(env, env.cars[1], 2)
    assert eta_seconds(env, env.cars[0], 2) >= 0


def test_round_robin_cycles(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=0)
    policy = make_policy("round_robin")
    actions = [policy(env) for _ in range(4)]
    assert actions == [0, 1, 0, 1]
