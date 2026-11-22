"""Non-learned dispatch policies."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .config import BASELINES
from .env import ElevatorEnv
from .env.model import Car
from .travel import eta_seconds

Policy = Callable[[ElevatorEnv], int]


def _pool(env: ElevatorEnv) -> list[Car]:
    with_capacity = [car for car in env.cars if car.load < env.capacity]
    return with_capacity or list(env.cars)


def nearest(env: ElevatorEnv) -> int:
    target = env.decision
    assert target is not None
    return min(_pool(env), key=lambda car: (abs(car.floor - target.origin), car.index)).index


def collective(env: ElevatorEnv) -> int:
    """Classic collective control: answer with a car already heading that way."""
    target = env.decision
    assert target is not None
    pool = _pool(env)
    matching = [
        car
        for car in pool
        if car.direction == target.direction
        and (target.origin - car.floor) * target.direction >= 0
    ]
    if matching:
        return min(matching, key=lambda car: (eta_seconds(env, car, target.origin), car.index)).index
    idle = [car for car in pool if car.direction == 0]
    if idle:
        return min(idle, key=lambda car: (eta_seconds(env, car, target.origin), car.index)).index
    return min(pool, key=lambda car: (eta_seconds(env, car, target.origin), car.index)).index


def oracle(env: ElevatorEnv) -> int:
    """Full-stop ETA dispatcher: a strong upper-bound heuristic, not the optimum."""
    target = env.decision
    assert target is not None
    return min(_pool(env), key=lambda car: (eta_seconds(env, car, target.origin), car.index)).index


def random_policy(seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)

    def policy(env: ElevatorEnv) -> int:
        return int(rng.integers(0, env.n_actions))

    return policy


def round_robin_policy() -> Policy:
    counter = {"value": 0}

    def policy(env: ElevatorEnv) -> int:
        car = counter["value"] % env.n_cars
        counter["value"] += 1
        return car

    return policy


def make_policy(name: str, seed: int = 0) -> Policy:
    if name == "random":
        return random_policy(seed)
    if name == "round_robin":
        return round_robin_policy()
    if name == "nearest":
        return nearest
    if name == "collective":
        return collective
    if name == "oracle":
        return oracle
    raise ValueError(f"unknown policy {name!r}, expected one of {BASELINES}")
