"""Non-learned dispatch policies and a shared travel-time estimate."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .config import BASELINES
from .env import ElevatorEnv

Policy = Callable[[ElevatorEnv], int]


def eta_seconds(env: ElevatorEnv, car: object, floor: int) -> float:
    """Estimate when a car reaches ``floor`` if that floor is added to its stops.

    The car keeps its current target, then serves the remaining stops in SCAN
    order (same direction first, then reverse). Door dwell is charged per stop.
    """
    from .env.model import Car

    assert isinstance(car, Car)
    building = env.cfg.building
    if car.floor == floor and car.doors_open:
        return 0.0
    stops = set(car.stops)
    stops.add(floor)
    route: list[int] = []
    remaining = set(stops)
    current = car.floor
    direction = car.direction
    if car.arrive_time is not None and car.target is not None and car.target in remaining:
        route.append(car.target)
        remaining.discard(car.target)
        current = car.target
        direction = car.direction
    if direction == 0 and remaining:
        direction = 1 if max(remaining) > current else -1
    while remaining:
        ahead = [s for s in remaining if (s - current) * direction > 0]
        if not ahead:
            direction = -direction
            ahead = [s for s in remaining if (s - current) * direction > 0]
        if not ahead:
            break
        nxt = min(ahead, key=lambda s: abs(s - current))
        route.append(nxt)
        remaining.discard(nxt)
        current = nxt
    if floor not in route:
        return abs(car.floor - floor) * building.seconds_per_floor + building.door_seconds
    position = route.index(floor)
    distance = abs(route[0] - car.floor) + sum(
        abs(route[i] - route[i - 1]) for i in range(1, position + 1)
    )
    return distance * building.seconds_per_floor + (position + 1) * building.door_seconds


def _pool(env: ElevatorEnv) -> list[object]:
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
    return min(
        _pool(env), key=lambda car: (eta_seconds(env, car, target.origin), car.index)
    ).index


def random_policy(seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)

    def policy(env: ElevatorEnv) -> int:
        return int(rng.integers(0, env.action_space.n))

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
