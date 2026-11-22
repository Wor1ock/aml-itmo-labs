"""Discretisation used by the tabular agent and its ablations."""

from __future__ import annotations

from .env import ElevatorEnv


def _distance_bucket(distance: int) -> int:
    if distance == 0:
        return 0
    return 1 if distance <= 2 else 2


def _wait_bucket(wait: float) -> int:
    if wait < 20:
        return 0
    return 1 if wait < 50 else 2


def _queue_bucket(count: int) -> int:
    if count <= 1:
        return 0
    return 1 if count <= 3 else 2


def tabular_state(env: ElevatorEnv, use_direction: bool = True) -> tuple[int, ...]:
    """Compact context: per-car distance/direction plus queue and load buckets."""
    target = env.decision
    if target is None:
        raise ValueError("tabular_state needs a pending decision")
    key: list[int] = []
    onboard = 0
    for car in env.cars:
        key.append(_distance_bucket(abs(car.floor - target.origin)))
        if use_direction:
            key.append(1 if car.direction == target.direction else 0)
        onboard += car.load
    up, down = env.queue_counts(target.origin)
    queue = up if target.direction > 0 else down
    key.extend(
        [
            1 if target.direction > 0 else 0,
            1 if onboard else 0,
            _wait_bucket(target.wait(env.now)),
            _queue_bucket(queue),
            max(0, min(3, env.phase_code())),
        ]
    )
    return tuple(key)
