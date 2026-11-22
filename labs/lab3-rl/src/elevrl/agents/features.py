"""Discretisation used by the tabular agent.

The table is keyed by *per-action* features rather than by the whole building
state. All cars share one table, so "closest car, heading the same way, empty"
has a single learned value regardless of which physical car it is. This is the
inductive bias that makes a handful of daily episodes enough to learn a
dispatch rule.
"""

from __future__ import annotations

from ..env import ElevatorEnv


def _wait_bucket(wait: float) -> int:
    if wait < 20:
        return 0
    return 1 if wait < 50 else 2


def _queue_bucket(count: int) -> int:
    if count <= 1:
        return 0
    return 1 if count <= 3 else 2


def action_keys(env: ElevatorEnv, use_direction: bool = True) -> tuple[tuple[int, ...], ...]:
    """One feature tuple per action: per-car rank/direction/load plus context."""
    target = env.decision
    if target is None:
        raise ValueError("action_keys needs a pending decision")
    distances = [abs(car.floor - target.origin) for car in env.cars]
    up, down = env.queue_counts(target.origin)
    queue = up if target.direction > 0 else down
    context = (
        1 if target.direction > 0 else 0,
        _wait_bucket(target.wait(env.now)),
        _queue_bucket(queue),
        max(0, min(3, env.phase_code())),
    )
    keys: list[tuple[int, ...]] = []
    for index, car in enumerate(env.cars):
        rank = 1 + sum(1 for distance in distances if distance < distances[index])
        direction = 1 if car.direction == target.direction else 0
        load = 1 if car.load else 0
        keys.append((rank, direction if use_direction else 0, load, *context))
    if env.allow_wait:
        keys.append((0, 0, 0, *context))
    return tuple(keys)
