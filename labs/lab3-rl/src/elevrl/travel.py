"""Travel-time estimate shared by the simulator and the heuristics."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .env.model import Car

if TYPE_CHECKING:
    from .env import ElevatorEnv


def eta_seconds(env: ElevatorEnv, car: Car, floor: int) -> float:
    """Estimate when a car reaches ``floor`` if that floor is added to its stops.

    The car keeps its current target, then serves the remaining stops in SCAN
    order (same direction first, then reverse). Door dwell is charged per stop.
    """
    building = env.cfg.building
    if car.floor == floor and car.doors_open:
        return 0.0
    remaining = set(car.stops)
    remaining.add(floor)
    route: list[int] = []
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
