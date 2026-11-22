"""Gymnasium environment: event-driven elevator group dispatch.

Time is event driven. A *decision* happens whenever an unassigned passenger is
waiting; the action either assigns that passenger to a car or defers the
decision. Between decisions the clock jumps to the next arrival, car movement
completion, door closing, or patience timeout, so the reward is an exact
integral of the queue over that interval.
"""

from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..config import Config, DemandSegment
from ..travel import eta_seconds
from .model import Car, Passenger

CAR_FEATURES = 7
FLOOR_FEATURES = 3
GLOBAL_FEATURES = 10

_PATTERN_PHASE = {"up": 1, "mixed": 2, "two_way": 2, "down": 3}


class ElevatorEnv(gym.Env[np.ndarray, int]):
    """Multi-car elevator dispatcher with one synthetic day per episode."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        b = cfg.building
        self.n_floors = b.floors
        self.n_cars = b.cars
        self.capacity = b.capacity
        self.allow_wait = cfg.sim.allow_wait
        self.n_actions = self.n_cars + (1 if self.allow_wait else 0)
        self.action_space = spaces.Discrete(self.n_actions)  # type: ignore[assignment]
        self.obs_dim = CAR_FEATURES * self.n_cars + FLOOR_FEATURES * self.n_floors + GLOBAL_FEATURES
        self.observation_space = spaces.Box(
            low=-2.0, high=50.0, shape=(self.obs_dim,), dtype=np.float32
        )
        self.horizon = cfg.demand.day_seconds + cfg.sim.drain_seconds
        self._rng = np.random.default_rng(0)
        self.cars: list[Car] = []
        self.waiting: list[Passenger] = []
        self.arrivals: list[Passenger] = []
        self.served: list[Passenger] = []
        self.abandoned: list[Passenger] = []
        self.eligible: dict[int, float] = {}
        self.decision: Passenger | None = None
        self.now = 0.0
        self.arrival_idx = 0
        self.wait_integral = 0.0
        self.n_stops = 0
        self.n_abandoned = 0
        self.terminated = False
        self.truncated = False
        self._step_count = 0

    # ------------------------------------------------------------------ reset

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._rng = self.np_random if seed is None else np.random.default_rng(seed)
        self.cars = [Car(index=i, floor=1) for i in range(self.n_cars)]
        self.waiting = []
        self.served = []
        self.abandoned = []
        self.eligible = {}
        self.decision = None
        self.now = 0.0
        self.wait_integral = 0.0
        self.n_stops = 0
        self.n_abandoned = 0
        self.terminated = False
        self.truncated = False
        self._step_count = 0
        self.arrivals = self._generate_arrivals()
        self.arrival_idx = 0
        self._process_time(0.0)
        self._advance()
        return self._observation(), self._info()

    def _generate_arrivals(self) -> list[Passenger]:
        max_rate = max((segment.rate for segment in self.cfg.demand.schedule), default=0.0)
        if max_rate <= 0:
            return []
        day = self.cfg.demand.day_seconds
        out: list[Passenger] = []
        t = 0.0
        pid = 0
        while True:
            t += float(self._rng.exponential(1.0 / max_rate))
            if t >= day:
                break
            segment = self._segment_at(t)
            if segment is None or self._rng.random() > segment.rate / max_rate:
                continue
            origin, dest = self._draw_route(segment)
            patience = float(
                np.clip(
                    self._rng.exponential(self.cfg.demand.patience_mean),
                    self.cfg.demand.patience_min,
                    self.cfg.demand.patience_max,
                )
            )
            out.append(Passenger(pid=pid, arrive=t, origin=origin, dest=dest, patience=patience))
            pid += 1
        return out

    def _segment_at(self, t: float) -> DemandSegment | None:
        for segment in self.cfg.demand.schedule:
            if segment.start <= t < segment.end:
                return segment
        return None

    def _draw_route(self, segment: DemandSegment) -> tuple[int, int]:
        top = self.n_floors
        if segment.pattern == "up":
            return 1, int(self._rng.integers(2, top + 1))
        if segment.pattern == "down":
            return int(self._rng.integers(2, top + 1)), 1
        if segment.pattern == "two_way" and self._rng.random() < 0.5:
            return 1, int(self._rng.integers(2, top + 1))
        origin = int(self._rng.integers(1, top + 1))
        dest = int(self._rng.integers(1, top))
        if dest >= origin:
            dest += 1
        return origin, dest

    # ------------------------------------------------------------------- step

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.decision is None:
            raise RuntimeError("step() called without a pending decision")
        if not self.action_space.contains(action):
            raise ValueError(f"action {action} is outside {self.action_space}")
        wait0 = self.wait_integral
        abandon0 = self.n_abandoned
        stops0 = self.n_stops
        passenger = self.decision
        shape = 0.0
        if action == self.n_cars:
            self.eligible[passenger.pid] = self.now + self.cfg.sim.wait_hold_seconds
        else:
            car = self.cars[int(action)]
            if self.cfg.reward.pickup_penalty > 0:
                eta = eta_seconds(self, car, passenger.origin)
                if car.load >= self.capacity:
                    eta += 60.0
                shape = -self.cfg.reward.pickup_penalty * eta / self.cfg.reward.wait_scale
            self._assign(passenger, int(action))
        self.decision = None
        self._step_count += 1
        self._advance()
        reward = (
            -(self.wait_integral - wait0) / self.cfg.reward.wait_scale
            - self.cfg.reward.abandon_penalty * (self.n_abandoned - abandon0)
            - self.cfg.reward.stop_penalty * (self.n_stops - stops0)
            + shape
        )
        info = self._info()
        info["reward_parts"] = {
            "wait": -(self.wait_integral - wait0) / self.cfg.reward.wait_scale,
            "abandon": -self.cfg.reward.abandon_penalty * (self.n_abandoned - abandon0),
            "stop": -self.cfg.reward.stop_penalty * (self.n_stops - stops0),
            "pickup": shape,
        }
        return self._observation(), float(reward), self.terminated, self.truncated, info

    def _advance(self) -> None:
        self._event_budget = 200000
        while True:
            if self._done():
                self.terminated = True
                self.truncated = False
                return
            passenger = self._pick_decision()
            if passenger is not None:
                self.decision = passenger
                return
            t = min(self._next_time(), self.horizon)
            self._process_time(t)
            if self.now >= self.horizon - 1e-9:
                self.terminated = self._done()
                self.truncated = not self._done()
                return
            self._event_budget -= 1
            if self._event_budget <= 0:
                self.truncated = True
                return

    def _done(self) -> bool:
        if self.arrival_idx < len(self.arrivals) or self.waiting:
            return False
        return all(not car.passengers for car in self.cars)

    def _pick_decision(self) -> Passenger | None:
        candidates = [
            p
            for p in self.waiting
            if p.assigned is None and self.eligible.get(p.pid, 0.0) <= self.now + 1e-9
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda p: (p.arrive, p.pid))

    def _next_time(self) -> float:
        best = self.horizon
        if self.arrival_idx < len(self.arrivals):
            best = min(best, self.arrivals[self.arrival_idx].arrive)
        for car in self.cars:
            if car.arrive_time is not None:
                best = min(best, car.arrive_time)
            if car.doors_until is not None:
                best = min(best, car.doors_until)
        for p in self.waiting:
            best = min(best, p.arrive + p.patience)
        for ready_at in self.eligible.values():
            if ready_at > self.now + 1e-9:
                best = min(best, ready_at)
        return max(best, self.now)

    def _process_time(self, t: float) -> None:
        t = max(t, self.now)
        self.wait_integral += len(self.waiting) * (t - self.now)
        self.now = t
        while self.arrival_idx < len(self.arrivals) and self.arrivals[self.arrival_idx].arrive <= t:
            self.waiting.append(self.arrivals[self.arrival_idx])
            self.arrival_idx += 1
        for car in self.cars:
            if car.arrive_time is not None and car.arrive_time <= t:
                self._arrive(car)
        for car in self.cars:
            if car.doors_until is not None and car.doors_until <= t:
                self._close_doors(car)
        for p in list(self.waiting):
            if t >= p.arrive + p.patience - 1e-9:
                self.waiting.remove(p)
                p.outcome = "abandoned"
                p.exit_time = t
                self.abandoned.append(p)
                self.n_abandoned += 1
                self.eligible.pop(p.pid, None)
        self._rebuild_stops()
        for car in self.cars:
            if car.arrive_time is None and car.doors_until is None:
                self._choose_target(car)

    # --------------------------------------------------------------- car logic

    def _assign(self, passenger: Passenger, car_index: int) -> None:
        passenger.assigned = car_index
        car = self.cars[car_index]
        if car.floor == passenger.origin and car.arrive_time is None:
            if car.doors_until is None:
                self._open_doors(car)
            self._board_floor(car)
        self._rebuild_stops()

    def _open_doors(self, car: Car) -> None:
        car.target = car.floor
        car.arrive_time = None
        car.doors_until = self.now + self.cfg.building.door_seconds
        car.direction = 0
        self.n_stops += 1

    def _arrive(self, car: Car) -> None:
        if car.target is None:
            car.arrive_time = None
            return
        car.floor = car.target
        car.depart_floor = None
        car.arrive_time = None
        car.doors_until = self.now + self.cfg.building.door_seconds
        self.n_stops += 1
        remaining: list[Passenger] = []
        for p in car.passengers:
            if p.dest == car.floor:
                p.outcome = "served"
                p.exit_time = self.now
                p.exit_floor = car.floor
                self.served.append(p)
            else:
                remaining.append(p)
        car.passengers = remaining
        self._board_floor(car)
        self._rebuild_stops()

    def _board_floor(self, car: Car) -> None:
        remaining: list[Passenger] = []
        for p in self.waiting:
            if (
                p.assigned == car.index
                and p.origin == car.floor
                and len(car.passengers) < self.capacity
            ):
                p.outcome = "onboard"
                p.board_time = self.now
                self.eligible.pop(p.pid, None)
                car.passengers.append(p)
            else:
                remaining.append(p)
        self.waiting = remaining

    def _close_doors(self, car: Car) -> None:
        car.doors_until = None
        self._rebuild_stops()
        self._choose_target(car, exclude_current=True)

    def _rebuild_stops(self) -> None:
        assigned: dict[int, set[int]] = {car.index: set() for car in self.cars}
        for p in self.waiting:
            if p.assigned is not None:
                assigned[p.assigned].add(p.origin)
        for car in self.cars:
            car.stops = {p.dest for p in car.passengers} | assigned[car.index]

    def _choose_target(self, car: Car, exclude_current: bool = False) -> None:
        stops = set(car.stops)
        if exclude_current:
            stops.discard(car.floor)
        if not stops:
            car.target = None
            car.arrive_time = None
            car.direction = 0
            return
        f = car.floor
        direction = car.direction
        if direction == 0:
            direction = 1 if max(stops) > f else -1 if min(stops) < f else 0
        if direction == 0:
            car.target = None
            car.arrive_time = None
            return
        ahead = [s for s in stops if (s - f) * direction > 0]
        if not ahead:
            direction = -direction
            ahead = [s for s in stops if (s - f) * direction > 0]
        if not ahead:
            car.target = None
            car.arrive_time = None
            car.direction = 0
            return
        target = min(ahead, key=lambda s: abs(s - f))
        car.direction = direction
        car.target = target
        car.depart_floor = f
        if target == f:
            car.arrive_time = self.now
        else:
            car.arrive_time = self.now + abs(target - f) * self.cfg.building.seconds_per_floor

    # ----------------------------------------------------------- observations

    def observation(self) -> np.ndarray:
        """Current flat observation, also available after ``reset``/``step``."""
        return self._observation()

    def _observation(self) -> np.ndarray:
        b = self.cfg.building
        d = self.cfg.demand
        target = self.decision
        denom = max(1, self.n_floors - 1)
        use_direction = self.cfg.sim.obs_use_direction
        obs: list[float] = []
        for car in self.cars:
            travel = abs(car.target - car.floor) if car.target is not None else 0
            obs.extend(
                [
                    (car.floor - 1) / denom,
                    float(car.direction) if use_direction else 0.0,
                    car.load / self.capacity,
                    len(car.stops) / max(1, b.floors),
                    len([p for p in self.waiting if p.assigned == car.index]) / self.capacity,
                    (abs(car.floor - target.origin) / denom) if target else 0.0,
                    travel / denom,
                ]
            )
        for floor in range(1, self.n_floors + 1):
            up = [p for p in self.waiting if p.origin == floor and p.direction > 0]
            down = [p for p in self.waiting if p.origin == floor and p.direction < 0]
            max_wait = max((p.wait(self.now) for p in up + down), default=0.0)
            obs.extend(
                [
                    len(up) / self.capacity,
                    len(down) / self.capacity,
                    max_wait / d.patience_mean,
                ]
            )
        waits = [p.wait(self.now) for p in self.waiting]
        onboard = sum(car.load for car in self.cars)
        origin_queue = (
            len([p for p in self.waiting if p.origin == target.origin and p.direction == target.direction])
            if target
            else 0
        )
        obs.extend(
            [
                self.now / max(1.0, self.horizon),
                len(self.waiting) / max(1, self.capacity * self.n_cars),
                (sum(waits) / len(waits) / d.patience_mean) if waits else 0.0,
                self.n_abandoned / max(1, self.arrival_idx),
                (target.wait(self.now) / d.patience_mean) if target else 0.0,
                float(target.direction) if target and use_direction else 0.0,
                (target.origin - 1) / denom if target else 0.0,
                onboard / max(1, self.capacity * self.n_cars),
                origin_queue / max(1, 2 * self.n_cars),
                self.phase_code() / 3.0,
            ]
        )
        return np.asarray(obs, dtype=np.float32)

    def phase_code(self) -> int:
        segment = self._segment_at(self.now)
        if segment is None:
            return 0
        return _PATTERN_PHASE[segment.pattern]

    # ------------------------------------------------------------------ info

    def _info(self) -> dict[str, Any]:
        target = self.decision
        return {
            "time": self.now,
            "steps": self._step_count,
            "waiting": len(self.waiting),
            "served": len(self.served),
            "abandoned": self.n_abandoned,
            "stops": self.n_stops,
            "wait_integral": self.wait_integral,
            "decision": None
            if target is None
            else {
                "pid": target.pid,
                "origin": target.origin,
                "dest": target.dest,
                "direction": target.direction,
                "wait": target.wait(self.now),
            },
        }

    def queue_counts(self, floor: int) -> tuple[int, int]:
        up = sum(1 for p in self.waiting if p.origin == floor and p.direction > 0)
        down = sum(1 for p in self.waiting if p.origin == floor and p.direction < 0)
        return up, down

    def wait_values(self) -> list[float]:
        """Waiting time of every resolved passenger (served or abandoned)."""
        resolved = self.served + self.abandoned
        return [max(0.0, (p.exit_time or self.now) - p.arrive) for p in resolved]

    def metrics(self) -> dict[str, float]:
        resolved = self.served + self.abandoned
        waits = [max(0.0, (p.exit_time or self.now) - p.arrive) for p in resolved]
        rides = [
            (p.exit_time - p.board_time)
            for p in self.served
            if p.exit_time is not None and p.board_time is not None
        ]
        per_floor: dict[int, list[float]] = {}
        for p in resolved:
            per_floor.setdefault(p.origin, []).append(max(0.0, (p.exit_time or self.now) - p.arrive))
        floor_means = [float(np.mean(values)) for values in per_floor.values() if values]
        mean_wait = float(np.mean(waits)) if waits else 0.0
        fairness = (max(floor_means) / mean_wait) if floor_means and mean_wait > 0 else 1.0
        return {
            "return": self.reward_total(),
            "wait_cost": -self.wait_integral / self.cfg.reward.wait_scale,
            "abandon_cost": -self.cfg.reward.abandon_penalty * self.n_abandoned,
            "stop_cost": -self.cfg.reward.stop_penalty * self.n_stops,
            "mean_wait": mean_wait,
            "p95_wait": float(np.percentile(waits, 95)) if waits else 0.0,
            "max_wait": float(max(waits)) if waits else 0.0,
            "wait_per_arrival": self.wait_integral / max(1, self.arrival_idx),
            "abandon_rate": self.n_abandoned / max(1, len(resolved)),
            "mean_ride": float(np.mean(rides)) if rides else 0.0,
            "stops_per_pax": self.n_stops / max(1, len(self.served)),
            "served": float(len(self.served)),
            "abandoned": float(self.n_abandoned),
            "spawned": float(self.arrival_idx),
            "stops": float(self.n_stops),
            "fairness": fairness,
            "sim_time": self.now,
        }

    def reward_total(self) -> float:
        return (
            -self.wait_integral / self.cfg.reward.wait_scale
            - self.cfg.reward.abandon_penalty * self.n_abandoned
            - self.cfg.reward.stop_penalty * self.n_stops
        )

    def lower_bound(self) -> float:
        """Pessimistic bound on the remaining episode cost.

        Every unresolved passenger waits at most ``patience_max`` seconds and
        abandons at most once, and needs at most two stops. Used to initialise
        unseen Q entries so that untried actions never look free.
        """
        remaining = (
            (len(self.arrivals) - self.arrival_idx)
            + len(self.waiting)
            + sum(car.load for car in self.cars)
        )
        per_pax = self.cfg.demand.patience_max / self.cfg.reward.wait_scale
        per_pax += self.cfg.reward.abandon_penalty + 2 * self.cfg.reward.stop_penalty
        return -float(remaining) * per_pax

    # -------------------------------------------------------------- snapshot

    def snapshot(self) -> dict[str, Any]:
        b = self.cfg.building
        floors = []
        for floor in range(1, self.n_floors + 1):
            up, down = self.queue_counts(floor)
            waits = [p.wait(self.now) for p in self.waiting if p.origin == floor]
            floors.append(
                {
                    "floor": floor,
                    "up": up,
                    "down": down,
                    "max_wait": max(waits, default=0.0),
                }
            )
        cars = []
        for car in self.cars:
            pos = float(car.floor)
            if car.arrive_time is not None and car.target is not None and car.depart_floor is not None:
                distance = abs(car.target - car.depart_floor)
                duration = distance * b.seconds_per_floor
                if duration > 0:
                    left = max(0.0, car.arrive_time - self.now)
                    progress = 1.0 - left / duration
                    pos = car.depart_floor + math.copysign(progress * distance, car.target - car.depart_floor)
            cars.append(
                {
                    "index": car.index,
                    "floor": pos,
                    "direction": car.direction,
                    "load": car.load,
                    "capacity": self.capacity,
                    "doors": car.doors_open,
                    "stops": sorted(car.stops),
                }
            )
        target = self.decision
        return {
            "t": self.now,
            "horizon": self.horizon,
            "day_seconds": self.cfg.demand.day_seconds,
            "cars": cars,
            "floors": floors,
            "waiting": len(self.waiting),
            "served": len(self.served),
            "abandoned": self.n_abandoned,
            "stops": self.n_stops,
            "wait_integral": self.wait_integral,
            "return": self.reward_total(),
            "decision": None
            if target is None
            else {
                "pid": target.pid,
                "origin": target.origin,
                "dest": target.dest,
                "direction": target.direction,
                "wait": target.wait(self.now),
            },
            "finished": self.terminated or self.truncated,
        }
