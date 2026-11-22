"""Dataclasses shared by the simulator, policies and visualisation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Passenger:
    pid: int
    arrive: float
    origin: int
    dest: int
    patience: float
    assigned: int | None = None
    board_time: float | None = None
    exit_time: float | None = None
    exit_floor: int | None = None
    outcome: str = "waiting"  # waiting | onboard | served | abandoned

    @property
    def direction(self) -> int:
        return 1 if self.dest > self.origin else -1

    def wait(self, now: float) -> float:
        return now - self.arrive


@dataclass
class Car:
    index: int
    floor: int
    direction: int = 0
    target: int | None = None
    depart_floor: int | None = None
    arrive_time: float | None = None
    doors_until: float | None = None
    passengers: list[Passenger] = field(default_factory=list)
    stops: set[int] = field(default_factory=set)

    @property
    def load(self) -> int:
        return len(self.passengers)

    @property
    def doors_open(self) -> bool:
        return self.doors_until is not None
