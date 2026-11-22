"""Named demand scenarios used by the stress test."""

from __future__ import annotations

import dataclasses

from .config import Config, DemandConfig, DemandSegment


def _demand(day: float, rate: float, pattern: str, patience: float) -> DemandConfig:
    return DemandConfig(
        day_seconds=day,
        patience_mean=patience,
        patience_min=20.0,
        patience_max=min(900.0, patience * 3.0),
        schedule=(DemandSegment(0.0, day, rate, pattern),),
    )


def scenario_config(cfg: Config, name: str) -> Config:
    """Return a copy of ``cfg`` with the stress scenario applied."""
    if name == "morning_peak":
        return dataclasses.replace(cfg, demand=_demand(7200.0, 0.045, "up", 180.0))
    if name == "evening_peak":
        return dataclasses.replace(cfg, demand=_demand(7200.0, 0.045, "down", 180.0))
    if name == "lunch_two_way":
        return dataclasses.replace(cfg, demand=_demand(3600.0, 0.03, "mixed", 150.0))
    if name == "car_out":
        cars = max(1, cfg.building.cars - 1)
        return dataclasses.replace(cfg, building=dataclasses.replace(cfg.building, cars=cars))
    raise ValueError(f"unknown stress scenario {name!r}")


SCENARIO_NOTES = {
    "morning_peak": "утренний пик: все заявки из холла вверх, интенсивность выше обучающей",
    "evening_peak": "вечерний пик: обратный поток, которого не было в обучении",
    "lunch_two_way": "обеденный двусторонний поток на коротком дне",
    "car_out": "один лифт выведен из строя, агент переобучен на флоте из двух машин",
}

STRESS_TRAIN_EPISODES = {
    "morning_peak": 0,
    "evening_peak": 0,
    "lunch_two_way": 0,
    "car_out": 60,
}
