"""Typed config: YAML parsing, validation, overrides and round-trip."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from elevrl.config import ConfigError, load_config, save_config, to_dict

BASE = """
building:
  floors: 6
  cars: 2
demand:
  day_seconds: 600
  schedule:
    - [0, 300, 0.02, up]
    - [300, 600, 0.01, mixed]
train:
  episodes: 2
  seed: 3
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_and_coerces(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, BASE), {"train.episodes": "4", "building.cars": "3"})
    assert cfg.building.floors == 6
    assert cfg.building.cars == 3
    assert cfg.train.episodes == 4
    assert cfg.train.seed == 3
    assert cfg.demand.schedule[0].pattern == "up"


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, BASE + "\nunknown: 1\n"))
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, BASE + "\nbuilding:\n  floors: 6\n  colour: red\n"))


def test_bad_schedule_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, BASE.replace("[0, 300, 0.02, up]", "[0, 300, 0.02, sideways]")))
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, BASE.replace("day_seconds: 600", "day_seconds: 100")))


def test_round_trip(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, BASE))
    target = tmp_path / "copy.yaml"
    save_config(cfg, target)
    again = load_config(target)
    assert to_dict(cfg) == to_dict(again)


def test_defaults_are_valid(tmp_path: Path) -> None:
    cfg = load_config(_write(tmp_path, BASE))
    assert cfg.agent.kind in ("dqn", "tabular")
    assert cfg.eval.seeds
    assert cfg.building.capacity > 0
    assert yaml.safe_load(yaml.safe_dump(to_dict(cfg)))["building"]["floors"] == 6


def test_environment_variables_are_not_hyperparameters(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TRAIN_EPISODES", "999")
    monkeypatch.setenv("ELEVRL_EPOCHS", "999")
    cfg = load_config(_write(tmp_path, BASE))
    assert cfg.train.episodes == 2
