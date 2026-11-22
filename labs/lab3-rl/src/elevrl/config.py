"""Typed configuration.

One source of truth: a YAML file validated into frozen dataclasses plus explicit
CLI overrides (CLI > file > defaults). Hyperparameters never come from env vars.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PATTERNS: tuple[str, ...] = ("up", "down", "mixed", "two_way")
AGENTS: tuple[str, ...] = ("tabular", "dqn")
BASELINES: tuple[str, ...] = ("random", "round_robin", "nearest", "collective", "oracle")
DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")


class ConfigError(ValueError):
    """Raised when a config file does not match the expected schema."""


@dataclass(frozen=True)
class BuildingConfig:
    floors: int = 8
    cars: int = 3
    capacity: int = 8
    seconds_per_floor: float = 2.0
    door_seconds: float = 6.0

    def __post_init__(self) -> None:
        if self.floors < 2:
            raise ConfigError("building.floors must be at least 2")
        if self.cars < 1:
            raise ConfigError("building.cars must be at least 1")
        if self.capacity < 1:
            raise ConfigError("building.capacity must be at least 1")
        if self.seconds_per_floor <= 0 or self.door_seconds <= 0:
            raise ConfigError("travel and door times must be positive")


@dataclass(frozen=True)
class DemandSegment:
    """Piecewise-constant arrival rate, in passengers per second."""

    start: float
    end: float
    rate: float
    pattern: str = "mixed"

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ConfigError(f"segment {self.start}-{self.end} has non-positive length")
        if self.rate < 0:
            raise ConfigError("arrival rate must be non-negative")
        if self.pattern not in PATTERNS:
            raise ConfigError(f"pattern must be one of {PATTERNS}")


def default_schedule() -> tuple[DemandSegment, ...]:
    """Eight-hour day: morning up-peak, quiet base, two-way lunch, quiet base."""
    return (
        DemandSegment(0.0, 7200.0, 0.035, "up"),
        DemandSegment(7200.0, 18000.0, 0.006, "mixed"),
        DemandSegment(18000.0, 21600.0, 0.020, "mixed"),
        DemandSegment(21600.0, 28800.0, 0.006, "mixed"),
    )


@dataclass(frozen=True)
class DemandConfig:
    day_seconds: float = 28800.0
    patience_mean: float = 240.0
    patience_min: float = 20.0
    patience_max: float = 900.0
    schedule: tuple[DemandSegment, ...] = default_schedule()

    def __post_init__(self) -> None:
        if self.day_seconds <= 0:
            raise ConfigError("demand.day_seconds must be positive")
        if not self.schedule:
            raise ConfigError("demand.schedule must contain at least one segment")
        if not 0 <= self.patience_min < self.patience_max:
            raise ConfigError("patience bounds must satisfy 0 <= min < max")
        previous_end = 0.0
        for segment in self.schedule:
            if segment.start < previous_end - 1e-9:
                raise ConfigError("demand.schedule segments must be sorted and disjoint")
            previous_end = segment.end
        if self.schedule[-1].end > self.day_seconds + 1e-9:
            raise ConfigError("the last segment ends after demand.day_seconds")


@dataclass(frozen=True)
class RewardConfig:
    wait_scale: float = 60.0
    abandon_penalty: float = 5.0
    stop_penalty: float = 0.02
    pickup_penalty: float = 0.0

    def __post_init__(self) -> None:
        if self.wait_scale <= 0:
            raise ConfigError("reward.wait_scale must be positive")
        if self.abandon_penalty < 0 or self.stop_penalty < 0 or self.pickup_penalty < 0:
            raise ConfigError("penalties must be non-negative")


@dataclass(frozen=True)
class SimConfig:
    drain_seconds: float = 1800.0
    wait_hold_seconds: float = 15.0
    allow_wait: bool = False
    obs_use_direction: bool = True
    max_steps: int = 50000

    def __post_init__(self) -> None:
        if self.drain_seconds < 0 or self.wait_hold_seconds < 0:
            raise ConfigError("sim durations must be non-negative")
        if self.max_steps < 1:
            raise ConfigError("sim.max_steps must be positive")


@dataclass(frozen=True)
class DQNConfig:
    hidden: int = 128
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50000
    target_sync: int = 500
    warmup: int = 500
    train_every: int = 4
    double: bool = True

    def __post_init__(self) -> None:
        if self.hidden < 8 or self.batch_size < 2 or self.buffer_size < self.batch_size:
            raise ConfigError("invalid dqn sizes")
        if self.warmup < self.batch_size:
            raise ConfigError("dqn.warmup must be at least one batch")


@dataclass(frozen=True)
class AgentConfig:
    kind: str = "dqn"
    gamma: float = 1.0
    alpha: float = 0.15
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 30000
    use_direction: bool = True
    n_step: int = 20
    replay_size: int = 50000
    updates_per_step: int = 4
    dqn: DQNConfig = field(default_factory=DQNConfig)

    def __post_init__(self) -> None:
        if self.kind not in AGENTS:
            raise ConfigError(f"agent.kind must be one of {AGENTS}")
        if not 0 <= self.gamma <= 1:
            raise ConfigError("agent.gamma must be in [0, 1]")
        if not 0 < self.alpha <= 1:
            raise ConfigError("agent.alpha must be in (0, 1]")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ConfigError("epsilon values must satisfy 0 <= end <= start <= 1")
        if self.epsilon_decay_steps < 1:
            raise ConfigError("agent.epsilon_decay_steps must be positive")
        if self.n_step < 1 or self.replay_size < 1 or self.updates_per_step < 1:
            raise ConfigError("n_step, replay_size and updates_per_step must be positive")


@dataclass(frozen=True)
class TrainConfig:
    episodes: int = 200
    seed: int = 0
    eval_every: int = 20
    eval_episode_seed: int = 777
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.episodes < 1:
            raise ConfigError("train.episodes must be positive")
        if self.device not in DEVICES:
            raise ConfigError(f"train.device must be one of {DEVICES}")


@dataclass(frozen=True)
class EvalConfig:
    episodes: int = 6
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    ablation_episodes: int = 5

    def __post_init__(self) -> None:
        if self.episodes < 1 or self.ablation_episodes < 1:
            raise ConfigError("eval episode counts must be positive")
        if len(self.seeds) < 3:
            raise ConfigError("eval.seeds needs at least three seeds")
        if len(set(self.seeds)) != len(self.seeds):
            raise ConfigError("eval.seeds must be unique")


@dataclass(frozen=True)
class OutputConfig:
    out_dir: Path = Path("outputs")
    report_dir: Path = Path("report")
    run_name: str = "main"


@dataclass(frozen=True)
class ExperimentsConfig:
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    ablation_seeds: tuple[int, ...] = (0, 1, 2)
    main_agents: tuple[str, ...] = ("dqn", "tabular")
    baselines: tuple[str, ...] = BASELINES
    ablations: tuple[str, ...] = (
        "with_wait_action",
        "no_direction_state",
        "no_abandon_penalty",
        "high_stop_penalty",
        "no_pickup_shaping",
    )
    stress: tuple[str, ...] = ("morning_peak", "evening_peak", "lunch_two_way", "car_out")
    stress_seeds: tuple[int, ...] = (0, 1, 2)
    main_train_episodes: int = 0
    ablation_train_episodes: int = 0
    stress_train_episodes: int = 0

    def __post_init__(self) -> None:
        if len(self.seeds) < 3 or len(self.ablation_seeds) < 3:
            raise ConfigError("experiments need at least three seeds per condition")
        unknown_agents = set(self.main_agents) - set(AGENTS)
        unknown_base = set(self.baselines) - set(BASELINES)
        if unknown_agents:
            raise ConfigError(f"unknown agents: {sorted(unknown_agents)}")
        if unknown_base:
            raise ConfigError(f"unknown baselines: {sorted(unknown_base)}")


@dataclass(frozen=True)
class DemoConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    seed: int = 7
    train_if_missing: bool = True
    bootstrap_episodes: int = 60
    max_rollout_frames: int = 400

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ConfigError("demo.port must be in [1, 65535]")
        if self.bootstrap_episodes < 1:
            raise ConfigError("demo.bootstrap_episodes must be positive")


@dataclass(frozen=True)
class Config:
    building: BuildingConfig = field(default_factory=BuildingConfig)
    demand: DemandConfig = field(default_factory=DemandConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    experiments: ExperimentsConfig = field(default_factory=ExperimentsConfig)
    demo: DemoConfig = field(default_factory=DemoConfig)


_SECTIONS: dict[str, type[Any]] = {
    "building": BuildingConfig,
    "demand": DemandConfig,
    "reward": RewardConfig,
    "sim": SimConfig,
    "agent": AgentConfig,
    "train": TrainConfig,
    "eval": EvalConfig,
    "output": OutputConfig,
    "experiments": ExperimentsConfig,
    "demo": DemoConfig,
}


def _check_unknown(raw: dict[str, Any], known: Any, where: str) -> None:
    allowed = {f.name for f in dataclasses.fields(known)}
    unknown = set(raw) - allowed
    if unknown:
        raise ConfigError(f"unknown keys in {where}: {sorted(unknown)}")


def _parse_schedule(value: Any) -> tuple[DemandSegment, ...]:
    if isinstance(value, tuple) and all(isinstance(item, DemandSegment) for item in value):
        return value
    segments: list[DemandSegment] = []
    for item in value:
        if isinstance(item, DemandSegment):
            segments.append(item)
            continue
        if isinstance(item, dict):
            segments.append(DemandSegment(**item))
            continue
        if not isinstance(item, (list, tuple)) or len(item) != 4:
            raise ConfigError("demand.schedule entries must be [start, end, rate, pattern]")
        start, end, rate, pattern = item
        segments.append(DemandSegment(float(start), float(end), float(rate), str(pattern)))
    return tuple(segments)


_NESTED: dict[tuple[str, str], type[Any]] = {("agent", "dqn"): DQNConfig}


def _coerce(value: Any, default: Any) -> Any:
    """Convert CLI strings into the type of the field default (``--set train.episodes=3``)."""
    if default is dataclasses.MISSING:
        return value
    if isinstance(value, str) and isinstance(default, bool):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(value, str) and isinstance(default, int) and not isinstance(default, bool):
        return int(value)
    if isinstance(value, str) and isinstance(default, float):
        return float(value)
    if isinstance(default, tuple):
        items = (
            [item.strip() for item in value.split(",") if item.strip()]
            if isinstance(value, str)
            else value
        )
        if isinstance(items, (list, tuple)):
            if default and all(isinstance(item, int) for item in default):
                return tuple(int(item) for item in items)
            return tuple(str(item) for item in items)
    return value


def _build_section(name: str, cls: Any, raw: dict[str, Any]) -> Any:
    _check_unknown(raw, cls, name)
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in raw:
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:  # type: ignore[misc]
                raise ConfigError(f"missing required key {name}.{f.name}")
            continue
        value = raw[f.name]
        if (name, f.name) == ("demand", "schedule"):
            value = _parse_schedule(value)
        elif (name, f.name) in _NESTED:
            value = _build_section(f"{name}.{f.name}", _NESTED[(name, f.name)], value or {})
        else:
            value = _coerce(value, f.default)
        if isinstance(f.default, Path):
            value = Path(value)
        kwargs[f.name] = value
    return cls(**kwargs)


def _set_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    if len(parts) < 2:
        raise ConfigError(f"override must look like section.key, got {dotted!r}")
    node = cfg
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"cannot override through {dotted!r}")
        node = child
    node[parts[-1]] = value


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> Config:
    """Read a YAML config and validate it; overrides are dotted keys from the CLI."""
    with Path(path).open(encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    _check_unknown(raw, Config, "config")
    for dotted, value in (overrides or {}).items():
        if value is None:
            continue
        _set_path(raw, dotted, value)
    sections = {name: _build_section(name, cls, raw.get(name) or {}) for name, cls in _SECTIONS.items()}
    return Config(**sections)


def to_dict(obj: Any) -> Any:
    """Recursively convert a config into plain YAML-serialisable types."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(key): to_dict(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(value) for value in obj]
    return obj


def save_config(cfg: Config, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(to_dict(cfg), f, sort_keys=False, allow_unicode=True)


def replace_config(cfg: Config, **sections: Any) -> Config:
    """Return a copy with replaced sections, re-validating the dataclasses."""
    return dataclasses.replace(cfg, **sections)
