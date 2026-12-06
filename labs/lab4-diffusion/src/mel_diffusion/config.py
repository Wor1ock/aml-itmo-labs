from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import torch
import yaml

CondMode = Literal["full", "mask", "none"]
ScheduleName = Literal["linear", "cosine"]

T = TypeVar("T")


@dataclass(frozen=True)
class DataConfig:
    dataset: str = "gilkeyio/AudioMNIST"
    cache_dir: str = "cache"
    cache_tag: str = "mel64_101"
    sample_rate: int = 16000
    duration: float = 1.0
    n_fft: int = 400
    hop_length: int = 160
    n_mels: int = 64
    f_min: float = 20.0
    f_max: float = 8000.0
    clip: float = 3.0
    train_speakers: int = 48
    val_speakers: int = 6
    test_speakers: int = 6
    max_train: int | None = None
    max_val: int | None = None
    max_test: int | None = None
    max_rows: int | None = None


@dataclass(frozen=True)
class ModelConfig:
    cond_mode: CondMode = "full"
    base_channels: int = 32
    channel_mults: tuple[int, ...] = (1, 2, 4)
    num_res_blocks: int = 2
    time_dim: int = 128
    dropout: float = 0.0


@dataclass(frozen=True)
class DiffusionConfig:
    T: int = 1000
    schedule: ScheduleName = "linear"
    beta_start: float = 1e-4
    beta_end: float = 0.02


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 50
    batch_size: int = 64
    lr: float = 2e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    patience: int = 8
    num_workers: int = 0
    seeds: tuple[int, ...] = (0, 1, 2)
    val_samples: int = 512
    log_every: int = 50


@dataclass(frozen=True)
class MaskConfig:
    train_types: tuple[str, ...] = ("time", "frequency", "rectangle", "multi_rectangle")
    train_area: tuple[float, float] = (0.1, 0.4)
    eval_types: tuple[str, ...] = ("time", "frequency", "rectangle")
    eval_areas: tuple[float, ...] = (0.1, 0.25, 0.4)
    eval_seeds: tuple[int, ...] = (0, 1, 2)


@dataclass(frozen=True)
class SamplingConfig:
    ddpm_steps: int = 1000
    ddim_steps: tuple[int, ...] = (10, 20, 50, 100, 250)
    eval_images: int = 512
    batch_size: int = 128
    x0_clip: float = 3.0
    trajectory_frames: int = 8


@dataclass(frozen=True)
class EvaluateConfig:
    classifier_epochs: int = 3
    classifier_batch_size: int = 256
    classifier_lr: float = 1e-3
    feature_fid: bool = False


@dataclass(frozen=True)
class ReportConfig:
    output: str = "report/index.html"
    title: str = "Diffusion inpainting of log-mel spectrograms"
    language: str = "ru"


@dataclass(frozen=True)
class Config:
    seed: int = 0
    device: str = "auto"
    run_name: str = "default"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    evaluate: EvaluateConfig = field(default_factory=EvaluateConfig)
    report: ReportConfig = field(default_factory=ReportConfig)


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(cast(dict[str, Any], out[key]), value)
        else:
            out[key] = value
    return out


def _load_yaml(path: Path, seen: set[Path]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"cyclic config inheritance: {path}")
    seen.add(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"config must be a mapping: {path}")
    data = cast(dict[str, Any], raw)
    parent = data.pop("extends", None)
    if parent is None:
        return data
    parent_path = (path.parent / str(parent)).resolve()
    base = _load_yaml(parent_path, seen)
    return _merge(base, data)


def _apply_overrides(data: dict[str, Any], overrides: list[str]) -> None:
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must be key=value, got {item!r}")
        value = yaml.safe_load(raw)
        parts = key.split(".")
        node = data
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = cast(dict[str, Any], child)
        node[parts[-1]] = value


def _tuple_fields(cls: type[Any], data: dict[str, Any]) -> dict[str, Any]:
    out = dict(data)
    for f in dataclasses.fields(cls):  # type: ignore[arg-type]
        if f.name in out and isinstance(out[f.name], list):
            out[f.name] = tuple(out[f.name])
    return out


def _build(cls: type[T], data: dict[str, Any]) -> T:
    names = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**_tuple_fields(cls, data))  # type: ignore[call-arg]


def _config_from_dict(data: dict[str, Any]) -> Config:
    known = {f.name for f in dataclasses.fields(Config)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown top-level keys: {sorted(unknown)}")
    nested = {
        "data": DataConfig,
        "model": ModelConfig,
        "diffusion": DiffusionConfig,
        "training": TrainingConfig,
        "mask": MaskConfig,
        "sampling": SamplingConfig,
        "evaluate": EvaluateConfig,
        "report": ReportConfig,
    }
    kwargs: dict[str, Any] = {}
    for key, cls in nested.items():
        raw = data.get(key, {})
        if not isinstance(raw, dict):
            raise ValueError(f"{key} must be a mapping")
        kwargs[key] = _build(cls, cast(dict[str, Any], raw))
    for key in ("seed", "device", "run_name"):
        if key in data:
            kwargs[key] = data[key]
    return Config(**kwargs)


def validate_config(cfg: Config) -> None:
    d = cfg.data
    if d.n_fft % 2 != 0 or d.n_fft <= 0:
        raise ValueError("data.n_fft must be a positive even number")
    if d.hop_length <= 0 or d.n_mels <= 0:
        raise ValueError("data.hop_length and data.n_mels must be positive")
    if d.duration <= 0 or d.sample_rate <= 0:
        raise ValueError("data.duration and data.sample_rate must be positive")
    if d.f_max > d.sample_rate / 2:
        raise ValueError("data.f_max must not exceed Nyquist")
    if d.clip <= 0:
        raise ValueError("data.clip must be positive")
    if min(d.train_speakers, d.val_speakers, d.test_speakers) <= 0:
        raise ValueError("speaker split sizes must be positive")
    for name in ("max_train", "max_val", "max_test", "max_rows"):
        value = getattr(d, name)
        if value is not None and value <= 0:
            raise ValueError(f"data.{name} must be positive or null")
    if cfg.model.cond_mode not in ("full", "mask", "none"):
        raise ValueError("model.cond_mode must be full, mask or none")
    if cfg.model.base_channels <= 0 or cfg.model.num_res_blocks <= 0:
        raise ValueError("model base_channels and num_res_blocks must be positive")
    if len(cfg.model.channel_mults) == 0:
        raise ValueError("model.channel_mults must not be empty")
    if cfg.diffusion.T <= 0:
        raise ValueError("diffusion.T must be positive")
    if cfg.diffusion.schedule not in ("linear", "cosine"):
        raise ValueError("diffusion.schedule must be linear or cosine")
    if not 0 < cfg.diffusion.beta_start < cfg.diffusion.beta_end < 1:
        raise ValueError("need 0 < beta_start < beta_end < 1")
    if cfg.training.epochs <= 0 or cfg.training.batch_size <= 0:
        raise ValueError("training epochs and batch_size must be positive")
    if len(cfg.training.seeds) == 0:
        raise ValueError("training.seeds must not be empty")
    lo, hi = cfg.mask.train_area
    if not 0 < lo < hi < 1:
        raise ValueError("mask.train_area must satisfy 0 < lo < hi < 1")
    if len(cfg.mask.eval_areas) == 0 or any(not 0 < a < 1 for a in cfg.mask.eval_areas):
        raise ValueError("mask.eval_areas must be in (0, 1)")
    if cfg.sampling.eval_images <= 0 or cfg.sampling.batch_size <= 0:
        raise ValueError("sampling eval_images and batch_size must be positive")


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    data = _load_yaml(Path(path), set())
    if overrides:
        _apply_overrides(data, overrides)
    cfg = _config_from_dict(data)
    validate_config(cfg)
    return cfg


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def config_to_dict(cfg: Config) -> dict[str, Any]:
    return dataclasses.asdict(cfg)


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(config_to_dict(cfg), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
