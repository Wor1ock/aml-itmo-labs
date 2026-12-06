from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, cast

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from huggingface_hub import hf_hub_download

from .config import CondMode, Config

log = logging.getLogger(__name__)

MaskKind = Literal["time", "frequency", "rectangle", "multi_rectangle"]

_PARQUET_FILES: dict[str, int] = {"train": 3, "test": 1}


@dataclass(frozen=True)
class CachedData:
    mels: np.ndarray
    labels: np.ndarray
    speakers: np.ndarray
    split: dict[str, list[int]]
    stats: dict[str, Any]
    path: Path


def cache_path(cfg: Config) -> Path:
    return Path(cfg.data.cache_dir) / cfg.data.cache_tag


def _download_parquet(cfg: Config) -> list[Path]:
    paths: list[Path] = []
    for split, count in _PARQUET_FILES.items():
        for i in range(count):
            filename = f"default/{split}/{i:04d}.parquet"
            path = hf_hub_download(
                repo_id=cfg.data.dataset,
                filename=filename,
                repo_type="dataset",
                revision="refs/convert/parquet",
            )
            paths.append(Path(path))
    return paths


def _resample(wave: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return wave
    tensor = torch.from_numpy(wave).unsqueeze(0)
    out = torchaudio.functional.resample(tensor, sr, target_sr)
    return cast(np.ndarray, out.squeeze(0).numpy())


def _decode_audio(field: Any, target_sr: int) -> np.ndarray:
    if isinstance(field, dict):
        data = field.get("bytes")
        path = field.get("path")
    else:
        data = getattr(field, "bytes", None)
        path = getattr(field, "path", None)
    if data is None:
        if path is None:
            raise ValueError("audio field has neither bytes nor path")
        wave, sr = sf.read(str(path), dtype="float32", always_2d=True)
    else:
        wave, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = wave.mean(axis=1)
    return _resample(mono, int(sr), target_sr)


def _make_mel(cfg: Config) -> torchaudio.transforms.MelSpectrogram:
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=cfg.data.sample_rate,
        n_fft=cfg.data.n_fft,
        hop_length=cfg.data.hop_length,
        n_mels=cfg.data.n_mels,
        f_min=cfg.data.f_min,
        f_max=cfg.data.f_max,
        power=2.0,
        center=True,
        pad_mode="reflect",
    )


def _logmel(wave: np.ndarray, transform: torchaudio.transforms.MelSpectrogram, cfg: Config) -> np.ndarray:
    length = int(round(cfg.data.duration * cfg.data.sample_rate))
    if wave.shape[0] < length:
        wave = np.pad(wave, (0, length - wave.shape[0]))
    elif wave.shape[0] > length:
        start = (wave.shape[0] - length) // 2
        wave = wave[start : start + length]
    tensor = torch.from_numpy(wave.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        mel = transform(tensor)
        logmel = torch.log(mel + 1e-6)
    return logmel.squeeze(0).numpy().astype(np.float32)


def _iter_rows(paths: Iterable[Path]) -> Iterable[tuple[Any, int, str]]:
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=256):
            audio_col = batch.column("audio").to_pylist()
            digit_col = batch.column("digit").to_pylist()
            speaker_col = batch.column("speaker_id").to_pylist()
            for audio, digit, speaker in zip(audio_col, digit_col, speaker_col):
                yield audio, int(digit), str(speaker)


def _speaker_split(speakers: list[str], cfg: Config) -> dict[str, list[str]]:
    unique = sorted(set(speakers))
    n_train = cfg.data.train_speakers
    n_val = cfg.data.val_speakers
    n_test = cfg.data.test_speakers
    if n_train + n_val + n_test > len(unique):
        raise ValueError(f"speaker split asks for {n_train + n_val + n_test} of {len(unique)} speakers")
    train = unique[:n_train]
    val = unique[n_train : n_train + n_val]
    test = unique[n_train + n_val : n_train + n_val + n_test]
    return {"train": train, "val": val, "test": test}


def _indices_for_split(speakers: list[str], split: dict[str, list[str]], cfg: Config, seed: int) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for name, names in split.items():
        indices = [i for i, spk in enumerate(speakers) if spk in set(names)]
        if name == "train":
            rng = np.random.default_rng(seed)
            rng.shuffle(indices)
            limit = cfg.data.max_train
        elif name == "val":
            limit = cfg.data.max_val
        else:
            limit = cfg.data.max_test
        if limit is not None:
            indices = indices[:limit]
        out[name] = indices
    return out


def prepare_dataset(cfg: Config, force: bool = False) -> CachedData:
    out = cache_path(cfg)
    if (out / "mels.npy").exists() and not force:
        return load_cache(cfg)

    out.mkdir(parents=True, exist_ok=True)
    log.info("downloading %s parquet files", cfg.data.dataset)
    paths = _download_parquet(cfg)
    transform = _make_mel(cfg)

    mels: list[np.ndarray] = []
    labels: list[int] = []
    speakers: list[str] = []
    for i, (audio, digit, speaker) in enumerate(_iter_rows(paths)):
        wave = _decode_audio(audio, cfg.data.sample_rate)
        mels.append(_logmel(wave, transform, cfg).astype(np.float16))
        labels.append(digit)
        speakers.append(speaker)
        if (i + 1) % 2000 == 0:
            log.info("decoded %d rows", i + 1)
        if cfg.data.max_rows is not None and i + 1 >= cfg.data.max_rows:
            log.info("stopping after data.max_rows=%d", cfg.data.max_rows)
            break

    all_mels = np.stack(mels).astype(np.float16)
    all_labels = np.asarray(labels, dtype=np.int8)
    all_speakers = np.asarray(speakers, dtype="<U16")
    split_names = _speaker_split(speakers, cfg)
    split_idx = _indices_for_split(speakers, split_names, cfg, cfg.seed)

    train_idx = np.asarray(split_idx["train"], dtype=np.int64)
    if train_idx.size == 0:
        raise ValueError("empty train split")
    total = np.zeros((1, cfg.data.n_mels, 1), dtype=np.float64)
    total_sq = np.zeros((1, cfg.data.n_mels, 1), dtype=np.float64)
    for start in range(0, train_idx.size, 2048):
        chunk = all_mels[train_idx[start : start + 2048]].astype(np.float32)
        total += chunk.sum(axis=(0, 2), keepdims=True)  # (1, n_mels, 1)
        total_sq += np.square(chunk).sum(axis=(0, 2), keepdims=True)
    mean = (total / (train_idx.size * all_mels.shape[2])).astype(np.float32)  # (1, n_mels, 1)
    var = total_sq / (train_idx.size * all_mels.shape[2]) - np.square(mean)
    std = np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)

    norm = np.empty_like(all_mels)
    for start in range(0, all_mels.shape[0], 2048):
        chunk = all_mels[start : start + 2048].astype(np.float32)
        chunk = (chunk - mean) / std
        norm[start : start + 2048] = np.clip(chunk, -cfg.data.clip, cfg.data.clip).astype(np.float16)

    np.save(out / "mels.npy", norm)
    np.save(out / "labels.npy", all_labels)
    np.save(out / "speakers.npy", all_speakers)
    stats = {
        "mean": mean.reshape(-1).tolist(),
        "std": std.reshape(-1).tolist(),
        "clip": cfg.data.clip,
        "sample_rate": cfg.data.sample_rate,
        "n_mels": cfg.data.n_mels,
        "frames": int(norm.shape[2]),
        "duration": cfg.data.duration,
        "n_fft": cfg.data.n_fft,
        "hop_length": cfg.data.hop_length,
    }
    (out / "split.json").write_text(
        json.dumps({"speakers": split_names, "indices": split_idx}, indent=2),
        encoding="utf-8",
    )
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log.info("cache written to %s: %d rows, splits %s", out, len(all_labels), {k: len(v) for k, v in split_idx.items()})
    return load_cache(cfg)


def load_cache(cfg: Config) -> CachedData:
    path = cache_path(cfg)
    mels = np.load(path / "mels.npy", mmap_mode="r")
    labels = np.load(path / "labels.npy")
    speakers = np.load(path / "speakers.npy")
    split = json.loads((path / "split.json").read_text(encoding="utf-8"))["indices"]
    stats = json.loads((path / "stats.json").read_text(encoding="utf-8"))
    return CachedData(mels=mels, labels=labels, speakers=speakers, split=split, stats=stats, path=path)


class MelDataset(torch.utils.data.Dataset[tuple[torch.Tensor, int]]):
    def __init__(self, mels: np.ndarray, labels: np.ndarray, indices: list[int]) -> None:
        self.mels = mels
        self.labels = labels
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        index = self.indices[item]
        x = torch.from_numpy(np.asarray(self.mels[index], dtype=np.float32))
        return x, int(self.labels[index])


def _random_rect(rng: np.random.Generator, height: int, width: int, area: float) -> tuple[int, int, int, int]:
    aspect = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
    h = int(round(np.sqrt(area * height * width * aspect)))
    w = int(round(area * height * width / max(h, 1)))
    h = max(1, min(height, h))
    w = max(1, min(width, w))
    top = int(rng.integers(0, height - h + 1))
    left = int(rng.integers(0, width - w + 1))
    return top, left, h, w


def make_mask(
    height: int,
    width: int,
    kind: MaskKind,
    area: float,
    rng: np.random.Generator,
) -> np.ndarray:
    mask = np.ones((height, width), dtype=np.float32)
    area = float(np.clip(area, 0.01, 0.9))
    if kind == "time":
        w = max(1, int(round(area * width)))
        left = int(rng.integers(0, width - w + 1))
        mask[:, left : left + w] = 0.0
    elif kind == "frequency":
        h = max(1, int(round(area * height)))
        top = int(rng.integers(0, height - h + 1))
        mask[top : top + h, :] = 0.0
    elif kind == "rectangle":
        top, left, h, w = _random_rect(rng, height, width, area)
        mask[top : top + h, left : left + w] = 0.0
    elif kind == "multi_rectangle":
        count = int(rng.integers(2, 4))
        for _ in range(count):
            top, left, h, w = _random_rect(rng, height, width, area / count)
            mask[top : top + h, left : left + w] = 0.0
    else:
        raise ValueError(f"unknown mask kind: {kind}")
    if mask.sum() == 0:
        mask[int(rng.integers(height)), int(rng.integers(width))] = 1.0
    if mask.sum() == mask.size:
        mask[int(rng.integers(height)), int(rng.integers(width))] = 0.0
    return mask


def make_mask_batch(
    batch_size: int,
    height: int,
    width: int,
    kinds: tuple[str, ...],
    area_range: tuple[float, float],
    seed: int,
) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    masks = []
    for _ in range(batch_size):
        kind = str(rng.choice(list(kinds)))
        area = float(rng.uniform(*area_range))
        masks.append(make_mask(height, width, kind, area, rng))  # type: ignore[arg-type]
    return torch.from_numpy(np.stack(masks)).unsqueeze(1)


def cond_channels(mode: CondMode) -> int:
    return {"full": 2, "mask": 1, "none": 0}[mode]


def build_cond(x0: torch.Tensor, mask: torch.Tensor, mode: CondMode) -> torch.Tensor:
    if mode == "full":
        return torch.cat([mask, x0 * mask], dim=1)
    if mode == "mask":
        return mask
    if mode == "none":
        return x0.new_zeros((x0.shape[0], 0, x0.shape[2], x0.shape[3]))
    raise ValueError(f"unknown cond mode: {mode}")
