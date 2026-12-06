from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mel_diffusion.config import Config, load_config


def _write_cache(root: Path, cfg: Config) -> None:
    cache = root / "cache" / cfg.data.cache_tag
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    mels = rng.normal(size=(8, cfg.data.n_mels, 101)).astype(np.float16)
    np.save(cache / "mels.npy", mels)
    np.save(cache / "labels.npy", np.arange(8, dtype=np.int8) % 4)
    np.save(cache / "speakers.npy", np.asarray([f"s{i % 4}" for i in range(8)], dtype="<U8"))
    split = {"train": [0, 1, 2, 3], "val": [4, 5], "test": [6, 7]}
    (cache / "split.json").write_text(json.dumps({"speakers": {}, "indices": split}), encoding="utf-8")
    stats = {
        "mean": [0.0] * cfg.data.n_mels,
        "std": [1.0] * cfg.data.n_mels,
        "clip": 3.0,
        "sample_rate": 16000,
        "n_mels": cfg.data.n_mels,
        "frames": 101,
        "duration": 1.0,
        "n_fft": 400,
        "hop_length": 160,
    }
    (cache / "stats.json").write_text(json.dumps(stats), encoding="utf-8")


@pytest.fixture()
def synthetic_cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    root = Path(__file__).resolve().parents[1]
    cache_dir = str((tmp_path / "cache").as_posix())
    overrides = [
        f"data.cache_dir={cache_dir}",
        "data.max_train=4",
        "data.max_val=2",
        "data.max_test=2",
        "model.cond_mode=full",
        "model.base_channels=8",
        "model.channel_mults=[1]",
        "model.num_res_blocks=1",
        "model.time_dim=16",
        "diffusion.T=5",
        "training.epochs=1",
        "training.batch_size=2",
        "training.val_samples=2",
        "training.seeds=[0]",
        "training.log_every=1",
        "mask.train_types=[rectangle]",
        "mask.train_area=[0.1, 0.3]",
        "mask.eval_types=[rectangle]",
        "mask.eval_areas=[0.25]",
        "mask.eval_seeds=[0]",
        "sampling.ddpm_steps=5",
        "sampling.ddim_steps=[1, 2]",
        "sampling.eval_images=4",
        "sampling.batch_size=2",
        "evaluate.classifier_epochs=1",
        "evaluate.classifier_batch_size=2",
        "run_name=test",
        f"report.output={(tmp_path / 'report' / 'index.html').as_posix()}",
    ]
    cfg = load_config(root / "configs" / "smoke.yaml", overrides)
    _write_cache(tmp_path, cfg)
    monkeypatch.chdir(tmp_path)
    return cfg
