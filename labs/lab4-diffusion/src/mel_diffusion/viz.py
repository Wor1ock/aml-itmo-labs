from __future__ import annotations

import base64
import csv
import math
from pathlib import Path
from typing import Any, Iterable, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .config import Config
from .data import CachedData, make_mask
from .diffusion.schedule import DiffusionSchedule, q_sample

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 8})


def _save(fig: Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_loss_curve(csv_path: str | Path, out_path: str | Path) -> None:
    epochs: list[int] = []
    train: list[float] = []
    val: list[float] = []
    with Path(csv_path).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            epochs.append(int(row["epoch"]))
            train.append(float(row["train_loss"]))
            val.append(float(row["val_loss"]))
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    ax.plot(epochs, train, label="train")
    ax.plot(epochs, val, label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel("masked MSE")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, out_path)


def plot_schedule(schedule: DiffusionSchedule, out_path: str | Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    axes[0].plot(schedule.alpha_bar.cpu().numpy())
    axes[0].set_title("alpha_bar")
    axes[0].set_xlabel("t")
    axes[1].plot(schedule.betas.cpu().numpy())
    axes[1].set_title("beta_t")
    axes[1].set_xlabel("t")
    for ax in axes:
        ax.grid(alpha=0.3)
    _save(fig, out_path)


def _imshow(ax: Axes, image: np.ndarray, title: str = "", vmin: float = -3.0, vmax: float = 3.0) -> None:
    ax.imshow(image, origin="lower", aspect="auto", cmap="magma", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_ladder(
    x0: torch.Tensor,
    schedule: DiffusionSchedule,
    out_path: str | Path,
    t_values: Iterable[int] = (0, 100, 300, 600, 900),
) -> None:
    x0 = x0.detach().cpu()
    schedule_cpu = schedule.to(torch.device("cpu"))
    ts = [min(int(t), schedule.T - 1) for t in t_values]
    fig, axes = plt.subplots(1, len(ts), figsize=(2.0 * len(ts), 2.2))
    for ax, t in zip(np.atleast_1d(axes), ts):
        t_tensor = torch.tensor([t])
        noise = torch.randn_like(x0.unsqueeze(0))
        x_t = q_sample(x0.unsqueeze(0), t_tensor, noise, schedule_cpu)[0, 0]
        _imshow(ax, x_t.numpy(), f"t={t}")
    _save(fig, out_path)


def plot_masks(x0: torch.Tensor, masks: torch.Tensor, out_path: str | Path) -> None:
    n = min(4, x0.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(7, 2.0 * n))
    axes = np.atleast_2d(axes)
    for i in range(n):
        _imshow(axes[i, 0], x0[i, 0].detach().cpu().numpy(), "original")
        _imshow(axes[i, 1], masks[i, 0].detach().cpu().numpy(), "mask (1=known)", vmin=0, vmax=1)
        masked = (x0[i, 0] * masks[i, 0]).detach().cpu().numpy()
        _imshow(axes[i, 2], masked, "masked input")
    _save(fig, out_path)


def plot_reconstruction_grid(
    originals: torch.Tensor,
    masks: torch.Tensor,
    reconstructions: torch.Tensor,
    out_path: str | Path,
    title: str = "",
) -> None:
    n = min(4, originals.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(7, 2.0 * n))
    axes = np.atleast_2d(axes)
    for i in range(n):
        _imshow(axes[i, 0], originals[i, 0].detach().cpu().numpy(), "original")
        _imshow(axes[i, 1], (originals[i, 0] * masks[i, 0]).detach().cpu().numpy(), "masked")
        _imshow(axes[i, 2], reconstructions[i, 0].detach().cpu().numpy(), "reconstruction")
    if title:
        fig.suptitle(title)
    _save(fig, out_path)


def plot_trajectory(frames: list[torch.Tensor], out_path: str | Path) -> None:
    n = len(frames)
    if n == 0:
        return
    cols = min(8, n)
    idx = np.linspace(0, n - 1, cols).round().astype(int)
    fig, axes = plt.subplots(1, cols, figsize=(2.0 * cols, 2.2))
    for ax, i in zip(np.atleast_1d(axes), idx):
        _imshow(ax, frames[int(i)][0, 0].detach().cpu().numpy(), f"step {int(i)}")
    _save(fig, out_path)


def plot_eda(cfg: Config, data: CachedData, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(data.labels)
    n_classes = 10
    counts = np.bincount(labels, minlength=n_classes)

    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    ax.bar(np.arange(n_classes), counts)
    ax.set_xticks(np.arange(n_classes))
    ax.set_xlabel("digit")
    ax.set_ylabel("count")
    ax.set_title("class balance")
    _save(fig, out / "class_counts.png")

    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    for name, color in zip(("train", "val", "test"), ("tab:blue", "tab:orange", "tab:green")):
        split_ids = data.split[name]
        ax.hist(labels[split_ids], bins=list(np.arange(-0.5, 10.5, 1.0)), alpha=0.5, label=name, color=color)
    ax.set_xticks(np.arange(n_classes))
    ax.set_xlabel("digit")
    ax.set_title("splits")
    ax.legend()
    _save(fig, out / "split_counts.png")

    speakers = np.asarray(data.speakers)
    unique, spk_counts = np.unique(speakers, return_counts=True)
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.bar(np.arange(len(unique)), spk_counts)
    ax.set_xticks(np.arange(len(unique))[::5])
    ax.set_xticklabels(unique[::5], rotation=90)
    ax.set_ylabel("count")
    ax.set_title("speaker balance")
    _save(fig, out / "speaker_counts.png")

    fig, axes = plt.subplots(2, 5, figsize=(10, 4.2))
    for digit, ax in enumerate(axes.ravel()):
        digit_ids = np.where(labels == digit)[0]
        if len(digit_ids):
            _imshow(ax, np.asarray(data.mels[digit_ids[0]], dtype=np.float32), f"digit {digit}")
    _save(fig, out / "class_examples.png")

    sample_ids = np.arange(min(1000, len(labels)))
    values = np.asarray(data.mels[sample_ids], dtype=np.float32).ravel()
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    ax.hist(values, bins=80)
    ax.set_title("normalized log-mel values")
    _save(fig, out / "value_hist.png")

    rng = np.random.default_rng(0)
    x0 = torch.from_numpy(np.asarray(data.mels[data.split["test"][0]], dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    masks = torch.stack(
        [
            torch.from_numpy(make_mask(x0.shape[-2], x0.shape[-1], kind, area, rng)).unsqueeze(0)  # type: ignore[arg-type]
            for kind, area in (("time", 0.25), ("frequency", 0.25), ("rectangle", 0.25))
        ]
    )
    plot_masks(x0.repeat(3, 1, 1, 1), masks, out / "mask_examples.png")


def mel_to_audio(norm_mel: torch.Tensor, stats: dict[str, Any], cfg: Config, n_iter: int = 32) -> np.ndarray:
    mean = torch.tensor(stats["mean"], dtype=torch.float32).view(-1, 1)
    std = torch.tensor(stats["std"], dtype=torch.float32).view(-1, 1)
    logmel = norm_mel.detach().cpu() * std + mean
    mel = torch.exp(logmel).clamp_min(1e-6)
    inverse = torchaudio.transforms.InverseMelScale(
        n_stft=cfg.data.n_fft // 2 + 1,
        n_mels=cfg.data.n_mels,
        sample_rate=cfg.data.sample_rate,
        f_min=cfg.data.f_min,
        f_max=cfg.data.f_max,
        driver="gelsd",
    )
    griffin = torchaudio.transforms.GriffinLim(
        n_fft=cfg.data.n_fft,
        hop_length=cfg.data.hop_length,
        win_length=cfg.data.n_fft,
        power=2.0,
        n_iter=n_iter,
        length=int(round(cfg.data.duration * cfg.data.sample_rate)),
    )
    spec = inverse(mel.unsqueeze(0))
    wave = griffin(spec)
    length = int(round(cfg.data.duration * cfg.data.sample_rate))
    wave = wave.reshape(-1)
    if wave.numel() < length:
        wave = torch.nn.functional.pad(wave, (0, length - wave.numel()))
    wave = wave[:length]
    peak = wave.abs().max().clamp_min(1e-6)
    return cast(np.ndarray, (wave / peak).numpy())


def base64_file(path: str | Path, mime: str) -> str:
    data = Path(path).read_bytes()
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def fmt(value: float, digits: int = 3) -> str:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "n/a"
    return f"{value:.{digits}f}"
