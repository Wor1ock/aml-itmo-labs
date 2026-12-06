from __future__ import annotations

import copy
import csv
import logging
import random
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .config import Config, config_to_dict, resolve_device, save_config
from .data import (
    CachedData,
    MelDataset,
    build_cond,
    cache_path,
    cond_channels,
    load_cache,
    make_mask_batch,
    prepare_dataset,
)
from .diffusion.schedule import make_schedule, q_sample
from .models.classifier import SpectrogramClassifier
from .models.unet import UNet
from .viz import plot_loss_curve

log = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: Config) -> UNet:
    return UNet(
        in_channels=1 + cond_channels(cfg.model.cond_mode),
        base_channels=cfg.model.base_channels,
        channel_mults=cfg.model.channel_mults,
        num_res_blocks=cfg.model.num_res_blocks,
        time_dim=cfg.model.time_dim,
        dropout=cfg.model.dropout,
    )


class EMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.model = copy.deepcopy(model).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for ema_param, param in zip(self.model.parameters(), model.parameters()):
            ema_param.mul_(self.decay).add_(param, alpha=1.0 - self.decay)
        for ema_buf, buf in zip(self.model.buffers(), model.buffers()):
            ema_buf.copy_(buf)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = 1.0 - mask
    return cast(torch.Tensor, ((pred - target).pow(2) * weight).sum() / weight.sum().clamp_min(1.0))


def run_dir(cfg: Config, seed: int) -> Path:
    return Path("outputs") / f"{cfg.run_name}_seed{seed}"


def _val_loss(
    model: nn.Module,
    data: CachedData,
    cfg: Config,
    device: torch.device,
    schedule: Any,
    seed: int,
) -> float:
    indices = data.split["val"][: cfg.training.val_samples]
    if not indices:
        return float("nan")
    dataset = MelDataset(data.mels, data.labels, indices)
    loader = DataLoader(dataset, batch_size=cfg.training.batch_size, shuffle=False, num_workers=0)
    total = 0.0
    count = 0
    model.eval()
    with torch.no_grad():
        for batch_idx, (x0, _) in enumerate(loader):
            x0 = x0.unsqueeze(1).to(device)
            b = x0.shape[0]
            t = torch.randint(0, cfg.diffusion.T, (b,), device=device)
            noise = torch.randn_like(x0)
            x_t = q_sample(x0, t, noise, schedule)
            mask = make_mask_batch(
                b,
                x0.shape[2],
                x0.shape[3],
                cfg.mask.eval_types,
                (cfg.mask.eval_areas[0], cfg.mask.eval_areas[-1]),
                seed + batch_idx,
            ).to(device)
            cond = build_cond(x0, mask, cfg.model.cond_mode)
            pred = model(torch.cat([x_t, cond], dim=1), t)
            total += float(masked_mse(pred, noise, mask).item()) * b
            count += b
    return total / max(count, 1)


def train(cfg: Config, seed: int, device: torch.device | None = None, force: bool = False) -> Path:
    device = device or resolve_device(cfg.device)
    out = run_dir(cfg, seed)
    if (out / "model.pt").exists() and not force:
        log.info("checkpoint exists, skipping: %s", out / "model.pt")
        return out
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    seed_everything(seed)

    data = load_cache(cfg)
    schedule = make_schedule(cfg.diffusion).to(device)
    train_ds = MelDataset(data.mels, data.labels, data.split["train"])
    loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        drop_last=True,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(seed),
    )
    model = build_model(cfg).to(device)
    ema = EMA(model, cfg.training.ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)

    best_val = float("inf")
    stale = 0
    history: list[dict[str, float | int]] = []
    start = time.time()
    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        epoch_start = time.time()
        for step, (x0, _) in enumerate(loader):
            x0 = x0.unsqueeze(1).to(device, non_blocking=True)
            b = x0.shape[0]
            t = torch.randint(0, cfg.diffusion.T, (b,), device=device)
            noise = torch.randn_like(x0)
            x_t = q_sample(x0, t, noise, schedule)
            mask_seed = seed * 1_000_003 + epoch * 10_007 + step
            mask = make_mask_batch(
                b,
                x0.shape[2],
                x0.shape[3],
                cfg.mask.train_types,
                cfg.mask.train_area,
                mask_seed,
            ).to(device)
            cond = build_cond(x0, mask, cfg.model.cond_mode)
            pred = model(torch.cat([x_t, cond], dim=1), t)
            loss = masked_mse(pred, noise, mask)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            if cfg.training.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            optimizer.step()
            ema.update(model)

            running += float(loss.item()) * b
            seen += b
            if cfg.training.log_every > 0 and (step + 1) % cfg.training.log_every == 0:
                log.info(
                    "seed %d epoch %d step %d loss %.5f",
                    seed,
                    epoch,
                    step + 1,
                    running / max(seen, 1),
                )

        train_loss = running / max(seen, 1)
        val_loss = _val_loss(ema.model, data, cfg, device, schedule, seed + 77)
        elapsed = time.time() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "seconds": elapsed,
            }
        )
        log.info("seed %d epoch %d train %.5f val %.5f (%.1fs)", seed, epoch, train_loss, val_loss, elapsed)
        with (out / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["epoch", "train_loss", "val_loss", "seconds"])
            writer.writeheader()
            writer.writerows(history)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            stale = 0
            torch.save(
                {
                    "state_dict": ema.model.state_dict(),
                    "raw_state_dict": model.state_dict(),
                    "config": config_to_dict(cfg),
                    "stats": data.stats,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "seed": seed,
                },
                out / "model.pt",
            )
        else:
            stale += 1
            if stale >= cfg.training.patience:
                log.info("early stopping at epoch %d", epoch)
                break

    total = time.time() - start
    (out / "train_summary.txt").write_text(
        f"seed={seed}\nepochs={len(history)}\nbest_val={best_val:.6f}\nseconds={total:.1f}\n",
        encoding="utf-8",
    )
    plot_loss_curve(out / "history.csv", out / "loss.png")
    log.info("training finished in %.1fs; checkpoint %s", total, out / "model.pt")
    return out


def load_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[UNet, dict[str, Any], Config]:
    device = device or torch.device("cpu")
    payload = torch.load(path, map_location=device, weights_only=False)
    raw = payload["config"]
    from .config import _config_from_dict, validate_config

    cfg = _config_from_dict(raw)
    validate_config(cfg)
    model = build_model(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload, cfg


def train_classifier(cfg: Config, device: torch.device | None = None, force: bool = False) -> Path:
    device = device or resolve_device(cfg.device)
    out = Path("outputs") / "classifier.pt"
    if out.exists() and not force:
        return out
    data = load_cache(cfg)
    seed_everything(cfg.seed + 101)
    train_ds = MelDataset(data.mels, data.labels, data.split["train"])
    val_ds = MelDataset(data.mels, data.labels, data.split["val"])
    test_ds = MelDataset(data.mels, data.labels, data.split["test"])
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.evaluate.classifier_batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.evaluate.classifier_batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=cfg.evaluate.classifier_batch_size, shuffle=False, num_workers=0)

    model = SpectrogramClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.evaluate.classifier_lr)
    best_acc = 0.0
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, cfg.evaluate.classifier_epochs + 1):
        model.train()
        for x, y in train_loader:
            x = x.unsqueeze(1).to(device)
            y = y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
        val_acc = _accuracy(model, val_loader, device)
        log.info("classifier epoch %d val acc %.4f", epoch, val_acc)
        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    test_acc = _accuracy(model, test_loader, device)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": config_to_dict(cfg),
            "stats": data.stats,
            "val_acc": best_acc,
            "test_acc": test_acc,
        },
        out,
    )
    log.info("classifier saved to %s (val %.4f, test %.4f)", out, best_acc, test_acc)
    return out


@torch.no_grad()
def _accuracy(model: nn.Module, loader: DataLoader[tuple[torch.Tensor, int]], device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.unsqueeze(1).to(device)
        y = y.to(device)
        pred = model(x).argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += y.numel()
    return correct / max(total, 1)


def load_classifier(cfg: Config, device: torch.device | None = None) -> SpectrogramClassifier:
    device = device or resolve_device(cfg.device)
    path = Path("outputs") / "classifier.pt"
    if not path.exists():
        train_classifier(cfg, device)
    payload = torch.load(path, map_location=device, weights_only=False)
    model = SpectrogramClassifier().to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
