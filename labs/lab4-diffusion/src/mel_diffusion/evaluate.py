from __future__ import annotations

import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config, resolve_device
from .data import MelDataset, load_cache, make_mask
from .diffusion.samplers import sample_inpaint
from .diffusion.schedule import make_schedule
from .metrics import bootstrap_ci, frechet_distance, psnr_values, ssim_values
from .train import load_checkpoint, load_classifier, run_dir

log = logging.getLogger(__name__)


def _masks_for(kind: str, area: float, seed: int, n: int, height: int, width: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    masks = [torch.from_numpy(make_mask(height, width, kind, area, rng)) for _ in range(n)]  # type: ignore[arg-type]
    return torch.stack(masks).unsqueeze(1)


@torch.no_grad()
def _sample_set(
    model: torch.nn.Module,
    x0: torch.Tensor,
    masks: torch.Tensor,
    cfg: Config,
    schedule: Any,
    sampler: str,
    steps: int | None,
    device: torch.device,
    seed_offset: int = 0,
) -> tuple[torch.Tensor, float]:
    n = x0.shape[0]
    preds: list[torch.Tensor] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(0, n, cfg.sampling.batch_size):
        xb = x0[i : i + cfg.sampling.batch_size].to(device)
        mb = masks[i : i + cfg.sampling.batch_size].to(device)
        out = sample_inpaint(
            model,
            xb,
            mb,
            cfg.model.cond_mode,
            schedule,
            sampler=sampler,  # type: ignore[arg-type]
            steps=steps,
            seed=1000 + seed_offset + i,
            x0_clip=cfg.sampling.x0_clip,
        )
        preds.append(out.cpu())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return torch.cat(preds), elapsed / max(n, 1)


@torch.no_grad()
def _classifier_acc(classifier: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device, batch: int) -> float:
    correct = 0
    total = 0
    for i in range(0, x.shape[0], batch):
        xb = x[i : i + batch].to(device)
        yb = y[i : i + batch].to(device)
        pred = classifier(xb).argmax(dim=1)
        correct += int((pred == yb).sum().item())
        total += yb.numel()
    return correct / max(total, 1)


@torch.no_grad()
def _features(classifier: torch.nn.Module, x: torch.Tensor, device: torch.device, batch: int) -> np.ndarray:
    out: list[np.ndarray] = []
    for i in range(0, x.shape[0], batch):
        xb = x[i : i + batch].to(device)
        out.append(classifier.encode(xb).cpu().numpy())
    return np.concatenate(out, axis=0)


def _setting_metrics(
    pred: torch.Tensor,
    x0: torch.Tensor,
    mask: torch.Tensor,
    cfg: Config,
    elapsed: float,
    classifier: torch.nn.Module,
    y: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    psnr = psnr_values(pred, x0, mask, cfg.data.clip)
    ssim = ssim_values(pred, x0, mask, cfg.data.clip)
    acc = _classifier_acc(classifier, pred, y, device, cfg.evaluate.classifier_batch_size)
    p_mean, p_lo, p_hi = bootstrap_ci(psnr)
    s_mean, s_lo, s_hi = bootstrap_ci(ssim)
    return {
        "psnr": p_mean,
        "psnr_ci": [p_lo, p_hi],
        "ssim": s_mean,
        "ssim_ci": [s_lo, s_hi],
        "acc": acc,
        "time_s_per_sample": elapsed,
        "n": int(pred.shape[0]),
    }


def evaluate(cfg: Config, seed: int, device: torch.device | None = None, force: bool = False) -> Path:
    device = device or resolve_device(cfg.device)
    out = run_dir(cfg, seed)
    metrics_path = out / "metrics.json"
    if metrics_path.exists() and not force:
        log.info("metrics exist, skipping: %s", metrics_path)
        return metrics_path

    model, payload, ckpt_cfg = load_checkpoint(out / "model.pt", device)
    ckpt_cfg = dataclasses.replace(
        ckpt_cfg,
        sampling=cfg.sampling,
        evaluate=cfg.evaluate,
        mask=cfg.mask,
        device=cfg.device,
    )
    data = load_cache(ckpt_cfg)
    classifier = load_classifier(ckpt_cfg, device)
    classifier_payload = torch.load(Path("outputs") / "classifier.pt", map_location="cpu", weights_only=False)
    schedule = make_schedule(ckpt_cfg.diffusion).to(device)
    clip = ckpt_cfg.data.clip

    indices = data.split["test"][: ckpt_cfg.sampling.eval_images]
    if not indices:
        raise ValueError("empty test split")
    x0 = torch.stack([torch.from_numpy(np.asarray(data.mels[i], dtype=np.float32)) for i in indices]).unsqueeze(1)
    y = torch.tensor([int(data.labels[i]) for i in indices], dtype=torch.long)
    height, width = x0.shape[2], x0.shape[3]
    n = x0.shape[0]

    ref_kind = "rectangle"
    ref_area = 0.25
    ref_seed = ckpt_cfg.mask.eval_seeds[0]
    ref_mask = _masks_for(ref_kind, ref_area, ref_seed, n, height, width)
    x0_dev = x0.to(device)

    real_acc = _classifier_acc(classifier, x0, y, device, ckpt_cfg.evaluate.classifier_batch_size)
    train_mean = np.asarray(data.mels[data.split["train"]], dtype=np.float32).mean(axis=(0, 2))
    mean_tensor = torch.from_numpy(train_mean).view(1, ckpt_cfg.data.n_mels, 1)
    fill = x0 * ref_mask + mean_tensor * (1.0 - ref_mask)
    fill_metrics = _setting_metrics(fill, x0, ref_mask, ckpt_cfg, 0.0, classifier, y, device)

    samplers: dict[str, Any] = {}
    for steps in ckpt_cfg.sampling.ddim_steps:
        pred, elapsed = _sample_set(model, x0_dev, ref_mask, ckpt_cfg, schedule, "ddim", int(steps), device)
        key = f"ddim_{steps}"
        samplers[key] = _setting_metrics(pred, x0, ref_mask, ckpt_cfg, elapsed, classifier, y, device)
        log.info("seed %d %s ref: psnr %.2f ssim %.3f acc %.3f", seed, key, samplers[key]["psnr"], samplers[key]["ssim"], samplers[key]["acc"])

    ddpm_steps = min(ckpt_cfg.sampling.ddpm_steps, ckpt_cfg.diffusion.T)
    pred, elapsed = _sample_set(model, x0_dev, ref_mask, ckpt_cfg, schedule, "ddpm", ddpm_steps, device)
    samplers["ddpm"] = _setting_metrics(pred, x0, ref_mask, ckpt_cfg, elapsed, classifier, y, device)
    log.info("seed %d ddpm ref: psnr %.2f ssim %.3f acc %.3f", seed, samplers["ddpm"]["psnr"], samplers["ddpm"]["ssim"], samplers["ddpm"]["acc"])

    main_steps = 50 if 50 in ckpt_cfg.sampling.ddim_steps else int(ckpt_cfg.sampling.ddim_steps[-1])
    by_mask: dict[str, Any] = {}
    for kind in ckpt_cfg.mask.eval_types:
        for area in ckpt_cfg.mask.eval_areas:
            for mask_seed in ckpt_cfg.mask.eval_seeds:
                masks = _masks_for(kind, float(area), int(mask_seed), n, height, width)
                pred, elapsed = _sample_set(model, x0_dev, masks, ckpt_cfg, schedule, "ddim", main_steps, device)
                key = f"{kind}@{area}@{mask_seed}"
                by_mask[key] = _setting_metrics(pred, x0, masks, ckpt_cfg, elapsed, classifier, y, device)

    overall: dict[str, Any] = {}
    for kind in ckpt_cfg.mask.eval_types:
        for area in ckpt_cfg.mask.eval_areas:
            for mask_seed in ckpt_cfg.mask.eval_seeds:
                overall[f"{kind}@{area}@{mask_seed}"] = by_mask[f"{kind}@{area}@{mask_seed}"]

    diversity: dict[str, Any] = {}
    div_n = min(8, n)
    div_masks = _masks_for(ref_kind, ref_area, ref_seed, div_n, height, width)
    div_x0 = x0[:div_n].to(device)
    ddpm_samples = []
    for s in range(4):
        pred, _ = _sample_set(
            model,
            div_x0,
            div_masks,
            ckpt_cfg,
            schedule,
            "ddpm",
            ddpm_steps,
            device,
            seed_offset=s * 10_000,
        )
        ddpm_samples.append(pred)
    stack = torch.stack(ddpm_samples)
    hole = (1.0 - div_masks).expand_as(stack[0])
    ddpm_std = float(stack.std(dim=0)[hole > 0.5].mean().item())
    ddim_a, _ = _sample_set(model, div_x0, div_masks, ckpt_cfg, schedule, "ddim", main_steps, device)
    ddim_b, _ = _sample_set(model, div_x0, div_masks, ckpt_cfg, schedule, "ddim", main_steps, device)
    ddim_std = float((ddim_a - ddim_b).abs().max().item())
    diversity = {"ddpm_std": ddpm_std, "ddim_max_diff_same_seed": ddim_std}

    feature_fid = None
    if ckpt_cfg.evaluate.feature_fid:
        best_key = f"ddim_{main_steps}"
        pred, _ = _sample_set(model, x0_dev, ref_mask, ckpt_cfg, schedule, "ddim", main_steps, device)
        feat_real = _features(classifier, x0, device, ckpt_cfg.evaluate.classifier_batch_size)
        feat_fake = _features(classifier, pred, device, ckpt_cfg.evaluate.classifier_batch_size)
        feature_fid = frechet_distance(feat_real, feat_fake)

    payload_metrics: dict[str, Any] = {
        "run_name": ckpt_cfg.run_name,
        "seed": seed,
        "n_images": n,
        "model_params": int(sum(p.numel() for p in model.parameters())),
        "reference_mask": {"kind": ref_kind, "area": ref_area, "seed": ref_seed},
        "classifier": {
            "real_acc": real_acc,
            "mean_fill_acc": fill_metrics["acc"],
            "test_acc_full": classifier_payload.get("test_acc"),
        },
        "mean_fill": fill_metrics,
        "samplers": samplers,
        "by_mask": by_mask,
        "overall_ddim_50": overall,
        "diversity": diversity,
        "feature_fid": feature_fid,
    }
    metrics_path.write_text(json.dumps(payload_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info("metrics written to %s", metrics_path)
    return metrics_path
