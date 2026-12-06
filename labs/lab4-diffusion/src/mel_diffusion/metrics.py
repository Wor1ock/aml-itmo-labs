from __future__ import annotations

from typing import Iterable, cast

import numpy as np
import torch
import torch.nn.functional as F


def to_unit(x: torch.Tensor, clip: float) -> torch.Tensor:
    return ((x + clip) / (2.0 * clip)).clamp(0.0, 1.0)


def masked_mse_values(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = (pred - target).pow(2) * (1.0 - mask)
    denom = (1.0 - mask).sum(dim=(1, 2, 3)).clamp_min(1.0)
    return cast(torch.Tensor, diff.sum(dim=(1, 2, 3)) / denom)


def psnr_values(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, clip: float) -> np.ndarray:
    mse = masked_mse_values(to_unit(pred, clip), to_unit(target, clip), mask).clamp_min(1e-12)
    return (10.0 * torch.log10(1.0 / mse)).cpu().numpy()


def _gaussian_kernel(size: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords.pow(2)) / (2.0 * sigma * sigma))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None, :, :]


def ssim_map(x: torch.Tensor, y: torch.Tensor, window: int = 7, sigma: float = 1.5) -> torch.Tensor:
    kernel = _gaussian_kernel(window, sigma, x.device)
    pad = window // 2
    mu_x = F.conv2d(x, kernel, padding=pad)
    mu_y = F.conv2d(y, kernel, padding=pad)
    sigma_x = F.conv2d(x * x, kernel, padding=pad) - mu_x.pow(2)
    sigma_y = F.conv2d(y * y, kernel, padding=pad) - mu_y.pow(2)
    sigma_xy = F.conv2d(x * y, kernel, padding=pad) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    return ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2)
    )


def ssim_values(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, clip: float) -> np.ndarray:
    x = to_unit(pred, clip)
    y = to_unit(target, clip)
    sim = ssim_map(x, y)
    denom = (1.0 - mask).sum(dim=(1, 2, 3)).clamp_min(1.0)
    values = (sim * (1.0 - mask)).sum(dim=(1, 2, 3)) / denom
    return cast(np.ndarray, values.cpu().numpy())


def bootstrap_ci(values: Iterable[float], n_boot: int = 1000, alpha: float = 0.05) -> tuple[float, float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    rng = np.random.default_rng(0)
    samples = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    lo = float(np.quantile(samples, alpha / 2))
    hi = float(np.quantile(samples, 1 - alpha / 2))
    return mean, lo, hi


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float((logits.argmax(dim=1) == labels).float().mean().item())


def _sqrtm_psd(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    values = np.clip(values, 0.0, None)
    return cast(np.ndarray, (vectors * np.sqrt(values)) @ vectors.T)


def frechet_distance(features_a: np.ndarray, features_b: np.ndarray) -> float:
    mu_a = features_a.mean(axis=0)
    mu_b = features_b.mean(axis=0)
    cov_a = np.cov(features_a, rowvar=False)
    cov_b = np.cov(features_b, rowvar=False)
    diff = mu_a - mu_b
    covmean = _sqrtm_psd(cov_a @ cov_b)
    return float(diff @ diff + np.trace(cov_a + cov_b - 2.0 * covmean))
