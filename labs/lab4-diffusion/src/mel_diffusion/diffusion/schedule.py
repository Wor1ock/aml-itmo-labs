from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..config import DiffusionConfig


@dataclass
class DiffusionSchedule:
    T: int
    betas: torch.Tensor
    alphas: torch.Tensor
    alpha_bar: torch.Tensor
    sqrt_alpha_bar: torch.Tensor
    sqrt_one_minus_alpha_bar: torch.Tensor
    posterior_variance: torch.Tensor

    def to(self, device: torch.device) -> "DiffusionSchedule":
        return DiffusionSchedule(
            T=self.T,
            betas=self.betas.to(device),
            alphas=self.alphas.to(device),
            alpha_bar=self.alpha_bar.to(device),
            sqrt_alpha_bar=self.sqrt_alpha_bar.to(device),
            sqrt_one_minus_alpha_bar=self.sqrt_one_minus_alpha_bar.to(device),
            posterior_variance=self.posterior_variance.to(device),
        )


def _linear_betas(cfg: DiffusionConfig) -> torch.Tensor:
    return torch.linspace(cfg.beta_start, cfg.beta_end, cfg.T, dtype=torch.float64)


def _cosine_betas(cfg: DiffusionConfig) -> torch.Tensor:
    s = 0.008
    steps = torch.arange(cfg.T + 1, dtype=torch.float64)
    f = torch.cos(((steps / cfg.T + s) / (1.0 + s)) * (math.pi / 2.0)).pow(2)
    alpha_bar = f[1:] / f[0]
    betas = 1.0 - alpha_bar / torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])
    return torch.clamp(betas, min=1e-4, max=0.999)


def make_schedule(cfg: DiffusionConfig) -> DiffusionSchedule:
    if cfg.schedule == "linear":
        betas = _linear_betas(cfg)
    elif cfg.schedule == "cosine":
        betas = _cosine_betas(cfg)
    else:
        raise ValueError(f"unknown schedule: {cfg.schedule}")
    betas = betas.float()
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    if not bool(torch.all(alpha_bar[1:] < alpha_bar[:-1])):
        raise ValueError("alpha_bar must be strictly decreasing")
    alpha_bar_prev = torch.cat([torch.ones(1), alpha_bar[:-1]])
    posterior_variance = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
    return DiffusionSchedule(
        T=cfg.T,
        betas=betas,
        alphas=alphas,
        alpha_bar=alpha_bar,
        sqrt_alpha_bar=torch.sqrt(alpha_bar),
        sqrt_one_minus_alpha_bar=torch.sqrt(1.0 - alpha_bar),
        posterior_variance=posterior_variance,
    )


def extract(values: torch.Tensor, t: torch.Tensor, ndim: int) -> torch.Tensor:
    out = values.gather(0, t)
    return out.reshape(t.shape[0], *([1] * (ndim - 1)))


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, schedule: DiffusionSchedule) -> torch.Tensor:
    return (
        extract(schedule.sqrt_alpha_bar, t, x0.ndim) * x0
        + extract(schedule.sqrt_one_minus_alpha_bar, t, x0.ndim) * noise
    )
