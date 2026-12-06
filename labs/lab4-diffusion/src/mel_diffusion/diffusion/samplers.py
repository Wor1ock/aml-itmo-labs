from __future__ import annotations

from typing import Literal, cast

import torch

from ..config import CondMode
from .schedule import DiffusionSchedule, q_sample

SamplerName = Literal["ddpm", "ddim"]


def _eps(
    model: torch.nn.Module,
    x: torch.Tensor,
    cond: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    return cast(torch.Tensor, model(torch.cat([x, cond], dim=1), t))


def _t_batch(value: int, batch: int, device: torch.device) -> torch.Tensor:
    return torch.full((batch,), int(value), device=device, dtype=torch.long)


def ddpm_sample(
    model: torch.nn.Module,
    x0: torch.Tensor,
    mask: torch.Tensor,
    cond: torch.Tensor,
    schedule: DiffusionSchedule,
    generator: torch.Generator | None = None,
    frames: list[torch.Tensor] | None = None,
    frame_stride: int = 50,
    seed: int | None = None,
) -> torch.Tensor:
    batch = x0.shape[0]
    device = x0.device
    if generator is None and seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(x0.shape, generator=generator, device=device)
    for step, t in enumerate(range(schedule.T - 1, -1, -1)):
        t_tensor = _t_batch(t, batch, device)
        eps = _eps(model, x, cond, t_tensor)
        beta = schedule.betas[t]
        alpha = schedule.alphas[t]
        ab = schedule.alpha_bar[t]
        mean = (x - beta / torch.sqrt(1.0 - ab) * eps) / torch.sqrt(alpha)
        if t > 0:
            var = schedule.posterior_variance[t]
            noise = torch.randn(x0.shape, generator=generator, device=device)
            x = mean + torch.sqrt(var) * noise
            known_noise = torch.randn(x0.shape, generator=generator, device=device)
            known = q_sample(x0, _t_batch(t - 1, batch, device), known_noise, schedule)
            x = x * (1.0 - mask) + known * mask
        else:
            x = mean
            x = x * (1.0 - mask) + x0 * mask
        if frames is not None and (step % frame_stride == 0 or t == 0):
            frames.append(x.detach().cpu())
    return x


def ddim_sample(
    model: torch.nn.Module,
    x0: torch.Tensor,
    mask: torch.Tensor,
    cond: torch.Tensor,
    schedule: DiffusionSchedule,
    steps: int,
    generator: torch.Generator | None = None,
    frames: list[torch.Tensor] | None = None,
    frame_stride: int = 1,
    x0_clip: float = 3.0,
    seed: int | None = None,
) -> torch.Tensor:
    batch = x0.shape[0]
    device = x0.device
    if generator is None and seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    steps = max(1, min(int(steps), schedule.T))
    times = torch.linspace(schedule.T - 1, 0, steps + 1).round().long().to(device)
    x = torch.randn(x0.shape, generator=generator, device=device)
    fixed_noise = torch.randn(x0.shape, generator=generator, device=device)
    for i in range(steps):
        t = int(times[i].item())
        t_prev = int(times[i + 1].item())
        t_tensor = _t_batch(t, batch, device)
        eps = _eps(model, x, cond, t_tensor)
        ab = schedule.alpha_bar[t]
        x0_hat = (x - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(ab)
        x0_hat = x0_hat.clamp(-x0_clip, x0_clip)
        if t_prev == 0:
            x = x0_hat
            known = x0
        else:
            ab_prev = schedule.alpha_bar[t_prev]
            x = torch.sqrt(ab_prev) * x0_hat + torch.sqrt(1.0 - ab_prev) * eps
            known = q_sample(x0, _t_batch(t_prev, batch, device), fixed_noise, schedule)
        x = x * (1.0 - mask) + known * mask
        if frames is not None and (i % frame_stride == 0 or i == steps - 1):
            frames.append(x.detach().cpu())
    return x


def sample_inpaint(
    model: torch.nn.Module,
    x0: torch.Tensor,
    mask: torch.Tensor,
    cond_mode: CondMode,
    schedule: DiffusionSchedule,
    sampler: SamplerName,
    steps: int | None = None,
    seed: int = 0,
    frames: list[torch.Tensor] | None = None,
    x0_clip: float = 3.0,
) -> torch.Tensor:
    from ..data import build_cond

    cond = build_cond(x0, mask, cond_mode)
    generator = torch.Generator(device=x0.device).manual_seed(seed)
    if sampler == "ddpm":
        frame_stride = max(1, schedule.T // 10)
        return ddpm_sample(model, x0, mask, cond, schedule, generator, frames, frame_stride)
    if sampler == "ddim":
        if steps is None:
            steps = 50
        frame_stride = max(1, steps // 10)
        return ddim_sample(model, x0, mask, cond, schedule, steps, generator, frames, frame_stride, x0_clip)
    raise ValueError(f"unknown sampler: {sampler}")
