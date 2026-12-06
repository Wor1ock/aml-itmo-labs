from __future__ import annotations

import torch

from mel_diffusion.config import DiffusionConfig
from mel_diffusion.diffusion.schedule import extract, make_schedule, q_sample


def test_alpha_bar_is_monotone_and_in_range() -> None:
    schedule = make_schedule(DiffusionConfig(T=100, schedule="linear"))
    assert schedule.alpha_bar.shape == (100,)
    assert bool(torch.all(schedule.alpha_bar > 0))
    assert bool(torch.all(schedule.alpha_bar <= 1))
    assert bool(torch.all(schedule.alpha_bar[1:] < schedule.alpha_bar[:-1]))


def test_q_sample_shapes_and_endpoints() -> None:
    schedule = make_schedule(DiffusionConfig(T=50, schedule="linear"))
    x0 = torch.randn(3, 1, 8, 10)
    noise = torch.randn_like(x0)
    t0 = torch.zeros(3, dtype=torch.long)
    near = q_sample(x0, t0, noise, schedule)
    assert near.shape == x0.shape
    assert torch.allclose(near, schedule.sqrt_alpha_bar[0] * x0 + schedule.sqrt_one_minus_alpha_bar[0] * noise)

    t_last = torch.full((3,), schedule.T - 1, dtype=torch.long)
    out = q_sample(torch.zeros_like(x0), t_last, noise, schedule)
    assert out.shape == x0.shape
    assert float(out.std()) > 0.5


def test_cosine_schedule_is_monotone() -> None:
    schedule = make_schedule(DiffusionConfig(T=200, schedule="cosine"))
    assert bool(torch.all(schedule.alpha_bar[1:] < schedule.alpha_bar[:-1]))
    assert float(schedule.alpha_bar[-1]) < 0.02


def test_extract_broadcast() -> None:
    values = torch.arange(10, dtype=torch.float32)
    t = torch.tensor([1, 3])
    out = extract(values, t, 4)
    assert out.shape == (2, 1, 1, 1)
    assert torch.allclose(out[:, 0, 0, 0], torch.tensor([1.0, 3.0]))
