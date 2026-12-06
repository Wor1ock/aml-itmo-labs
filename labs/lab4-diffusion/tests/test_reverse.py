from __future__ import annotations

import torch

from mel_diffusion.config import DiffusionConfig
from mel_diffusion.diffusion.samplers import ddim_sample, ddpm_sample
from mel_diffusion.diffusion.schedule import make_schedule
from mel_diffusion.models.unet import UNet


def _tiny() -> UNet:
    return UNet(in_channels=3, base_channels=8, channel_mults=(1,), num_res_blocks=1, time_dim=16).eval()


def test_ddim_is_deterministic_and_preserves_known_cells() -> None:
    schedule = make_schedule(DiffusionConfig(T=5, schedule="linear"))
    model = _tiny()
    x0 = torch.randn(2, 1, 8, 8)
    mask = torch.ones(2, 1, 8, 8)
    mask[:, :, 2:5, 2:6] = 0.0
    cond = torch.cat([mask, x0 * mask], dim=1)
    a = ddim_sample(model, x0, mask, cond, schedule, steps=3, seed=1)
    b = ddim_sample(model, x0, mask, cond, schedule, steps=3, seed=1)
    assert torch.allclose(a, b)
    assert torch.allclose(a * mask, x0 * mask)
    c = ddim_sample(model, x0, mask, cond, schedule, steps=3, seed=2)
    assert not torch.allclose(a, c)


def test_ddpm_shape_and_known_cells() -> None:
    schedule = make_schedule(DiffusionConfig(T=5, schedule="linear"))
    model = _tiny()
    x0 = torch.randn(2, 1, 8, 8)
    mask = torch.ones(2, 1, 8, 8)
    mask[:, :, 1:4, 1:4] = 0.0
    cond = torch.cat([mask, x0 * mask], dim=1)
    out = ddpm_sample(model, x0, mask, cond, schedule, generator=torch.Generator().manual_seed(0))
    assert out.shape == x0.shape
    assert torch.allclose(out * mask, x0 * mask, atol=1e-6)
