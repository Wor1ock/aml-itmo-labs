from __future__ import annotations

import numpy as np
import torch

from mel_diffusion.data import build_cond, cond_channels, make_mask, make_mask_batch
from mel_diffusion.train import masked_mse


def test_mask_is_binary_and_has_both_regions() -> None:
    rng = np.random.default_rng(0)
    for kind in ("time", "frequency", "rectangle", "multi_rectangle"):
        mask = make_mask(16, 20, kind, 0.3, rng)  # type: ignore[arg-type]
        assert mask.shape == (16, 20)
        assert set(np.unique(mask)).issubset({0.0, 1.0})
        assert mask.sum() > 0
        assert mask.sum() < mask.size


def test_conditioning_channels() -> None:
    x0 = torch.randn(3, 1, 8, 10)
    mask = torch.ones(3, 1, 8, 10)
    mask[:, :, 2:4, 3:7] = 0
    assert cond_channels("full") == 2
    assert cond_channels("mask") == 1
    assert cond_channels("none") == 0
    assert build_cond(x0, mask, "full").shape == (3, 2, 8, 10)
    assert build_cond(x0, mask, "mask").shape == (3, 1, 8, 10)
    assert build_cond(x0, mask, "none").shape == (3, 0, 8, 10)
    known = build_cond(x0, mask, "full")[:, 1]
    assert torch.allclose(known, x0[:, 0] * mask[:, 0])


def test_loss_ignores_known_cells() -> None:
    target = torch.zeros(1, 1, 4, 4)
    pred = target.clone()
    mask = torch.ones(1, 1, 4, 4)
    mask[:, :, 1:3, 1:3] = 0
    pred[:, :, 0, 0] = 100.0
    assert float(masked_mse(pred, target, mask)) == 0.0
    pred[:, :, 1, 1] = 2.0
    assert float(masked_mse(pred, target, mask)) > 0.0


def test_mask_batch_shape() -> None:
    batch = make_mask_batch(4, 8, 10, ("time", "rectangle"), (0.1, 0.4), seed=0)
    assert batch.shape == (4, 1, 8, 10)
