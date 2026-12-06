from __future__ import annotations

import torch
import torch.nn.functional as F

from mel_diffusion.models.classifier import SpectrogramClassifier


def test_classifier_shapes() -> None:
    model = SpectrogramClassifier()
    x = torch.randn(4, 1, 64, 101)
    logits = model(x)
    assert logits.shape == (4, 10)
    assert model.encode(x).shape == (4, 128)


def test_classifier_can_overfit_one_batch() -> None:
    torch.manual_seed(0)
    model = SpectrogramClassifier()
    x = torch.randn(8, 1, 64, 101)
    y = torch.arange(8) % 10
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    initial: float | None = None
    for _ in range(30):
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        if initial is None:
            initial = float(loss.item())
    assert initial is not None
    assert float(loss.item()) < initial
