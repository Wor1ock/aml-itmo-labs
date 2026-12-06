from __future__ import annotations

from pathlib import Path

from mel_diffusion.config import Config
from mel_diffusion.evaluate import evaluate
from mel_diffusion.report import build_report
from mel_diffusion.sample import sample_artifacts
from mel_diffusion.train import train, train_classifier


def test_end_to_end_on_synthetic_cache(synthetic_cfg: Config) -> None:
    cfg = synthetic_cfg
    train(cfg, 0)
    assert Path("outputs/test_seed0/model.pt").exists()

    train_classifier(cfg)
    assert Path("outputs/classifier.pt").exists()

    metrics = evaluate(cfg, 0)
    assert metrics.exists()

    sample_artifacts(cfg, 0)
    assert Path("outputs/test_seed0/samples/reconstruction.png").exists()

    report = build_report(cfg)
    text = report.read_text(encoding="utf-8")
    assert "Постановка" in text
    assert "Ablation" in text
