from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .config import Config, resolve_device
from .data import load_cache, make_mask
from .diffusion.samplers import sample_inpaint
from .diffusion.schedule import make_schedule
from .train import load_checkpoint, run_dir
from .viz import mel_to_audio, plot_ladder, plot_masks, plot_reconstruction_grid, plot_schedule, plot_trajectory

log = logging.getLogger(__name__)


@torch.no_grad()
def sample_artifacts(cfg: Config, seed: int, device: torch.device | None = None, force: bool = False) -> Path:
    device = device or resolve_device(cfg.device)
    out = run_dir(cfg, seed)
    samples_dir = out / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    model, payload, ckpt_cfg = load_checkpoint(out / "model.pt", device)
    ckpt_cfg = dataclasses.replace(ckpt_cfg, sampling=cfg.sampling, mask=cfg.mask, device=cfg.device)
    data = load_cache(ckpt_cfg)
    schedule = make_schedule(ckpt_cfg.diffusion).to(device)
    plot_schedule(schedule, samples_dir / "schedule.png")

    n = min(4, len(data.split["test"]))
    indices = data.split["test"][:n]
    x0 = torch.stack([torch.from_numpy(np.asarray(data.mels[i], dtype=np.float32)) for i in indices]).unsqueeze(1)
    x0_dev = x0.to(device)

    rng = np.random.default_rng(0)
    masks = torch.stack([torch.from_numpy(make_mask(x0.shape[2], x0.shape[3], "rectangle", 0.25, rng)) for _ in range(n)]).unsqueeze(1)
    plot_masks(x0, masks, samples_dir / "mask_examples.png")
    plot_ladder(x0[0], schedule, samples_dir / "forward_ladder.png")

    frames: list[torch.Tensor] = []
    pred = sample_inpaint(
        model,
        x0_dev,
        masks.to(device),
        ckpt_cfg.model.cond_mode,
        schedule,
        sampler="ddim",
        steps=max(ckpt_cfg.sampling.ddim_steps),
        seed=7,
        frames=frames,
        x0_clip=ckpt_cfg.sampling.x0_clip,
    ).cpu()
    plot_reconstruction_grid(x0, masks, pred, samples_dir / "reconstruction.png", "DDIM inpainting")
    plot_trajectory(frames, samples_dir / "trajectory.png")

    for i in range(min(2, n)):
        original = x0[i, 0]
        reconstruct = pred[i, 0]
        sf.write(audio_dir / f"original_{i}.wav", mel_to_audio(original, data.stats, ckpt_cfg), ckpt_cfg.data.sample_rate)
        sf.write(audio_dir / f"recon_{i}.wav", mel_to_audio(reconstruct, data.stats, ckpt_cfg), ckpt_cfg.data.sample_rate)

    log.info("sample artifacts saved to %s", samples_dir)
    return samples_dir
