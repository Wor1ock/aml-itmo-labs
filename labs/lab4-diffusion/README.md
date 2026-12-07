# Lab 4 — diffusion inpainting of log-mel spectrograms

A from-scratch diffusion model that reconstructs masked regions of log-mel
spectrograms. The condition is a binary mask plus the known spectrogram cells; the
model is trained to predict noise on the missing cells and sampled with DDPM and
DDIM. Quality is measured with PSNR/SSIM on the hole and with a separate classifier
trained on real data.

This is **not** the lecture example: class-conditional DDPM on MNIST/Fashion-MNIST
images. The modification is audio, mask-conditioned inpainting instead of class
conditioning, a DDIM sampler, reconstruction metrics, and a speaker-held-out split.

## Data

| Item | Value |
|---|---|
| Dataset | [AudioMNIST](https://huggingface.co/datasets/gilkeyio/AudioMNIST) |
| Content | 30,000 recordings of digits 0–9, 60 speakers, 16 kHz |
| License | MIT |
| Split | 48 train / 6 validation / 6 test speakers (unseen voices in test) |
| Representation | log-mel `64 × 101`, 1 s, `n_fft=400`, `hop=160`, `n_mels=64` |
| Download | automatic via Hugging Face parquet, cached under `cache/` |

Speaker-disjoint splits prevent voice leakage. The first 1 s is center-cropped or
zero-padded. The cache stores `float16` mels plus train mean/std; the raw audio is
not committed.

## Method

```text
beta_t, alpha_t = 1 - beta_t, alpha_bar_t = prod alpha_s
q(x_t | x_0) = N(sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) I)
L = E || eps - eps_theta(x_t, t, c) ||^2   over missing cells only
c = [mask, x_0 * mask]
```

- Model: 2D UNet, base 32, channel mults 1/2/4, three downsamplings, residual blocks
  with GroupNorm/SiLU, sinusoidal time embedding and FiLM.
- Samplers: DDPM-1000 and DDIM with 10, 20, 50, 100, 250 steps.
- Inpainting: at every reverse step the known region is replaced with
  `q_sample(x_0, t-1)`; the final known region is exactly the ground truth.
- Classifier: a small CNN trained on real train spectrograms and frozen; it is
  evaluated on real test data and on reconstructions. It is never trained on
  generated data.

The known cells are the condition, not the target. Loss and metrics are computed
only on `mask = 0`.

## Quick start

### Local (uv)

```bash
uv sync --all-groups
# the package is not installed into the venv; use src/ on the path:
export PYTHONPATH=src            # PowerShell: $env:PYTHONPATH="src"
uv run python -m mel_diffusion.cli prepare --config configs/default.yaml
uv run python -m mel_diffusion.cli all --config configs/smoke.yaml
uv run pytest
uv run mypy src scripts tests
```

### Docker

```bash
docker compose build
docker compose run --rm smoke          # small subset, minutes
docker compose run --rm all            # reduced CPU pipeline
docker compose run --rm test           # pytest inside the image
```

`./run.sh` builds and runs the CPU pipeline in one command.

The Docker image uses a CPU build of PyTorch; data and the mel cache live in the
mounted `cache/` directory. The first run downloads the parquet files (about 1.5 GB)
and preprocesses them once. `configs/smoke.yaml` uses a separate cache tag and only a
small number of rows, so it does not mix with the full cache.

## Configs

| Config | Purpose |
|---|---|
| `configs/default.yaml` | full AudioMNIST, 50 epochs, 3 seeds, DDPM + DDIM sweep |
| `configs/cpu.yaml` | reduced CPU pipeline for the Docker `all` service |
| `configs/smoke.yaml` | 2.5k rows, 2 epochs, tiny UNet, few DDIM steps |
| `configs/mask_only.yaml` | ablation: mask channel, no clean known cells |
| `configs/unconditional.yaml` | ablation: no conditioning channels |
| `configs/cosine.yaml` | ablation: cosine noise schedule |

CLI overrides win over the YAML file, and the YAML file wins over the dataclass
defaults:

```bash
PYTHONPATH=src uv run python -m mel_diffusion.cli train --config configs/default.yaml \
  --override training.epochs=2 --override run_name=debug
```

Every run writes the resolved `config.yaml` next to its checkpoint.

## Reproduce the full experiment

On the GPU host:

```bash
uv sync --all-groups
export PYTHONPATH=src
uv run python -m mel_diffusion.cli all --config configs/default.yaml
uv run python -m mel_diffusion.cli all --config configs/mask_only.yaml
uv run python -m mel_diffusion.cli all --config configs/unconditional.yaml
uv run python -m mel_diffusion.cli all --config configs/cosine.yaml
uv run python -m mel_diffusion.cli report --config configs/default.yaml
```

`all` runs prepare, training for every seed, classifier training, evaluation,
sampling artifacts, and the HTML report. Existing checkpoints are reused unless
`--force` is given.

## Metrics and ablations

Metrics:

- PSNR/SSIM on the masked cells, with a bootstrap CI and seed-to-seed std;
- classifier accuracy on real test data, mean fill, and reconstructions;
- time per sample for DDPM and DDIM;
- diversity: per-cell std across DDPM samples vs deterministic DDIM.

Baselines: mean fill, linear interpolation through the hole, real-image ceiling, and
optionally an unconditional model.

Ablations:

1. sampler steps: DDPM-1000 vs DDIM 10/20/50/100/250;
2. conditioning: full (mask + known), mask-only, unconditional;
3. mask type and area: time, frequency, rectangle at 10/25/40%;
4. noise schedule: linear vs cosine.

Results are written to `outputs/<run>_seed<k>/metrics.json`; the report aggregates
seeds and writes `report/index.html`.

## Results

Full run: 3 seeds, 50 epochs, 512 test spectrograms, reference mask = random
rectangle covering 25%. Values are mean ± std over seeds; the classifier is trained on
real train speakers only.

| Method | PSNR | SSIM | Classifier accuracy | Time, s/sample |
|---|---:|---:|---:|---:|
| mean fill | 15.60 ± 0.00 | 0.385 ± 0.000 | 0.453 ± 0.000 | — |
| DDPM-1000 | 22.98 ± 0.39 | 0.594 ± 0.019 | 0.916 ± 0.014 | 1.000 |
| DDIM-10 | 22.59 ± 0.43 | 0.613 ± 0.021 | 0.911 ± 0.020 | 0.010 |
| DDIM-50 | 22.29 ± 0.42 | 0.583 ± 0.021 | 0.923 ± 0.013 | 0.050 |
| DDIM-250 | 22.15 ± 0.44 | 0.567 ± 0.023 | 0.922 ± 0.013 | 0.250 |
| real ceiling | — | — | 0.917 test / 0.963 eval subset | — |

Observations:

- DDPM-1000 has the best PSNR, but DDIM-10 is only 0.4 dB below it at roughly 1/100 of
  the sampling time. Classifier accuracy is almost flat across DDIM steps, so 10 steps
  are already enough for this task.
- Larger masks hurt: rectangle at 10/25/40% gives PSNR 27.11/22.15/19.45 and accuracy
  0.962/0.921/0.805. A 10% time mask is the easiest case (PSNR 30.22, accuracy 0.956);
  frequency masks keep accuracy better at 40% (0.893 vs 0.805 for rectangles).
- Mean fill is far below the model (15.60 PSNR, 0.453 accuracy), so the reconstruction
  is not just the known context; the real-data classifier ceiling is 0.917 on the test
  speakers.
- DDPM samples have per-cell std about 0.259; DDIM with `eta=0` is deterministic
  (two runs with the same seed are identical).

The conditioning ablation (mask-only/unconditional) is provided in `configs/` but was
not trained for this report; the two reported ablations are DDIM steps and mask
type/area.

## Artifacts

```text
outputs/<run>_seed<k>/
  model.pt          # EMA weights + config + mel stats
  config.yaml
  history.csv
  loss.png
  metrics.json
  samples/          # masks, forward ladder, reconstruction, trajectory
  audio/            # original + Griffin-Lim reconstruction examples
report/index.html   # self-contained report
```

`cache/` and `outputs/` are not committed. `report/index.html` is the final
self-contained artifact; `report/metrics.json` keeps the per-seed metrics used to build
the tables.

## Hardware and versions

The full run used a remote GTX 1080 Ti (11 GB, driver 570.133.07, CUDA 12.8) and
PyTorch 2.5.1. Each seed is a 3.87M-parameter UNet trained for 50 epochs, about
45 minutes per seed; evaluation uses 512 test spectrograms. The CPU config is reduced
but runs the same code path; the smoke config finishes in minutes. Versions are pinned
in `pyproject.toml`/`uv.lock`.

## Limitations

- AudioMNIST is clean, short, single-word speech at 16 kHz; results need not transfer
  to noisy or long recordings.
- The classifier metric sees the whole reconstructed spectrogram; the known region is
  part of the condition, so the metric measures whether the filled part preserves the
  digit. Mean fill is the baseline that isolates this effect.
- Griffin-Lim is an approximate phase reconstruction; audio examples are qualitative,
  while all metrics are computed on spectrograms.
- Feature-FID on a few hundred test examples is noisy and is reported only as a
  secondary number.

## Structure

```text
configs/                  experiment configs
src/mel_diffusion/
  config.py               typed config + overrides
  data.py                 download, log-mel cache, speaker split, masks
  diffusion/schedule.py   alpha/beta, q_sample
  diffusion/samplers.py   DDPM, DDIM, inpainting replacement
  models/unet.py          UNet with time embedding
  models/classifier.py    downstream metric CNN
  train.py                training loop, EMA, classifier
  sample.py               grids, trajectories, audio
  evaluate.py             metrics, baselines, ablations
  metrics.py              PSNR/SSIM/CI/FID
  viz.py                  figures
  report.py               self-contained HTML
  cli.py                  prepare/train/sample/evaluate/report/all
scripts/prepare_data.py
tests/                    math, shapes, reverse, classifier, integration
Dockerfile, docker-compose.yml, run.sh, run_all.sh
```
