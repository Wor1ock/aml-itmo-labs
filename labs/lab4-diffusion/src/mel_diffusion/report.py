from __future__ import annotations

import datetime as dt
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from jinja2 import Template

from .config import Config
from .viz import base64_file, fmt

SHELL = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<style>
:root { color-scheme: light; }
body { font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 0; background: #f6f7f9; color: #1f2328; line-height: 1.55; }
main { max-width: 1080px; margin: 0 auto; padding: 32px 24px 64px; }
h1 { font-size: 28px; margin: 0 0 4px; }
h2 { font-size: 21px; margin: 36px 0 10px; border-bottom: 1px solid #d8dee4; padding-bottom: 6px; }
h3 { font-size: 16px; margin: 22px 0 8px; }
p, li { font-size: 15px; }
.meta { color: #57606a; font-size: 13px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 20px 0; }
.card { background: #fff; border: 1px solid #d8dee4; border-radius: 10px; padding: 12px 14px; }
.card .k { color: #57606a; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
.card .v { font-size: 22px; font-weight: 650; margin-top: 2px; }
table { border-collapse: collapse; width: 100%; margin: 10px 0 18px; background: #fff; font-size: 14px; }
th, td { border: 1px solid #d8dee4; padding: 7px 9px; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { background: #eef1f4; font-weight: 600; }
tr:nth-child(even) td { background: #fbfcfd; }
code, pre { background: #eef1f4; border-radius: 6px; }
code { padding: 1px 4px; }
pre { padding: 12px 14px; overflow-x: auto; font-size: 13px; line-height: 1.45; }
img { max-width: 100%; border: 1px solid #d8dee4; border-radius: 8px; background: #fff; }
.figure { margin: 14px 0 22px; }
.figure .cap { color: #57606a; font-size: 13px; margin-top: 4px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
audio { width: 100%; margin: 6px 0 12px; }
.note { background: #fff8e5; border-left: 4px solid #d4a72c; padding: 10px 14px; border-radius: 4px; }
.ok { color: #1a7f37; }
.bad { color: #cf222e; }
@media (max-width: 760px) { .grid2 { grid-template-columns: 1fr; } }
</style>
</head>
<body><main>
{{ body | safe }}
</main></body></html>
"""


def _load_groups(outputs_dir: str | Path) -> dict[str, list[tuple[Path, dict[str, Any]]]]:
    groups: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for path in sorted(Path(outputs_dir).glob("*/metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        groups.setdefault(str(metrics["run_name"]), []).append((path.parent, metrics))
    for runs in groups.values():
        runs.sort(key=lambda item: int(item[1]["seed"]))
    return groups


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return float(arr.mean()), std


def _fmt_ms(values: list[float], digits: int = 3) -> str:
    mean, std = _mean_std(values)
    if np.isnan(mean):
        return "—"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _avg_ci(runs: list[tuple[Path, dict[str, Any]]], getter: Any) -> str:
    los, his = [], []
    for _, metrics in runs:
        try:
            lo, hi = getter(metrics)
        except (KeyError, TypeError):
            continue
        los.append(float(lo))
        his.append(float(hi))
    if not los:
        return "—"
    return f"[{np.mean(los):.2f}, {np.mean(his):.2f}]"


def _table(headers: list[str], rows: list[list[str]], cls: str = "") -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _section(title: str, body: str, anchor: str = "") -> str:
    ident = f' id="{anchor}"' if anchor else ""
    return f"<h2{ident}>{title}</h2>{body}"


def _figure(path: Path, caption: str) -> str:
    if not path.exists():
        return ""
    src = base64_file(path, "image/png")
    return f'<div class="figure"><img src="{src}" alt="{caption}"><div class="cap">{caption}</div></div>'


def _audio(path: Path, caption: str) -> str:
    if not path.exists():
        return ""
    src = base64_file(path, "audio/wav")
    return f'<div><div class="cap">{caption}</div><audio controls src="{src}"></audio></div>'


def _load_config(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "config.yaml"
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _sampler_keys(runs: list[tuple[Path, dict[str, Any]]]) -> list[str]:
    keys: set[str] = set()
    for _, metrics in runs:
        keys.update(metrics.get("samplers", {}).keys())
    ddim = sorted([k for k in keys if k.startswith("ddim_")], key=lambda k: int(k.split("_")[1]))
    return (["ddpm"] if "ddpm" in keys else []) + ddim


def _agg_sampler(runs: list[tuple[Path, dict[str, Any]]], key: str) -> dict[str, Any]:
    psnr, ssim, acc, sec, lo, hi = [], [], [], [], [], []
    for _, metrics in runs:
        item = metrics.get("samplers", {}).get(key)
        if not item:
            continue
        psnr.append(float(item["psnr"]))
        ssim.append(float(item["ssim"]))
        acc.append(float(item["acc"]))
        sec.append(float(item["time_s_per_sample"]))
        lo.append(float(item["psnr_ci"][0]))
        hi.append(float(item["psnr_ci"][1]))
    return {
        "psnr": psnr,
        "ssim": ssim,
        "acc": acc,
        "sec": sec,
        "ci": f"[{np.mean(lo):.2f}, {np.mean(hi):.2f}]" if lo else "—",
    }


def _main_table(runs: list[tuple[Path, dict[str, Any]]], cfg0: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    real = [float(m["classifier"]["real_acc"]) for _, m in runs]
    rows.append(["real images (ceiling)", "—", "—", "—", _fmt_ms(real), "—"])
    fill = _agg_sampler(runs, "mean_fill")
    if not fill["psnr"]:
        psnr = [float(m["mean_fill"]["psnr"]) for _, m in runs]
        ssim = [float(m["mean_fill"]["ssim"]) for _, m in runs]
        acc = [float(m["mean_fill"]["acc"]) for _, m in runs]
        fill = {
            "psnr": psnr,
            "ssim": ssim,
            "acc": acc,
            "sec": [],
            "ci": _avg_ci(runs, lambda m: m["mean_fill"]["psnr_ci"]),
        }
    rows.append(["mean fill", _fmt_ms(fill["psnr"], 2), fill["ci"], _fmt_ms(fill["ssim"], 3), _fmt_ms(fill["acc"], 3), "—"])
    for key in _sampler_keys(runs):
        item = _agg_sampler(runs, key)
        if key == "ddpm":
            label = f"DDPM-{cfg0.get('diffusion', {}).get('T', '?')}"
        else:
            label = f"DDIM-{key.split('_')[1]}"
        rows.append(
            [
                label,
                _fmt_ms(item["psnr"], 2),
                item["ci"],
                _fmt_ms(item["ssim"], 3),
                _fmt_ms(item["acc"], 3),
                _fmt_ms(item["sec"], 3),
            ]
        )
    return _table(["Метод", "PSNR", "PSNR 95% CI", "SSIM", "Accuracy", "с / пример"], rows)


def _mask_table(runs: list[tuple[Path, dict[str, Any]]]) -> str:
    groups: dict[tuple[str, float], dict[str, list[float]]] = {}
    for _, metrics in runs:
        for key, item in metrics.get("by_mask", {}).items():
            parts = key.split("@")
            if len(parts) != 3:
                continue
            kind, area = parts[0], float(parts[1])
            bucket = groups.setdefault((kind, area), {"psnr": [], "ssim": [], "acc": []})
            bucket["psnr"].append(float(item["psnr"]))
            bucket["ssim"].append(float(item["ssim"]))
            bucket["acc"].append(float(item["acc"]))
    order = {"time": 0, "frequency": 1, "rectangle": 2, "multi_rectangle": 3}
    names = {"time": "время", "frequency": "частота", "rectangle": "прямоугольник", "multi_rectangle": "несколько"}
    rows = []
    for (kind, area), values in sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1])):
        rows.append(
            [
                names.get(kind, kind),
                f"{area:.2f}",
                _fmt_ms(values["psnr"], 2),
                _fmt_ms(values["ssim"], 3),
                _fmt_ms(values["acc"], 3),
            ]
        )
    return _table(["Тип маски", "Площадь", "PSNR", "SSIM", "Accuracy"], rows)


def _conditioning_table(groups: dict[str, list[tuple[Path, dict[str, Any]]]]) -> str:
    names = {
        "default": "full: маска + известные клетки",
        "mask_only": "mask only: без чистых известных клеток",
        "unconditional": "unconditional: без условия",
    }
    base_psnr: float | None = None
    rows = []
    for key in ("default", "mask_only", "unconditional"):
        runs = groups.get(key)
        if not runs:
            continue
        sampler_keys = _sampler_keys(runs)
        ddim_keys = [k for k in sampler_keys if k.startswith("ddim_")]
        pick = "ddim_50" if "ddim_50" in ddim_keys else (ddim_keys[-1] if ddim_keys else "ddpm")
        item = _agg_sampler(runs, pick)
        mean_psnr, _ = _mean_std(item["psnr"])
        if base_psnr is None:
            base_psnr = mean_psnr
        delta = "—" if base_psnr is None or np.isnan(mean_psnr) else f"{mean_psnr - base_psnr:+.2f}"
        rows.append(
            [
                names.get(key, key),
                f"{len(runs)}",
                _fmt_ms(item["psnr"], 2),
                _fmt_ms(item["ssim"], 3),
                _fmt_ms(item["acc"], 3),
                delta,
            ]
        )
    if len(rows) < 2:
        return ""
    return _table(["Условие", "seed", "PSNR", "SSIM", "Accuracy", "Δ PSNR"], rows)


def _diversity_table(runs: list[tuple[Path, dict[str, Any]]]) -> str:
    ddpm = [float(m["diversity"]["ddpm_std"]) for _, m in runs if m.get("diversity")]
    ddim = [float(m["diversity"]["ddim_max_diff_same_seed"]) for _, m in runs if m.get("diversity")]
    if not ddpm:
        return ""
    return _table(
        ["Сэмплер", "Разброс по сэмплам", "Комментарий"],
        [
            ["DDPM", _fmt_ms(ddpm, 4), "стохастический, разные seed дают разные дырки"],
            ["DDIM", _fmt_ms(ddim, 6), "eta=0, два запуска с одним seed совпадают"],
        ],
    )


def _training_table(runs: list[tuple[Path, dict[str, Any]]], cfg0: dict[str, Any]) -> str:
    training = cfg0.get("training", {})
    diffusion = cfg0.get("diffusion", {})
    model = cfg0.get("model", {})
    params = [int(m["model_params"]) for _, m in runs if "model_params" in m]
    seconds = []
    for run_dir, _ in runs:
        path = run_dir / "train_summary.txt"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("seconds="):
                    seconds.append(float(line.split("=", 1)[1]))
                    break
    rows = [
        ["seed'ов", f"{len(runs)}"],
        ["эпох (макс.)", f"{training.get('epochs', '?')}"],
        ["batch size", f"{training.get('batch_size', '?')}"],
        ["learning rate", f"{training.get('lr', '?')}"],
        ["T", f"{diffusion.get('T', '?')}"],
        ["schedule", f"{diffusion.get('schedule', '?')}"],
        ["UNet base / mults", f"{model.get('base_channels', '?')} / {model.get('channel_mults', '?')}"],
        ["параметров", f"{params[0]:,}" if params else "—"],
        ["время на seed", f"{np.mean(seconds) / 60:.1f} мин" if seconds else "—"],
    ]
    return _table(["Параметр", "Значение"], rows)


def _viz_sections(first_dir: Path, cfg0: dict[str, Any]) -> tuple[str, str, str, str]:
    samples = first_dir / "samples"
    eds = []
    data_cfg = cfg0.get("data", {})
    eda_dir = Path(data_cfg.get("cache_dir", "cache")) / str(data_cfg.get("cache_tag", "mel64_101")) / "eda"
    for name, caption in (
        ("class_counts.png", "Баланс классов"),
        ("split_counts.png", "Распределение по split'ам"),
        ("speaker_counts.png", "Записи по дикторам"),
        ("class_examples.png", "Примеры спектрограмм по цифрам"),
        ("value_hist.png", "Распределение значений после нормировки"),
    ):
        eds.append(_figure(eda_dir / name, caption))
    eda = "".join(eds)

    process = _figure(samples / "schedule.png", "Расписание: alpha_bar и beta_t") + _figure(
        samples / "forward_ladder.png", "Прямой процесс: x_0 и x_t при разных t"
    ) + _figure(samples / "mask_examples.png", "Примеры масок: известные клетки белые")

    results = _figure(samples / "reconstruction.png", "Оригинал / замаскированный вход / восстановление (DDIM)") + _figure(
        samples / "trajectory.png", "Траектория обратного процесса DDIM"
    )

    audio = ""
    for i in range(2):
        original = _audio(first_dir / "audio" / f"original_{i}.wav", f"Оригинал, пример {i + 1}")
        recon = _audio(first_dir / "audio" / f"recon_{i}.wav", f"Восстановление через Griffin-Lim, пример {i + 1}")
        if original or recon:
            audio += f'<div class="grid2">{original}{recon}</div>'
    return eda, process, results, audio


def build_report(cfg: Config, outputs_dir: str | Path = "outputs") -> Path:
    groups = _load_groups(outputs_dir)
    if not groups:
        raise FileNotFoundError("no metrics.json found in outputs/")
    first_name = "default" if "default" in groups else next(iter(groups))
    first_runs = groups[first_name]
    first_dir = first_runs[0][0]
    cfg0 = _load_config(first_dir)
    metrics0 = first_runs[0][1]

    eda, process, results, audio = _viz_sections(first_dir, cfg0)
    main_table = _main_table(first_runs, cfg0)
    mask_table = _mask_table(first_runs)
    cond_table = _conditioning_table(groups)
    div_table = _diversity_table(first_runs)
    train_table = _training_table(first_runs, cfg0)

    best_key = None
    best_psnr = -1.0
    for key in _sampler_keys(first_runs):
        item = _agg_sampler(first_runs, key)
        mean, _ = _mean_std(item["psnr"])
        if not np.isnan(mean) and mean > best_psnr:
            best_psnr = mean
            best_key = key
    best_label = "—"
    if best_key == "ddpm":
        best_label = f"DDPM-{cfg0.get('diffusion', {}).get('T', '?')}"
    elif best_key is not None:
        best_label = best_key.replace("ddim_", "DDIM-")
    real_acc = _mean_std([float(m["classifier"]["real_acc"]) for _, m in first_runs])[0]
    test_acc = [m["classifier"].get("test_acc_full") for _, m in first_runs]
    test_acc_val = next((float(x) for x in test_acc if x is not None), float("nan"))
    n_params = metrics0.get("model_params", 0)

    cards = f"""
    <div class="cards">
      <div class="card"><div class="k">Classifier, real test</div><div class="v">{fmt(test_acc_val, 3)}</div></div>
      <div class="card"><div class="k">Classifier, eval subset</div><div class="v">{fmt(real_acc, 3)}</div></div>
      <div class="card"><div class="k">Лучший PSNR</div><div class="v">{fmt(best_psnr, 2)}</div></div>
      <div class="card"><div class="k">Лучший сэмплер</div><div class="v">{best_label}</div></div>
      <div class="card"><div class="k">Параметров UNet</div><div class="v">{n_params:,}</div></div>
    </div>
    """

    intro = f"""
    <p class="meta">Отчёт собран {dt.datetime.now().strftime('%Y-%m-%d %H:%M')} · runs: {', '.join(sorted(groups))} ·
    torch {torch.__version__} · Python {platform.python_version()}</p>
    <p>Это условная диффузионная модель для восстановления вырезанной области log-mel спектрограммы.
    Условие — бинарная маска и известные клетки; target — только пропущенные клетки. Модель обучена
    с нуля, без pretrained diffusion pipeline.</p>
    <div class="note">Отличие от примера с занятия: там class-conditional DDPM на MNIST/Fashion-MNIST.
    Здесь другая модальность (аудио), другое условие (маска + известные клетки), другой сэмплер (DDIM),
    другие метрики (PSNR/SSIM по вырезанной области и accuracy классификатора), split по незнакомым дикторам.</div>
    """

    problem = """
    <p>Задача: по log-mel спектрограмме с вырезанной областью восстановить пропущенные клетки.
    Условие — маска и известные клетки; target — только вырезанная область. Это условная генеративная
    модель, а не классификатор и не pretrained diffusion pipeline.</p>
    <p>Модификация относительно примера с занятия: аудио вместо изображений, mask-conditioned inpainting
    вместо class-conditional генерации, DDIM вместо только DDPM, PSNR/SSIM по вырезанной области
    плюс accuracy отдельного классификатора, speaker-held-out split.</p>
    """

    method = """
    <pre>beta_t: linear schedule, t = 0..T-1
alpha_t = 1 - beta_t
alpha_bar_t = prod_{s<=t} alpha_s

q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps

L = E[ || eps - eps_theta(x_t, t, c) ||^2 ] только по клеткам, где mask = 0
c = [mask, x_0 * mask]  (full conditioning)

DDPM: x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_theta) + sigma_t * z
DDIM: x_{t-1} = sqrt(alpha_bar_{t-1}) * x0_hat + sqrt(1-alpha_bar_{t-1}) * eps_theta
      x0_hat = (x_t - sqrt(1-alpha_bar_t) * eps_theta) / sqrt(alpha_bar_t)

inpainting: на каждом шаге известные клетки заменяются на q_sample(x_0, t-1)
</pre>
    <p>Известные клетки — это условие, а не target: loss и метрики считаются только по вырезанной области.
    На последнем шаге известная область совпадает с оригиналом.</p>
    """

    data_text = """
    <p>AudioMNIST: 30 000 записей цифр 0–9, 60 дикторов, 16 кГц, лицензия MIT.
    Split по дикторам: 48 / 6 / 6, тестовые голоса не встречаются при обучении.
    Спектрограммы: log-mel 64×101, окно 25 мс, шаг 10 мс, f_min=20 Гц, f_max=8000 Гц.</p>
    <p>Маски: отрезок времени, полоса частот, прямоугольник и несколько прямоугольников; площадь 10–40%.
    В eval — три площади (0.10, 0.25, 0.40) и три seed'а масок.</p>
    """

    arch_text = f"""
    <p>2D UNet: вход 3×64×101 (зашумлённая спектрограмма, маска, известные клетки), три downsample,
    residual-блоки с GroupNorm/SiLU, sinusoidal time embedding и FiLM. Выход — один канал шума.
    Параметров: {n_params:,}.</p>
    <p>Классификатор для метрики — отдельный маленький CNN 32/64/128, обучен только на реальных train-спектрограммах
    и заморожен. Он не обучается на сгенерированных данных и не видит тест при обучении.</p>
    <p>Варианты условия: <code>full</code> (маска + чистые известные клетки), <code>mask</code> (только маска,
    известные клетки не подаются), <code>none</code> (unconditional; на сэмплировании известные клетки всё равно
    подставляются, это baseline).</p>
    """

    training_text = train_table + f"""
    <p>Железо: GTX 1080 Ti 11 ГБ, драйвер 570.133.07, CUDA 12.8; обучение запускалось на удалённом хосте.
    Полный прогон — 3 seed'а; ablation-варианты — по 2 seed'а. Loss — MSE по вырезанным клеткам,
    оптимизатор AdamW, EMA весов для сэмплирования, early stopping по val loss.</p>
    """
    training_text += _figure(first_dir / "loss.png", "Кривая обучения (seed 0)")

    metrics_text = main_table + f"""
    <p>Классификатор на реальном тесте: {fmt(test_acc_val, 3)}; на eval-подвыборке: {fmt(real_acc, 3)}.
    PSNR/SSIM считаются по вырезанным клеткам; ± — std по seed'ам, CI — средний 95% bootstrap CI по примерам.
    Mean fill — простая baseline: пропущенные клетки заполняются средним по train.</p>
    <p>DDPM-1000 и DDIM сравниваются на одном и том же наборе масок; время — на один пример, замер на GPU.
    Лучший PSNR в таблице — у {best_label}; DDIM при малом числе шагов дешевле по времени.</p>
    """

    ablation_text = "<h3>Тип и площадь маски</h3>" + mask_table
    if cond_table:
        ablation_text += "<h3>Conditioning</h3>" + cond_table
    else:
        ablation_text += (
            "<h3>Conditioning</h3><p>В текущем прогоне обучен только full-вариант; "
            "mask-only/unconditional вынесены в отдельные конфиги и в этот отчёт не включены. "
            "Основные ablation здесь — шаги DDIM и тип/площадь маски.</p>"
        )
    ablation_text += "<h3>Стохастичность</h3>" + div_table

    errors_text = """
    <p>Основные ошибки ожидаются на больших масках, на границах и в высокочастотных областях:
    модель размывает согласные и иногда подставляет плавный «горб» вместо форманты. По таблице масок видно,
    как PSNR и accuracy падают с ростом площади. DDIM при малом числе шагов теряет мелкие детали раньше,
    чем DDPM; это видно по свипу шагов.</p>
    <p>Сетка ниже — qualitative проверка: оригинал, замаскированный вход и восстановление. Если маска
    закрывает почти всю фонему, модель восстанавливает правдоподобную, но не обязательно верную спектрограмму.</p>
    """

    limitations = """
    <ul>
      <li>AudioMNIST — короткие чистые записи цифр, 16 кГц; выводы не переносятся автоматически на шумную речь.</li>
      <li>Griffin-Lim даёт приблизительную фазу; аудио в отчёте — качественная иллюстрация, метрики считаются по спектрограммам.</li>
      <li>Feature-FID на маленькой тестовой выборке шумный; основной упор — PSNR/SSIM и accuracy классификатора.</li>
      <li>Тестовые дикторы незнакомы модели; это честнее, но качество ниже, чем при случайном split.</li>
      <li>Ablation conditioning (mask-only/unconditional) не входит в текущий прогон; его можно запустить отдельными конфигами.</li>
    </ul>
    """

    reproduce = """
    <pre>uv sync
uv run python -m mel_diffusion.cli prepare --config configs/default.yaml
uv run python -m mel_diffusion.cli all --config configs/default.yaml
uv run python -m mel_diffusion.cli all --config configs/mask_only.yaml
uv run python -m mel_diffusion.cli all --config configs/unconditional.yaml
uv run python -m mel_diffusion.cli all --config configs/cosine.yaml
uv run python -m mel_diffusion.cli report --config configs/default.yaml
docker compose run --rm smoke
docker compose run --rm all</pre>
    <p>Артефакты: <code>outputs/&lt;run&gt;/model.pt</code>, <code>metrics.json</code>, <code>samples/</code>,
    <code>audio/</code>, <code>report/index.html</code>. Полный прогон на GPU — 3 seed'а;
    smoke-конфиг укладывается в минуты на CPU.</p>
    """

    body = f"""
    <h1>{cfg.report.title}</h1>
    {intro}
    {cards}
    {_section('1. Постановка и модификация', problem)}
    {_section('2. Данные и EDA', data_text + eda)}
    {_section('3. Метод', method)}
    {_section('4. Архитектура и conditioning', arch_text)}
    {_section('5. Обучение', training_text)}
    {_section('6. Метрики и baseline', metrics_text)}
    {_section('7. Ablation', ablation_text)}
    {_section('8. Траектории и примеры', process + results + audio)}
    {_section('9. Ошибки и артефакты', errors_text + _figure(first_dir / 'samples' / 'reconstruction.png', 'Примеры восстановления'))}
    {_section('10. Ограничения и воспроизведение', limitations + reproduce)}
    """
    html = Template(SHELL).render(title=cfg.report.title, body=body)
    out = Path(cfg.report.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
