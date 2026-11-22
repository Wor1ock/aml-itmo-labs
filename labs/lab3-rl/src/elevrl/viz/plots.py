"""Publication-style figures, written to disk and embedded as base64."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ..config import Config
from ..env import ElevatorEnv
from ..evaluate import eval_seed
from ..policies import make_policy

COLORS = {
    "dqn": "#2f6fb3",
    "tabular": "#c26b2a",
    "random": "#9aa0a6",
    "round_robin": "#b7a27a",
    "nearest": "#4f9d69",
    "collective": "#8b5db8",
    "oracle": "#d1495b",
    "agent": "#2f6fb3",
}
SHORT = {
    "dqn": "Double DQN",
    "tabular": "tabular Q",
    "round_robin": "round-robin",
    "nearest": "nearest",
    "collective": "collective",
    "oracle": "oracle (ETA)",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 130,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
        }
    )


def embed(path: Path) -> str:
    mime = {".gif": "image/gif", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(
        path.suffix.lower(), "image/png"
    )
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def learning_curves(summary: dict[str, Any], path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for name, block in summary.get("agents", {}).items():
        curve = block.get("curve") or []
        if not curve:
            continue
        x = [point["steps"] for point in curve]
        y = np.asarray([point["return"] for point in curve])
        ci = np.asarray([point["ci"] for point in curve])
        color = COLORS.get(name, "#333333")
        ax.plot(x, y, color=color, lw=1.8, label=SHORT.get(name, name))
        ax.fill_between(x, y - ci, y + ci, color=color, alpha=0.18, lw=0)
    for name, evaluation in summary.get("baselines", {}).items():
        if name not in ("random", "nearest", "collective", "oracle"):
            continue
        value = evaluation["metrics"]["return"]["mean"]
        ax.axhline(value, color=COLORS[name], ls="--", lw=1.0, alpha=0.8)
        ax.annotate(
            SHORT.get(name, name),
            xy=(1.0, value),
            xycoords=("axes fraction", "data"),
            ha="right",
            va="bottom",
            fontsize=7,
            color=COLORS[name],
        )
    ax.set_xlabel("шагов среды")
    ax.set_ylabel("return на eval-эпизоде")
    ax.set_title("Кривые обучения, среднее ± 95% CI по seed")
    ax.legend(loc="lower right")
    return _save(fig, path)


def ablation_bars(summary: dict[str, Any], path: Path) -> Path:
    _style()
    labels: list[str] = []
    values: list[float] = []
    errors: list[float] = []
    colors: list[str] = []
    for name, block in summary.get("agents", {}).items():
        stats = block["metrics"]["return"]
        labels.append(SHORT.get(name, name))
        values.append(stats["mean"])
        errors.append(stats["ci_high"] - stats["mean"])
        colors.append(COLORS.get(name, "#333333"))
    for name, block in summary.get("ablation", {}).items():
        stats = block["metrics"]["return"]
        labels.append(name.replace("_", " "))
        values.append(stats["mean"])
        errors.append(stats["ci_high"] - stats["mean"])
        colors.append("#7d7d7d")
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    positions = np.arange(len(labels))
    ax.bar(positions, values, yerr=errors, color=colors, capsize=3, width=0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("return (больше — лучше)")
    ax.set_title("Ablation: вклад компонент")
    for position, value in zip(positions, values):
        ax.annotate(f"{value:.0f}", (position, value), ha="center", va="bottom", fontsize=7)
    return _save(fig, path)


def stress_bars(summary: dict[str, Any], path: Path) -> Path:
    _style()
    scenarios = list(summary.get("stress_results", {}))
    policies = ["random", "nearest", "collective", "oracle", "dqn"]
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    width = 0.16
    positions = np.arange(len(scenarios))
    for index, policy in enumerate(policies):
        values = []
        for scenario in scenarios:
            block = summary["stress_results"][scenario].get(policy)
            values.append(block["metrics"]["return"]["mean"] if block else np.nan)
        ax.bar(
            positions + (index - 2) * width,
            values,
            width=width,
            color=COLORS.get(policy, "#333333"),
            label=SHORT.get(policy, policy),
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(scenarios)
    ax.set_ylabel("return")
    ax.set_title("Stress test: сдвиг спроса и потеря лифта")
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    return _save(fig, path)


def policy_map(cfg: Config, agent: Any, path: Path, seed: int = 0) -> Path:
    """Fraction of decisions that pick the nearest car, by queue and distance."""
    env = ElevatorEnv(cfg)
    env.reset(seed=eval_seed(seed, 0))
    max_distance = cfg.building.floors - 1
    counts = np.zeros((6, max_distance + 1))
    nearest_hits = np.zeros_like(counts)
    while env.decision is not None:
        target = env.decision
        queue = sum(1 for p in env.waiting if p.origin == target.origin)
        distances = [abs(car.floor - target.origin) for car in env.cars]
        closest = int(min(distances))
        action = int(agent.act(agent.encode(env), explore=False))
        row = min(5, queue)
        if closest <= max_distance:
            counts[row, closest] += 1
            nearest_hits[row, closest] += int(distances[action] == closest)
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(counts > 0, nearest_hits / counts, np.nan)
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    image = ax.imshow(share, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0, origin="lower")
    ax.set_xlabel("расстояние до ближайшей машины, этажей")
    ax.set_ylabel("очередь на этаже (6 = 6+)")
    ax.set_title("Карта политики: доля выборов ближайшей машины")
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="доля")
    return _save(fig, path)


def wait_hist(cfg: Config, agent: Any, path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    collects: dict[str, list[float]] = {}
    for name in ("collective", "dqn"):
        env = ElevatorEnv(cfg)
        act = (
            (lambda environment: int(agent.act(agent.encode(environment), explore=False)))
            if name == "dqn"
            else make_policy("collective")
        )
        env.reset(seed=eval_seed(0, 0))
        while env.decision is not None:
            _, _, terminated, truncated, _ = env.step(act(env))
            if terminated or truncated:
                break
        collects[name] = env.wait_values()
    bins = np.linspace(0, max(max(values, default=1) for values in collects.values()), 40)
    for name, values in collects.items():
        ax.hist(values, bins=list(bins), alpha=0.45, color=COLORS[name], label=SHORT.get(name, name))
    ax.set_xlabel("ожидание пассажира, с")
    ax.set_ylabel("пассажиров")
    ax.set_title("Распределение ожидания на одном eval-эпизоде")
    ax.legend()
    return _save(fig, path)


def eda_rate(cfg: Config, path: Path) -> Path:
    _style()
    env = ElevatorEnv(cfg)
    env.reset(seed=0)
    arrivals = env.arrivals
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    t = np.linspace(0, cfg.demand.day_seconds, 400)
    rates = []
    for moment in t:
        segment = env._segment_at(float(moment))
        rates.append(segment.rate * 3600 if segment else 0.0)
    ax.step(t / 3600, rates, where="post", color="#2f6fb3", lw=1.6)
    ax.set_xlabel("час модельного дня")
    ax.set_ylabel("заявок в час (λ)")
    ax.set_title("Профиль нагрузки")
    counts, edges = np.histogram(
        [p.arrive for p in arrivals], bins=np.arange(0, cfg.demand.day_seconds + 900, 900)
    )
    ax2 = ax.twinx()
    ax2.bar(edges[:-1] / 3600, counts, width=0.2, color="#d1495b", alpha=0.35, align="edge")
    ax2.set_ylabel("сгенерировано за 15 мин")
    ax2.grid(False)
    return _save(fig, path)


def eda_patience(cfg: Config, path: Path) -> Path:
    _style()
    env = ElevatorEnv(cfg)
    env.reset(seed=0)
    values = [p.patience for p in env.arrivals]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    ax.hist(values, bins=30, color="#4f9d69", alpha=0.8)
    ax.set_xlabel("терпение, с")
    ax.set_ylabel("пассажиров")
    ax.set_title("Распределение терпения")
    return _save(fig, path)


def eda_waits(cfg: Config, path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for name in ("random", "nearest", "collective"):
        env = ElevatorEnv(cfg)
        policy = make_policy(name, 0)
        env.reset(seed=0)
        while env.decision is not None:
            _, _, terminated, truncated, _ = env.step(policy(env))
            if terminated or truncated:
                break
        ax.hist(env.wait_values(), bins=40, alpha=0.40, label=SHORT.get(name, name))
    ax.set_xlabel("ожидание пассажира, с")
    ax.set_ylabel("пассажиров")
    ax.set_title("Ожидание при эвристиках, seed 0")
    ax.legend()
    return _save(fig, path)


def eda_queues(cfg: Config, path: Path) -> Path:
    _style()
    env = ElevatorEnv(cfg)
    policy = make_policy("collective", 0)
    env.reset(seed=0)
    times: list[float] = []
    counts: list[int] = []
    while env.decision is not None:
        times.append(env.now / 3600)
        counts.append(len(env.waiting))
        _, _, terminated, truncated, _ = env.step(policy(env))
        if terminated or truncated:
            break
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    ax.plot(times, counts, color="#8b5db8", lw=1.1)
    ax.set_xlabel("час модельного дня")
    ax.set_ylabel("ждущих пассажиров")
    ax.set_title("Очередь при collective control")
    return _save(fig, path)
