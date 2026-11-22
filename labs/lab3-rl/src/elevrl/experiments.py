"""The experiment grid: baselines, seeds, ablations and stress tests."""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

from .agents import make_agent
from .config import Config, save_config
from .env import ElevatorEnv
from .evaluate import (
    METRICS,
    aggregate,
    evaluate_agent,
    evaluate_policy,
    read_json,
    write_json,
)
from .logging_utils import get_logger
from .scenarios import STRESS_TRAIN_EPISODES, scenario_config
from .train import train_agent

logger = get_logger()

MAIN_EPISODES = {"dqn": 200, "tabular": 300}
ABLATIONS: dict[str, dict[str, Any]] = {
    "with_wait_action": {"agent": "dqn", "episodes": 80, "sim": {"allow_wait": True}},
    "no_direction_state": {
        "agent": "dqn",
        "episodes": 100,
        "sim": {"obs_use_direction": False},
    },
    "no_abandon_penalty": {
        "agent": "tabular",
        "episodes": 150,
        "reward": {"abandon_penalty": 0.0},
    },
    "high_stop_penalty": {"agent": "tabular", "episodes": 150, "reward": {"stop_penalty": 0.5}},
    "no_pickup_shaping": {
        "agent": "dqn",
        "episodes": 100,
        "reward": {"pickup_penalty": 0.0},
    },
}
ABLATION_NOTES = {
    "with_wait_action": "вернуть действие «подождать»",
    "no_direction_state": "убрать направление движения из наблюдения",
    "no_abandon_penalty": "убрать штраф за ушедших пассажиров",
    "high_stop_penalty": "поднять плату за остановку в 25 раз",
    "no_pickup_shaping": "убрать штраф за ожидаемое время подачи",
}
MAIN_NOTES = {
    "dqn": "Double DQN, собственное ядро",
    "tabular": "факторизованный табличный Q-learning",
}


def _apply_ablation(cfg: Config, name: str) -> Config:
    spec = ABLATIONS[name]
    sim = dataclasses.replace(cfg.sim, **spec.get("sim", {}))
    reward = dataclasses.replace(cfg.reward, **spec.get("reward", {}))
    return dataclasses.replace(cfg, sim=sim, reward=reward)


def aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return {
        metric: aggregate([run["metrics"][metric]["mean"] for run in runs]) for metric in METRICS
    }


def aggregate_curves(runs: list[dict[str, Any]]) -> list[dict[str, float]]:
    if not runs:
        return []
    length = min(len(run["eval_curve"]) for run in runs)
    points: list[dict[str, float]] = []
    for index in range(length):
        values = [run["eval_curve"][index]["return"] for run in runs]
        stats = aggregate(values)
        points.append(
            {
                "episode": runs[0]["eval_curve"][index]["episode"],
                "steps": runs[0]["eval_curve"][index]["steps_total"],
                "return": stats["mean"],
                "ci": stats["ci_high"] - stats["mean"],
                "n": stats["n"],
            }
        )
    return points


def _summary_block(name: str, note: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "name": name,
        "note": note,
        "seeds": [run["seed"] for run in runs],
        "metrics": aggregate_runs(runs),
        "curve": aggregate_curves(runs),
        "per_seed": {str(run["seed"]): run["metrics"]["return"]["mean"] for run in runs},
        "wall_seconds": sum(run.get("wall_seconds", 0.0) for run in runs),
    }


def _evaluate_checkpoint(
    cfg: Config,
    kind: str,
    seed: int,
    checkpoint: Path,
    name: str,
    episodes: int | None = None,
) -> dict[str, Any]:
    env = ElevatorEnv(cfg)
    agent = make_agent(cfg, env, kind, seed)
    agent.load(checkpoint)
    return evaluate_agent(cfg, agent, name, cfg.eval.seeds, episodes or cfg.eval.episodes)


def run_experiments(cfg: Config, force: bool = False) -> dict[str, Any]:
    root = cfg.output.out_dir
    runs_dir = root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "run_name": cfg.output.run_name,
        "eval_seeds": list(cfg.eval.seeds),
        "eval_episodes": cfg.eval.episodes,
        "ablations": cfg.experiments.ablations,
        "stress": cfg.experiments.stress,
        "baselines": {},
        "agents": {},
        "ablation": {},
        "stress_results": {},
        "timings": {},
    }
    start = time.perf_counter()
    save_config(cfg, root / "config.yaml")

    logger.info("baselines: %s", ", ".join(cfg.experiments.baselines))
    for name in cfg.experiments.baselines:
        summary["baselines"][name] = evaluate_policy(
            cfg, name, cfg.eval.seeds, cfg.eval.episodes
        )

    summary["agents"] = {}
    agent_runs: dict[str, list[dict[str, Any]]] = {}
    for kind in cfg.experiments.main_agents:
        runs: list[dict[str, Any]] = []
        for seed in cfg.experiments.seeds:
            run_dir = runs_dir / f"{kind}_s{seed}"
            metrics_path = run_dir / "metrics.json"
            if metrics_path.exists() and not force:
                evaluation = read_json(metrics_path)
                history = read_json(run_dir / "history.json")
                evals = read_json(run_dir / "eval_curve.json")
                meta = read_json(run_dir / "run_meta.json")
                runs.append(
                    {
                        "seed": seed,
                        "metrics": evaluation["metrics"],
                        "per_seed": evaluation.get("per_seed", {}),
                        "history": history,
                        "eval_curve": evals,
                        "wall_seconds": meta.get("wall_seconds", 0.0),
                    }
                )
                continue
            logger.info("train %s seed=%d", kind, seed)
            result = train_agent(
                cfg,
                kind,
                seed,
                episodes=cfg.experiments.main_train_episodes or MAIN_EPISODES.get(kind),
                out_dir=run_dir,
            )
            checkpoint = Path(result["checkpoint"])
            evaluation = _evaluate_checkpoint(cfg, kind, seed, checkpoint, kind)
            write_json(metrics_path, evaluation)
            runs.append(
                {
                    "seed": seed,
                    "metrics": evaluation["metrics"],
                    "per_seed": evaluation["per_seed"],
                    "history": result["history"],
                    "eval_curve": result["eval_curve"],
                    "wall_seconds": result["wall_seconds"],
                }
            )
            write_json(
                run_dir / "train_summary.json",
                {key: value for key, value in result.items() if key not in ("history", "eval_curve", "meta")},
            )
        agent_runs[kind] = runs
        summary["agents"][kind] = _summary_block(kind, MAIN_NOTES.get(kind, ""), runs)

    logger.info("ablations: %s", ", ".join(cfg.experiments.ablations))
    for name in cfg.experiments.ablations:
        spec = ABLATIONS[name]
        ablated = _apply_ablation(cfg, name)
        # Score every ablation with the original service cost. Training may use
        # a modified reward, but the reported return must stay comparable.
        score_cfg = dataclasses.replace(ablated, reward=cfg.reward)
        runs = []
        for seed in cfg.experiments.ablation_seeds:
            run_dir = runs_dir / f"abl_{name}_s{seed}"
            metrics_path = run_dir / "metrics.json"
            if metrics_path.exists() and not force:
                evaluation = read_json(metrics_path)
                history = read_json(run_dir / "history.json")
                evals = read_json(run_dir / "eval_curve.json")
                meta = read_json(run_dir / "run_meta.json")
                runs.append(
                    {
                        "seed": seed,
                        "metrics": evaluation["metrics"],
                        "per_seed": evaluation.get("per_seed", {}),
                        "history": history,
                        "eval_curve": evals,
                        "wall_seconds": meta.get("wall_seconds", 0.0),
                    }
                )
                continue
            kind = str(spec["agent"])
            checkpoint = run_dir / "agent.pt"
            if checkpoint.exists() and (run_dir / "history.json").exists() and not force:
                evaluation = _evaluate_checkpoint(
                    score_cfg,
                    kind,
                    seed,
                    checkpoint,
                    f"abl_{name}",
                    cfg.eval.ablation_episodes,
                )
                history = read_json(run_dir / "history.json")
                evals = read_json(run_dir / "eval_curve.json")
                meta = read_json(run_dir / "run_meta.json")
                write_json(metrics_path, evaluation)
                runs.append(
                    {
                        "seed": seed,
                        "metrics": evaluation["metrics"],
                        "per_seed": evaluation["per_seed"],
                        "history": history,
                        "eval_curve": evals,
                        "wall_seconds": meta.get("wall_seconds", 0.0),
                    }
                )
                continue
            logger.info("ablation %s seed=%d", name, seed)
            result = train_agent(
                ablated,
                kind,
                seed,
                episodes=cfg.experiments.ablation_train_episodes or int(spec["episodes"]),
                out_dir=run_dir,
                tag=f"abl_{name}",
            )
            evaluation = _evaluate_checkpoint(
                score_cfg,
                kind,
                seed,
                Path(result["checkpoint"]),
                f"abl_{name}",
                cfg.eval.ablation_episodes,
            )
            write_json(metrics_path, evaluation)
            runs.append(
                {
                    "seed": seed,
                    "metrics": evaluation["metrics"],
                    "per_seed": evaluation["per_seed"],
                    "history": result["history"],
                    "eval_curve": result["eval_curve"],
                    "wall_seconds": result["wall_seconds"],
                }
            )
        summary["ablation"][name] = _summary_block(name, ABLATION_NOTES.get(name, ""), runs)

    logger.info("stress scenarios: %s", ", ".join(cfg.experiments.stress))
    main_kind = cfg.experiments.main_agents[0] if cfg.experiments.main_agents else "dqn"
    for scenario in cfg.experiments.stress:
        stress_cfg = scenario_config(cfg, scenario)
        results: dict[str, Any] = {}
        for policy in ("random", "nearest", "collective", "oracle"):
            results[policy] = evaluate_policy(
                stress_cfg, policy, cfg.experiments.stress_seeds, 3
            )
        episodes = STRESS_TRAIN_EPISODES.get(scenario, 0)
        if cfg.experiments.stress_train_episodes:
            episodes = cfg.experiments.stress_train_episodes
        if episodes == 0:
            runs = []
            for seed in cfg.experiments.stress_seeds:
                checkpoint = cfg.output.out_dir / "runs" / f"{main_kind}_s{seed}" / "agent.pt"
                if not checkpoint.exists():
                    continue
                runs.append(
                    _evaluate_checkpoint(
                        stress_cfg,
                        main_kind,
                        seed,
                        checkpoint,
                        "agent",
                        cfg.eval.ablation_episodes,
                    )
                )
            if runs:
                results[main_kind] = {
                    "name": main_kind,
                    "kind": "agent",
                    "episodes": cfg.eval.ablation_episodes,
                    "seeds": list(cfg.experiments.stress_seeds),
                    "metrics": {
                        metric: aggregate([run["metrics"][metric]["mean"] for run in runs])
                        for metric in METRICS
                    },
                    "per_seed": {str(run["seeds"][0]): run["metrics"]["return"]["mean"] for run in runs},
                }
        else:
            runs = []
            for seed in cfg.experiments.stress_seeds:
                run_dir = runs_dir / f"stress_{scenario}_s{seed}"
                metrics_path = run_dir / "metrics.json"
                if metrics_path.exists() and not force:
                    metrics = read_json(metrics_path)
                else:
                    logger.info("stress retrain %s seed=%d", scenario, seed)
                    trained = train_agent(
                        stress_cfg,
                        main_kind,
                        seed,
                        episodes=episodes,
                        out_dir=run_dir,
                        tag=f"stress_{scenario}",
                    )
                    metrics = _evaluate_checkpoint(
                        stress_cfg,
                        main_kind,
                        seed,
                        Path(trained["checkpoint"]),
                        "agent",
                        cfg.eval.ablation_episodes,
                    )
                    write_json(metrics_path, metrics)
                runs.append(metrics)
            results[main_kind] = {
                "name": main_kind,
                "kind": "agent",
                "episodes": cfg.eval.ablation_episodes,
                "seeds": list(cfg.experiments.stress_seeds),
                "metrics": {
                    metric: aggregate([run["metrics"][metric]["mean"] for run in runs])
                    for metric in METRICS
                },
                "per_seed": {},
            }
        summary["stress_results"][scenario] = results

    summary["timings"]["total_seconds"] = time.perf_counter() - start
    summary["timings"]["agent_seconds"] = {
        kind: sum(run.get("wall_seconds", 0.0) for run in runs) for kind, runs in agent_runs.items()
    }
    write_json(root / "summary.json", summary)
    logger.info("summary written to %s (%.0f s)", root / "summary.json", summary["timings"]["total_seconds"])
    return summary
