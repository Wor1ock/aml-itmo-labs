"""Training loop: one agent, one seed, one run directory."""

from __future__ import annotations

import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import torch

from .agents import Agent, make_agent
from .config import Config, save_config
from .env import ElevatorEnv
from .evaluate import run_episode, train_seed, write_json
from .logging_utils import get_logger

logger = get_logger()


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def run_meta(cfg: Config, kind: str, seed: int) -> dict[str, Any]:
    return {
        "agent": kind,
        "seed": seed,
        "git": _git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "gymnasium": gymnasium.__version__,
        "cuda": torch.cuda.is_available(),
        "building": {
            "floors": cfg.building.floors,
            "cars": cfg.building.cars,
            "capacity": cfg.building.capacity,
        },
        "episodes": cfg.train.episodes,
        "run_name": cfg.output.run_name,
    }


def train_agent(
    cfg: Config,
    kind: str,
    seed: int,
    *,
    episodes: int | None = None,
    out_dir: Path | None = None,
    tag: str | None = None,
) -> dict[str, Any]:
    """Train one agent and persist checkpoint, history and run metadata."""
    episodes = episodes or cfg.train.episodes
    name = tag or kind
    run_dir = out_dir or (cfg.output.out_dir / "runs" / f"{name}_s{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    env = ElevatorEnv(cfg)
    agent: Agent = make_agent(cfg, env, kind, seed)
    history: list[dict[str, Any]] = []
    eval_returns: list[dict[str, Any]] = []
    start = time.perf_counter()
    best_eval = -float("inf")
    total_steps = 0

    assert isinstance(cfg.train.eval_episode_seed, int)
    for episode in range(episodes):
        env.reset(seed=train_seed(seed, episode))
        total = 0.0
        losses: list[float] = []
        steps = 0
        while env.decision is not None:
            state = agent.encode(env)
            action = agent.act(state, explore=True)
            _, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            next_state = None if done else agent.encode(env)
            loss = agent.update(state, action, reward, next_state, done)
            if loss is not None:
                losses.append(loss)
            total += reward
            steps += 1
            total_steps += 1
            if done:
                break
        metrics = env.metrics()
        row: dict[str, Any] = {
            "episode": episode,
            "steps": steps,
            "return": total,
            "mean_wait": metrics["mean_wait"],
            "abandon_rate": metrics["abandon_rate"],
            "epsilon": agent.epsilon,
            "loss": float(np.mean(losses)) if losses else None,
        }
        history.append(row)
        if (episode + 1) % cfg.train.eval_every == 0 or episode == episodes - 1:
            eval_metrics = run_episode(
                env,
                lambda environment: int(agent.act(agent.encode(environment), explore=False)),
                cfg.train.eval_episode_seed,
            )
            best_eval = max(best_eval, eval_metrics["return"])
            eval_returns.append(
                {
                    "episode": episode + 1,
                    "steps_total": total_steps,
                    "return": eval_metrics["return"],
                    "mean_wait": eval_metrics["mean_wait"],
                    "abandon_rate": eval_metrics["abandon_rate"],
                }
            )
            logger.info(
                "ep %3d/%d steps=%6d return=%8.2f wait=%6.2f abandon=%.3f eps=%.3f",
                episode + 1,
                episodes,
                total_steps,
                eval_metrics["return"],
                eval_metrics["mean_wait"],
                eval_metrics["abandon_rate"],
                agent.epsilon,
            )
        elif episode % 10 == 0:
            logger.info(
                "ep %3d/%d steps=%6d train_return=%8.2f wait=%6.2f",
                episode + 1,
                episodes,
                total_steps,
                total,
                metrics["mean_wait"],
            )

    wall = time.perf_counter() - start
    agent.save(run_dir / "agent.pt")
    save_config(cfg, run_dir / "config.yaml")
    meta = run_meta(cfg, kind, seed)
    meta["episodes_run"] = episodes
    meta["wall_seconds"] = wall
    meta["environment_steps"] = total_steps
    if hasattr(agent, "q"):
        meta["q_states"] = len(getattr(agent, "q"))
    write_json(run_dir / "history.json", history)
    write_json(run_dir / "eval_curve.json", eval_returns)
    write_json(run_dir / "run_meta.json", meta)
    logger.info(
        "saved %s (%d episodes, %d steps, %.1f s)", run_dir / "agent.pt", episodes, total_steps, wall
    )
    return {
        "kind": kind,
        "seed": seed,
        "run_dir": str(run_dir),
        "checkpoint": str(run_dir / "agent.pt"),
        "episodes": episodes,
        "steps": total_steps,
        "wall_seconds": wall,
        "best_eval_return": best_eval if eval_returns else None,
        "final_eval_return": eval_returns[-1]["return"] if eval_returns else None,
        "history": history,
        "eval_curve": eval_returns,
        "meta": meta,
    }


def load_agent(cfg: Config, kind: str, checkpoint: Path) -> Agent:
    env = ElevatorEnv(cfg)
    agent = make_agent(cfg, env, kind, 0)
    agent.load(checkpoint)
    return agent
