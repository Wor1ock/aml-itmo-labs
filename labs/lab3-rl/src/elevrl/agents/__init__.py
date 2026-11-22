"""Agent implementations and the factory used by the training loop."""

from __future__ import annotations

from ..config import Config
from ..env import ElevatorEnv
from .base import Agent
from .dqn import DQNAgent
from .tabular import TabularAgent


def make_agent(cfg: Config, env: ElevatorEnv, kind: str, seed: int) -> Agent:
    if kind == "tabular":
        return TabularAgent(env.n_actions, cfg.agent, seed=seed)
    if kind == "dqn":
        return DQNAgent(env.obs_dim, env.n_actions, cfg.agent, cfg.train, seed=seed)
    raise ValueError(f"unknown agent {kind!r}")


__all__ = ["Agent", "DQNAgent", "TabularAgent", "make_agent"]
