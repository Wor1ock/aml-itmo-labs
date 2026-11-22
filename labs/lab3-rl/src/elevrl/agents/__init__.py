"""Agent implementations."""

from __future__ import annotations

from ..config import AgentConfig, Config, TrainConfig
from ..env import ElevatorEnv
from .dqn import DQNAgent
from .tabular import TabularAgent

Agent = TabularAgent | DQNAgent


def make_agent(cfg: Config, env: ElevatorEnv, kind: str, seed: int) -> Agent:
    if kind == "tabular":
        return TabularAgent(env.action_space.n, cfg.agent, seed=seed)
    if kind == "dqn":
        return DQNAgent(env.obs_dim, env.action_space.n, cfg.agent, cfg.train, seed=seed)
    raise ValueError(f"unknown agent {kind!r}")


__all__ = ["Agent", "DQNAgent", "TabularAgent", "make_agent"]
