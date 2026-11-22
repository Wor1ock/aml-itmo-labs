"""Tabular Q-learning on a discretised elevator state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import AgentConfig
from ..env import ElevatorEnv
from .features import tabular_state


class TabularAgent:
    def __init__(self, n_actions: int, cfg: AgentConfig, seed: int = 0) -> None:
        self.n_actions = n_actions
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.q: dict[tuple[int, ...], np.ndarray] = {}
        self.steps = 0

    @property
    def epsilon(self) -> float:
        cfg = self.cfg
        progress = min(1.0, self.steps / cfg.epsilon_decay_steps)
        return cfg.epsilon_start + progress * (cfg.epsilon_end - cfg.epsilon_start)

    def encode(self, env: ElevatorEnv) -> tuple[int, ...]:
        return tabular_state(env, self.cfg.use_direction)

    def _row(self, state: tuple[int, ...]) -> np.ndarray:
        row = self.q.get(state)
        if row is None:
            row = np.zeros(self.n_actions, dtype=np.float64)
            self.q[state] = row
        return row

    def act(self, state: tuple[int, ...], explore: bool) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        row = self._row(state)
        best = np.flatnonzero(row == row.max())
        if len(best) > 1:
            return int(self.rng.choice(best))
        return int(best[0])

    def update(
        self,
        state: tuple[int, ...],
        action: int,
        reward: float,
        next_state: tuple[int, ...] | None,
        done: bool,
    ) -> float | None:
        row = self._row(state)
        target = reward
        if not done and next_state is not None:
            target += self.cfg.gamma * float(self._row(next_state).max())
        error = target - row[action]
        row[action] += self.cfg.alpha * error
        self.steps += 1
        return float(abs(error))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"q": self.q, "steps": self.steps, "n_actions": self.n_actions}, path)

    def load(self, path: Path) -> None:
        payload: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        self.q = {tuple(key): np.asarray(value, dtype=np.float64) for key, value in payload["q"].items()}
        self.steps = int(payload.get("steps", 0))
