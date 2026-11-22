"""Factored tabular Q-learning with n-step returns and replay.

The Q table is keyed by per-action features (closest car, direction match,
load, queue context), so cars share experience. The decision chain is long, so
one-step updates are folded into n-step returns and replayed; the learner
itself is still a lookup table with no function approximator.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import AgentConfig
from ..env import ElevatorEnv
from .features import action_keys

Key = tuple[int, ...]
Keys = tuple[Key, ...]
Transition = tuple[Key, float, Keys, bool]


class TabularAgent:
    def __init__(self, n_actions: int, cfg: AgentConfig, seed: int = 0) -> None:
        self.n_actions = n_actions
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.q: dict[Key, float] = {}
        self.replay: deque[Transition] = deque(maxlen=cfg.replay_size)
        self.pending: deque[tuple[Key, float]] = deque()
        self.steps = 0
        self.q_default = 0.0

    @property
    def epsilon(self) -> float:
        cfg = self.cfg
        progress = min(1.0, self.steps / cfg.epsilon_decay_steps)
        return cfg.epsilon_start + progress * (cfg.epsilon_end - cfg.epsilon_start)

    def encode(self, env: ElevatorEnv) -> Keys:
        self.q_default = env.lower_bound()
        return action_keys(env, self.cfg.use_direction)

    def value(self, key: Key) -> float:
        return self.q.get(key, self.q_default)

    def act(self, keys: Keys, explore: bool) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        values = np.asarray([self.value(key) for key in keys])
        best = np.flatnonzero(values == values.max())
        if len(best) > 1 and explore:
            return int(self.rng.choice(best))
        return int(best[0])

    def update(
        self,
        keys: Keys,
        action: int,
        reward: float,
        next_keys: Keys | None,
        done: bool,
    ) -> float | None:
        """Fold one transition into n-step returns, then replay a few updates."""
        self.pending.append((keys[action], reward))
        self.steps += 1
        if not done and len(self.pending) >= self.cfg.n_step:
            self._emit(next_keys, done, flush=False)
        if done:
            while self.pending:
                self._emit(None, True, flush=True)
        errors = [self._replay() for _ in range(min(self.cfg.updates_per_step, len(self.replay)))]
        return float(np.mean(np.abs(errors))) if errors else None

    def _emit(self, next_keys: Keys | None, done: bool, flush: bool) -> None:
        key, _ = self.pending[0]
        total = 0.0
        discount = 1.0
        for _, reward in self.pending:
            total += discount * reward
            discount *= self.cfg.gamma
        self.pending.popleft()
        if flush:
            self.replay.append((key, total, (), True))
        else:
            assert next_keys is not None
            self.replay.append((key, total, next_keys, done))

    def _replay(self) -> float:
        key, total, next_keys, done = self.replay[int(self.rng.integers(0, len(self.replay)))]
        target = total
        if not done and next_keys:
            target += (self.cfg.gamma ** self.cfg.n_step) * max(self.value(k) for k in next_keys)
        error = target - self.value(key)
        self.q[key] = self.value(key) + self.cfg.alpha * error
        return float(error)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"q": self.q, "steps": self.steps, "n_actions": self.n_actions}, path)

    def load(self, path: Path) -> None:
        payload: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        self.q = {tuple(key): float(value) for key, value in payload["q"].items()}
        self.steps = int(payload.get("steps", 0))
