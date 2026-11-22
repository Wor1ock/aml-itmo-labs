"""Double DQN with replay buffer and target network (own implementation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ..config import AgentConfig, TrainConfig
from ..env import ElevatorEnv


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(
        self, obs: np.ndarray, action: int, reward: float, next_obs: np.ndarray, done: bool
    ) -> None:
        i = self.pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.integers(0, self.size, size=batch)
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "dones": self.dones[idx],
        }


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        cfg: AgentConfig,
        train_cfg: TrainConfig,
        seed: int = 0,
    ) -> None:
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.device = self._device(train_cfg.device)
        self.online = QNet(obs_dim, n_actions, cfg.dqn.hidden).to(self.device)
        self.target = QNet(obs_dim, n_actions, cfg.dqn.hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.dqn.lr)
        self.buffer = ReplayBuffer(cfg.dqn.buffer_size, obs_dim)
        self.steps = 0
        self.updates = 0

    @staticmethod
    def _device(name: str) -> torch.device:
        if name == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("train.device=cuda but no CUDA device is visible")
            return torch.device("cuda")
        if name == "auto" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    @property
    def epsilon(self) -> float:
        cfg = self.cfg
        progress = min(1.0, self.steps / cfg.epsilon_decay_steps)
        return cfg.epsilon_start + progress * (cfg.epsilon_end - cfg.epsilon_start)

    def encode(self, env: ElevatorEnv) -> np.ndarray:
        return env.observation()

    def act(self, state: np.ndarray, explore: bool) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        with torch.no_grad():
            x = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.online(x).argmax(dim=1).item())

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray | None,
        done: bool,
    ) -> float | None:
        assert next_state is not None or done
        self.buffer.add(state, action, reward, next_state if next_state is not None else state, done)
        self.steps += 1
        if self.buffer.size < self.cfg.dqn.warmup or self.steps % self.cfg.dqn.train_every != 0:
            return None
        batch = self.buffer.sample(self.cfg.dqn.batch_size, self.rng)
        obs = torch.as_tensor(batch["obs"], device=self.device)
        actions = torch.as_tensor(batch["actions"], device=self.device)
        rewards = torch.as_tensor(batch["rewards"], device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], device=self.device)
        dones = torch.as_tensor(batch["dones"], device=self.device)
        with torch.no_grad():
            if self.cfg.dqn.double:
                next_actions = self.online(next_obs).argmax(dim=1, keepdim=True)
                next_values = self.target(next_obs).gather(1, next_actions).squeeze(1)
            else:
                next_values = self.target(next_obs).max(dim=1).values
            targets = rewards + self.cfg.gamma * (1.0 - dones) * next_values
        values = self.online(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.cfg.dqn.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.online.state_dict(),
                "obs_dim": self.obs_dim,
                "n_actions": self.n_actions,
                "hidden": self.cfg.dqn.hidden,
                "steps": self.steps,
            },
            path,
        )

    def load(self, path: Path) -> None:
        payload: dict[str, Any] = torch.load(path, map_location=self.device, weights_only=False)
        self.online.load_state_dict(payload["model"])
        self.target.load_state_dict(payload["model"])
        self.steps = int(payload.get("steps", 0))
