"""Agent interface shared by the tabular and neural implementations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from ..env import ElevatorEnv


class Agent(Protocol):
    """Minimal contract: encode a state, act on it, learn from one transition."""

    @property
    def epsilon(self) -> float: ...

    def encode(self, env: ElevatorEnv) -> Any: ...

    def act(self, state: Any, explore: bool) -> int: ...

    def update(
        self, state: Any, action: int, reward: float, next_state: Any, done: bool
    ) -> float | None: ...

    def save(self, path: Path) -> None: ...

    def load(self, path: Path) -> None: ...
