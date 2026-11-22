"""Agents: action bounds, finite losses, gradients and checkpoint round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from elevrl.agents import make_agent
from elevrl.config import Config
from elevrl.env import ElevatorEnv


def test_tabular_action_update_and_roundtrip(tiny_config: Config, tmp_path: Path) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=0)
    agent = make_agent(tiny_config, env, "tabular", seed=0)
    keys = agent.encode(env)
    action = agent.act(keys, explore=True)
    assert 0 <= action < env.action_space.n
    losses = [agent.update(keys, action, -1.0, keys, False) for _ in range(6)]
    assert any(loss is not None for loss in losses)
    assert all(np.isfinite(loss) for loss in losses if loss is not None)
    assert len(agent.q) >= 1
    path = tmp_path / "agent.pt"
    agent.save(path)
    clone = make_agent(tiny_config, env, "tabular", seed=0)
    clone.load(path)
    assert clone.q.keys() == agent.q.keys()
    assert clone.act(keys, explore=False) == agent.act(keys, explore=False)


def test_tabular_greedy_is_deterministic(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=1)
    agent = make_agent(tiny_config, env, "tabular", seed=0)
    keys = agent.encode(env)
    first = agent.act(keys, explore=False)
    assert all(agent.act(keys, explore=False) == first for _ in range(5))


def test_dqn_loss_and_gradients(tiny_config: Config) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=0)
    agent = make_agent(tiny_config, env, "dqn", seed=0)
    obs = agent.encode(env)
    assert obs.shape == (env.obs_dim,)
    action = agent.act(obs, explore=True)
    assert 0 <= action < env.action_space.n
    losses = []
    for _ in range(20):
        loss = agent.update(obs, action, -1.0, obs, False)
        if loss is not None:
            losses.append(loss)
    assert losses and all(np.isfinite(losses))
    total = sum(
        float(parameter.grad.abs().sum())
        for parameter in agent.online.parameters()
        if parameter.grad is not None
    )
    assert total > 0


def test_dqn_roundtrip(tiny_config: Config, tmp_path: Path) -> None:
    env = ElevatorEnv(tiny_config)
    env.reset(seed=0)
    agent = make_agent(tiny_config, env, "dqn", seed=0)
    obs = agent.encode(env)
    path = tmp_path / "agent.pt"
    agent.save(path)
    clone = make_agent(tiny_config, env, "dqn", seed=0)
    clone.load(path)
    with torch.no_grad():
        left = agent.online(torch.as_tensor(obs).unsqueeze(0))
        right = clone.online(torch.as_tensor(obs).unsqueeze(0))
    assert torch.allclose(left, right)
