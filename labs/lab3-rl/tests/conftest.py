"""Fixtures with a tiny deterministic environment: no network, no training runs."""

from __future__ import annotations

from pathlib import Path

import pytest

from elevrl.config import (
    AgentConfig,
    BuildingConfig,
    Config,
    DemandConfig,
    DemandSegment,
    DemoConfig,
    DQNConfig,
    EvalConfig,
    ExperimentsConfig,
    OutputConfig,
    RewardConfig,
    SimConfig,
    TrainConfig,
)


@pytest.fixture
def tiny_config(tmp_path: Path) -> Config:
    return Config(
        building=BuildingConfig(
            floors=5, cars=2, capacity=4, seconds_per_floor=2.0, door_seconds=4.0
        ),
        demand=DemandConfig(
            day_seconds=900.0,
            patience_mean=120.0,
            patience_min=10.0,
            patience_max=300.0,
            schedule=(
                DemandSegment(0.0, 450.0, 0.03, "up"),
                DemandSegment(450.0, 900.0, 0.02, "mixed"),
            ),
        ),
        reward=RewardConfig(wait_scale=60.0, abandon_penalty=5.0, stop_penalty=0.02, pickup_penalty=1.0),
        sim=SimConfig(
            drain_seconds=300.0, wait_hold_seconds=10.0, allow_wait=False, max_steps=5000
        ),
        agent=AgentConfig(
            kind="tabular",
            gamma=1.0,
            alpha=0.2,
            epsilon_decay_steps=100,
            n_step=3,
            replay_size=1000,
            updates_per_step=2,
            dqn=DQNConfig(
                hidden=16,
                batch_size=8,
                buffer_size=2000,
                target_sync=10,
                warmup=8,
                train_every=1,
            ),
        ),
        train=TrainConfig(episodes=1, eval_every=1, eval_episode_seed=777, device="cpu"),
        eval=EvalConfig(episodes=1, seeds=(0, 1, 2), ablation_episodes=1),
        output=OutputConfig(out_dir=tmp_path / "outputs", report_dir=tmp_path / "report"),
        experiments=ExperimentsConfig(
            seeds=(0, 1, 2),
            ablation_seeds=(0, 1, 2),
            main_agents=("tabular",),
            baselines=("random", "nearest"),
            ablations=(),
            stress=(),
            main_train_episodes=1,
            ablation_train_episodes=1,
            stress_train_episodes=1,
        ),
        demo=DemoConfig(
            host="127.0.0.1",
            port=8000,
            seed=7,
            train_if_missing=False,
            bootstrap_episodes=1,
            max_rollout_frames=200,
        ),
    )
