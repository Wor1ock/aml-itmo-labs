from __future__ import annotations

import time

from elevrl.config import Config, load_config
from elevrl.env import ElevatorEnv


def main() -> None:
    cfg = load_config("configs/default.yaml") if __import__("pathlib").Path("configs/default.yaml").exists() else Config()
    env = ElevatorEnv(cfg)
    rng = __import__("numpy").random.default_rng(0)
    start = time.perf_counter()
    obs, info = env.reset(seed=1)
    total = 0.0
    steps = 0
    while True:
        action = int(rng.integers(0, env.action_space.n))
        obs, reward, term, trunc, info = env.step(action)
        total += reward
        steps += 1
        if term or trunc:
            break
    elapsed = time.perf_counter() - start
    print("steps", steps, "return", round(total, 3), "elapsed", round(elapsed, 3))
    print("obs", obs.shape, "space", env.observation_space.contains(obs))
    for key, value in env.metrics().items():
        print(f"{key:16s} {value:10.3f}")


if __name__ == "__main__":
    main()
