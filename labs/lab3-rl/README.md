# Lab 3 — RL elevator dispatcher

Group elevator control as a real sequential decision problem: passengers arrive on a
synthetic daily profile, a dispatcher assigns each waiting passenger to one of the cars,
and the cost is the integral of the queue plus abandon and stop penalties.

The project contains a Gymnasium environment with a seeded event-driven simulator, two
hand-written learning agents (Double DQN and tabular Q-learning), five non-learned
baselines, a seed grid with confidence intervals, ablations, stress tests, a self-contained
HTML report, and a playable browser demo.

The assignment text is in [`TASK.md`](TASK.md).

## Quick start

```bash
uv sync --all-groups
uv run python -m elevrl.cli smoke --config configs/smoke.yaml   # seconds
uv run python -m elevrl.cli eda --config configs/default.yaml
uv run python -m elevrl.cli experiments --config configs/default.yaml
uv run python -m elevrl.cli report --config configs/default.yaml
```

Docker:

```bash
docker compose build
docker compose up smoke      # tiny end-to-end run, writes report_smoke/
docker compose up app        # full grid, writes report/
docker compose up demo       # playable page on http://localhost:8000
```

`docker compose up demo` trains a small demo agent on first start (about a minute on CPU),
then serves the page. The page is self-contained: canvas, vanilla JS and Python's
`http.server`; no CDN and no frontend build.

The image uses the CUDA 12.1 PyTorch wheel from the neighbouring lab. It runs on CPU when
no GPU is visible; to shrink the image, point `[tool.uv.sources]` at the CPU index in
`pyproject.toml`.

## MDP

| element | definition |
|---|---|
| state | per car: floor, direction, load, claimed stops, assigned passengers, distance to the target; per floor: up/down queues and max wait; aggregates: time of day, waiting, abandoned, phase of the demand profile |
| action | index of the car that serves the longest-waiting unassigned passenger |
| transition | event-driven time: arrival, car movement, door opening/closing, boarding, alighting, patience timeout |
| reward | `r = −(∫ waiting dt)/W0 − c_abandon·N_abandoned − c_stop·N_stops − c_pickup·ETA_pickup/W0` |
| episode | one synthetic day plus a drain window |
| stochasticity | arrivals, destinations and patience; all driven by one `numpy.random.Generator` |

`W0` (`reward.wait_scale`) turns passenger-seconds into reward units. The first three terms
are the service cost and define the reported return; the pickup term is a documented
shaping signal that gives the learner an immediate preference for cars that can arrive
sooner. Its contribution is measured by the `no_pickup_shaping` ablation, and every
metric is computed from the service cost only.

The wait action is implemented (`sim.allow_wait`) but disabled in the main MDP. With it
enabled, both learners discover that deferring a decision produces a small immediate cost
and starve the queue; the `with_wait_action` ablation keeps that failure visible.

## Environment

- Gymnasium API: `reset(seed=...) -> (obs, info)`, `step(action) -> (obs, reward, terminated, truncated, info)`.
- Explicit `Box` observation and `Discrete` action space.
- Determinism: same seed and same actions give the same trajectory (tested).
- Invariants: cars stay inside the building, capacity is never exceeded, passengers are
  conserved, alighting happens only at the destination.
- Seedable demand generator: piecewise-constant Poisson thinning with up, down, mixed and
  two-way flow patterns. No data download.
- News: `info["reward_parts"]` carries each reward component separately.

The car model is deliberately simple: constant travel time per floor, fixed door dwell,
SCAN order over claimed stops. No acceleration, energy or door-width model.

## Agents

- **Double DQN** (`src/elevrl/agents/dqn.py`): MLP over the flat observation, replay buffer,
  target network, double-Q target, Huber loss, Adam, epsilon schedule. Own core, no
  stable-baselines3.
- **Tabular Q-learning** (`src/elevrl/agents/tabular.py`): a table keyed by per-action
  features (distance rank of the car, direction match, load, queue context). Transitions
  are folded into n-step returns and replayed. The table is shared across cars, which is
  the only way a few hundred daily episodes are enough.

The tabular agent is also the "tabular vs neural" ablation. On this task the neural agent
wins clearly over the table: the table loses absolute travel time and the interaction
between load and route. The DQN lands close to collective control within the seed
interval, and the ETA oracle remains the stronger upper bound.

## Baselines

- random: uniform over cars;
- round-robin: cars in rotation;
- nearest car: smallest floor distance, capacity-aware;
- collective control: prefer a car already heading towards the passenger, then idle, then
  nearest by full stop-list ETA;
- oracle: full stop-list ETA dispatcher. It is a strong heuristic upper bound, not the
  true optimum.

All baselines are evaluated on the same eval seeds and episodes as the agents.

## Protocol

- Training and evaluation are separate: train seeds `1_000_000 + seed*1000 + episode`,
  eval seeds `2_000_000 + seed*1000 + episode`.
- Evaluation is greedy: `argmax` only, no epsilon and no random tie-breaking.
- Five training seeds, six eval episodes per eval seed, mean and 95% t-interval.
- Learning curves use periodic greedy evaluation on a fixed validation episode.
- Full run: `experiments` command; the smoke config exercises the same pipeline in seconds.

## Results

Full grid on CPU: 29 minutes, 5 training seeds, 5 eval seeds, 6 episodes per eval seed.
CIs are 95% t-intervals; baselines vary over eval seeds, learned agents over training
seeds.

| method | return | mean wait, s | p95, s | abandoned, % | stops/pax | fairness |
|---|---|---|---|---|---|---|
| random | -420.0 [-437.8; -402.2] | 41.9 | 120.6 | 9.3 | 1.82 | 1.86 |
| round-robin | -419.4 [-436.4; -402.4] | 40.9 | 122.3 | 9.2 | 1.99 | 1.82 |
| nearest | -385.0 [-409.0; -361.0] | 40.4 | 110.0 | 8.8 | 1.58 | 1.71 |
| collective | -367.4 [-391.4; -343.3] | 37.9 | 106.7 | 8.0 | 1.95 | 1.72 |
| oracle (ETA) | -341.4 [-360.6; -322.2] | 37.6 | 108.1 | 7.5 | 1.62 | 1.77 |
| Double DQN | -373.3 [-400.5; -346.1] | 39.5 | 110.8 | 8.3 | 1.67 | 1.80 |
| tabular Q | -433.0 [-451.0; -415.0] | 43.0 | 122.0 | 9.7 | 1.79 | 1.88 |

What the numbers say:

- the DQN has a better mean than random, round-robin and nearest, but the nearest
  interval overlaps; it is statistically on par with collective control, and the ETA
  oracle remains the upper bound;
- the tabular agent does not beat random: the factored table cannot represent absolute
  travel time and the load/route interaction. This is the main negative result of the
  algorithm ablation;
- the pickup shaping has no measured benefit: the no-shaping DQN is not worse, so the main
  result does not rely on the shaping term;
- removing the abandon penalty or raising the stop penalty does not produce a measurable
  shortcut on this horizon; the clear reward-hacking case is the wait action;
- the no-direction observation is statistically indistinguishable from the full one.

| variant | return | mean wait, s | p95, s | abandoned, % | stops/pax |
|---|---|---|---|---|---|
| with wait action | -1057.8 [-2389.2; 273.6] | 78.2 | 253.0 | 26.6 | 1.52 |
| no direction state | -371.2 [-418.7; -323.7] | 39.7 | 110.1 | 8.2 | 1.63 |
| no abandon penalty | -431.0 [-460.1; -401.9] | 43.1 | 123.5 | 9.5 | 1.80 |
| high stop penalty | -421.4 [-491.8; -351.1] | 42.5 | 120.3 | 9.4 | 1.73 |
| no pickup shaping | -354.4 [-364.6; -344.2] | 38.7 | 109.0 | 7.7 | 1.65 |

The wait-action CI is wide because one seed collapses much harder than the others; the
abandoned share shows the failure more clearly than the return.

### Stress test

| scenario | policy | return | mean wait, s | abandoned, % |
|---|---|---|---|---|
| morning peak | random | -152.7 | 29.2 | 4.0 |
| morning peak | nearest | -202.0 | 33.2 | 6.6 |
| morning peak | collective | -162.0 | 29.4 | 4.1 |
| morning peak | oracle | -116.2 | 29.1 | 2.5 |
| morning peak | DQN | -149.5 | 29.8 | 4.1 |
| evening peak | random | -168.7 | 32.5 | 4.3 |
| evening peak | nearest | -198.5 | 37.7 | 5.8 |
| evening peak | collective | -162.2 | 30.6 | 3.9 |
| evening peak | oracle | -141.4 | 29.9 | 3.4 |
| evening peak | DQN | -184.4 | 35.8 | 5.1 |
| lunch two-way | random | -80.4 | 31.0 | 7.9 |
| lunch two-way | nearest | -68.1 | 28.0 | 6.9 |
| lunch two-way | collective | -64.9 | 25.5 | 6.7 |
| lunch two-way | oracle | -55.0 | 23.9 | 5.5 |
| lunch two-way | DQN | -76.8 | 30.9 | 8.2 |
| car out | random | -428.1 | 42.7 | 9.5 |
| car out | nearest | -418.1 | 42.5 | 9.5 |
| car out | collective | -389.5 | 40.1 | 8.4 |
| car out | oracle | -365.4 | 39.9 | 7.8 |
| car out | DQN | -376.7 | 40.4 | 8.3 |

The DQN beats collective on the morning peak and on the retrained two-car building, but
degrades on the unseen evening and lunch flows. The oracle wins every scenario. That is
the expected distribution-shift result: the policy transfers to the morning profile it
was trained on and not to the reverse flow.

## Ablations

| variant | what changes |
|---|---|
| with_wait_action | adds the "wait" action to the DQN |
| no_direction_state | zeros car/passenger direction in the observation |
| no_abandon_penalty | sets `c_abandon = 0` |
| high_stop_penalty | sets `c_stop = 0.5` (25x) |
| no_pickup_shaping | sets `c_pickup = 0` |
| tabular vs DQN | algorithm comparison in the main table |

Each ablation runs on three seeds; the report shows mean and 95% CI. Reward-changing
ablations are always scored with the original service cost, otherwise their returns would
not be comparable. `no_abandon_penalty` and `high_stop_penalty` are trained on the tabular
agent; the other three on the Double DQN. The ablation budget is reduced (80-150 episodes),
so these are qualitative checks, not precise measurements of each term's contribution.

## Demo

`docker compose up demo` opens `http://localhost:8000`. The page has two modes:

- **watch the agent**: replay the trained policy frame by frame, with pause, speed, and a
  policy selector (agent, collective, nearest, random);
- **play yourself**: the same seed and the same passenger stream; pick a car for each
  highlighted passenger and compare your final return, mean wait, abandoned count and
  stop count with the agent's run.

The demo uses `configs/demo.yaml`: eight floors, three cars, a fifteen-minute
shift-change scenario with about twenty passengers. A tabular agent is trained on first
start because it is fast; the main experimental results use the Double DQN. The demo is a
convenience layer: the graded rollout is still `rollout.gif` from the experiment pipeline.

## Stress tests

`morning_peak`, `evening_peak`, `lunch_two_way` change the demand distribution without
retraining. `car_out` removes a car and retrains the agent, because the network input is
tied to the fleet size. Results and degradation are in `report/index.html`.

## Reward hacking and failure analysis

- The wait action is the clearest failure: the agent defers assignments, the queue grows
  and the abandoned share jumps. It is excluded from the main MDP and kept as an ablation.
- Removing the abandon penalty did not increase the abandoned share at this horizon:
  the agent found no such shortcut. The design is still unsafe, because the reward stops
  distinguishing "served" from "abandoned" even when the effect is not measurable.
- A high stop penalty did not worsen waiting or p95: the difference from the tabular
  baseline is within spread, so saving stops did not turn into a metric shortcut.
- The tabular agent plateaus near round-robin; discretisation loses the absolute ETA and
  the load/route interaction.
- The neural policy is tied to the fleet size; a lost car requires retraining.

## Tests and typing

```bash
uv run mypy
uv run pytest
```

The suite covers the environment contract, determinism, invariants, reward bounds, policy
action bounds, agent updates/gradients/checkpoints, evaluation aggregation and CIs, and an
integration run that trains, evaluates, writes both HTML reports and exercises the demo
HTTP API.

## Verification

Checks run in this repository:

- `uv run mypy` — clean, 29 source files;
- `uv run pytest -q` — 34 passed;
- `uv run python -m elevrl.cli smoke --config configs/smoke.yaml` — writes
  `outputs_smoke/summary.json`, `report_smoke/index.html` and `report_smoke/eda.html`;
- `docker compose run --rm smoke` — exits 0 and writes the same artefacts from inside the
  container;
- `docker compose run --rm test` — mypy clean, 34 tests passed inside the image;
- `docker compose up -d demo` — `/api/health` returns 200, the page contains the canvas,
  and `/api/rollout?policy=agent` returns the recorded frames;
- full grid — 29 minutes on CPU, 5 training seeds, 6 eval episodes per eval seed.

## Layout

```text
configs/            default, smoke, demo
src/elevrl/
  env/              Gymnasium environment, passenger/car model
  agents/           Double DQN, tabular Q-learning
  policies.py       random, round-robin, nearest, collective, oracle
  scenarios.py      stress scenarios
  train.py          one agent, one seed
  evaluate.py       eval episodes, aggregation, CIs
  experiments.py    the seed/ablation/stress grid
  viz/              curves, policy map, rollout GIF
  report/           eda.html and index.html
  demo/             canvas page and stdlib server
tests/              unit and integration tests
```

## Novelty

Not FrozenLake, Connect-4, Blackjack or bike-fleet REINFORCE. The simulator, state,
action, reward and baselines are built for this lab; the environment is not a standard
Gymnasium task, and the autoscaling example from the assignment is not repeated.

## Limitations

- Synthetic demand: no real building traces, no passenger route choice, no stairs.
- Linear travel time, no acceleration, energy, door width or maintenance model.
- A single passenger is assigned to one car; no reassignment.
- The full CPU grid takes tens of minutes; the smoke config and the demo are fast.
- The oracle is a strong ETA heuristic, not an optimal controller.
