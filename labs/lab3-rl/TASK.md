# Lab 3 — RL elevator dispatcher

Group elevator control as a real sequential decision problem: passengers arrive on a
synthetic daily profile, a dispatcher assigns each waiting passenger to one of the cars,
and the cost is the integral of the queue plus abandon and stop penalties.

The project contains a Gymnasium environment with a seeded event-driven simulator, two
hand-written learning agents (Double DQN and tabular Q-learning), five non-learned
baselines, a seed grid with confidence intervals, ablations, stress tests, a self-contained
HTML report, and a playable browser demo.

The assignment text is in [`TASK.md`](TASK.md); the agreed topic is in
[`PROPOSAL.md`](PROPOSAL.md).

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
wins: the table loses absolute travel time and the interaction between load and route.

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

<!-- RESULTS -->

## Ablations

| variant | what changes |
|---|---|
| with_wait_action | adds the "wait" action to the DQN |
| no_direction_state | zeros car/passenger direction in the observation |
| no_abandon_penalty | sets `c_abandon = 0` |
| high_stop_penalty | sets `c_stop = 0.5` (25x) |
| no_pickup_shaping | sets `c_pickup = 0` |
| tabular vs DQN | algorithm comparison in the main table |

Each ablation runs on three seeds; the report shows mean and 95% CI.

## Stress tests

`morning_peak`, `evening_peak`, `lunch_two_way` change the demand distribution without
retraining. `car_out` removes a car and retrains the agent, because the network input is
tied to the fleet size. Results and degradation are in `report/index.html`.

## Reward hacking and failure analysis

- The wait action is the clearest failure: the agent defers assignments, the queue grows
  and the abandoned share jumps. It is excluded from the main MDP and kept as an ablation.
- Removing the abandon penalty makes "served" and "abandoned" indistinguishable to the
  reward; the abandoned share grows while the waiting cost still looks acceptable.
- A high stop penalty makes the agent save stops at the expense of waiting and p95.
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
