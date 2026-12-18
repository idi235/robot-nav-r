# Design notes

## Why this benchmark
Many small navigation demos use a single fixed map, so they measure memorisation rather than navigation.
Here every episode uses a freshly generated, guaranteed-solvable layout; train, validation and test layouts come from
disjoint seed ranges; and the agent only senses its surroundings, as a real robot with a short-range sensor would.

## Environment (`src/robotnav/env.py`)
* 16x16 grid, **20 % of the cells are obstacles (about 51 per map, range 37-70)**; start and goal are at least 16 cells
  apart (Manhattan) and a BFS check guarantees that a path exists. The optimal path length is stored with the layout.
* Observation (52 numbers): 5x5 occupancy window (borders count as obstacles), 5x5 window of recent visit counts
  (a cheap memory that lets a reactive policy escape dead ends), and the goal offset (dy, dx) divided by 20.
* Actions: up / down / left / right. Bumping into an obstacle keeps the robot in place and is penalised.
* Optional actuator slip: with probability `p` the executed action is replaced by a random one.
* Reward: +1 at the goal, -0.01 per step, -0.05 per collision, plus potential-based shaping
  `gamma * phi(s') - phi(s)` with `phi(s) = -manhattan(s, goal) / size` (Ng et al., 1999), which does not change the
  optimal policy. Episodes are truncated after `6 * size` steps.

## Agents
| Agent | State / function approximator | Notes |
|---|---|---|
| Tabular Q-learning | 3x3 occupancy (9 bits) x sign of goal direction = 4608 states | purely reactive baseline |
| DQN | MLP 52-128-128-4 (ReLU), Adam, replay buffer, target network, Huber loss, gradient clipping | NumPy, manual back-prop |
| Double DQN | same, next action chosen by the online network and evaluated by the target network | |

The back-propagation is verified against finite differences in `tests/test_agents.py`.

## Reference policies
`random`, `greedy` (reactive, Manhattan distance), `greedy+memory` (same plus a penalty on already visited cells, weight
fixed a priori and never tuned on test layouts) and an `oracle` that follows a shortest path computed on the full map.

## Evaluation protocol
* Layout seeds: training 0-1999 (or as configured), validation 50000-50099, test 100000-100299.
* Metrics per episode: success, **SPL** (success weighted by path length, Anderson et al., 2018:
  `success * optimal / max(optimal, steps)`), number of collisions.
* Policies are evaluated greedily (epsilon = 0). The replication unit is the **independent training run**; confidence
  intervals are percentile bootstraps over runs; algorithm comparisons use two-sided Mann-Whitney U tests on per-run
  success with Holm correction over all comparisons.
* Out-of-distribution conditions: obstacle density 10 / 30 / 35 %, actuator slip 0.1 / 0.2 / 0.3, 20x20 maps.
