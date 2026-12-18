# robotnav: reproducible RL benchmark for local-sensing robot navigation

A small but carefully evaluated study of reinforcement learning for mobile-robot navigation on **procedurally generated
maps with many obstacles** (about 51 per 16x16 map instead of a handful), implemented from scratch in **pure NumPy**:
tabular Q-learning, DQN and Double DQN, with back-propagation, replay buffer and target network written by hand and checked
against finite differences. Everything reported below was produced by the code in this repository (10 independent training
runs per agent, 300 unseen test layouts per condition); no number is typed by hand.

![rollouts](figures/rollouts.png)

*Real greedy rollouts of a trained Double DQN on held-out layouts. Top row: the first three test layouts. Bottom row: the
first three layouts where this agent fails (a deliberately unflattering selection). Light blue: shortest path.*

## What is in the benchmark
* **Environment** (`src/robotnav/env.py`): 16x16 grid, 20 % obstacles, start and goal at least 16 cells apart, every layout
  checked to be solvable by BFS. The robot does not see the map: it observes a 5x5 occupancy window (a short-range sensor),
  a 5x5 trace of recently visited cells, and the goal direction. Optional **actuator slip** replaces the commanded action by a
  random one with probability p. Layouts come from disjoint seed ranges for training, validation and test.
* **Agents**: tabular Q-learning (reactive and with visit memory), DQN, Double DQN (MLP 52-128-128-4).
* **Reference policies**: random, reactive greedy, greedy with memory, and an oracle that plans on the full map.
* **Metrics**: success rate, SPL (success weighted by path length), collisions. Confidence intervals are percentile
  bootstraps over independent training runs; agent comparisons use Mann-Whitney U with Holm correction.
* **Out-of-distribution tests** (agents are trained at 16x16, 20 % obstacles, no slip): obstacle density 10 / 30 / 35 %
  (about 26 / 76 / 88 obstacles), actuator slip 0.1 / 0.2 / 0.3, and 20x20 maps (about 81 obstacles).

Design rationale: [`docs/DESIGN.md`](docs/DESIGN.md). Everything that was tried, including what did not work:
[`docs/ITERATIONS.md`](docs/ITERATIONS.md).

## Results
Held-out layouts (300 per condition), 10 training seeds per learned agent, 95 % bootstrap CI over seeds in brackets.
Heuristics and the oracle are single deterministic evaluations. Training budget: 500k environment steps for the
reactive tabular agent, DQN and Double DQN (2M steps for tabular + memory, which is cheap per step). Training one DQN takes
about 2.5-4 minutes on one CPU core.

### Success rate (%)

| Policy | heldout | train_layouts | density_0.10 | density_0.30 | density_0.35 | slip_0.1 | slip_0.2 | slip_0.3 | size_20 |
|---|---|---|---|---|---|---|---|---|---|
| random | 1.0 | 1.7 | 1.7 | 0.3 | 0.0 | 0.3 | 0.0 | 0.0 | 0.0 |
| tabular | 0.9 [0.5, 1.4] | 1.5 [0.9, 2.3] | 7.0 [5.2, 9.0] | 0.2 [0.0, 0.3] | 0.2 [0.1, 0.3] | 9.3 [7.3, 11.4] | 17.0 [14.1, 20.1] | 23.0 [19.6, 26.3] | 0.6 [0.3, 1.0] |
| tabular_mem | 72.5 [71.5, 73.6] | 73.2 [71.7, 74.8] | 95.2 [94.5, 95.8] | 36.5 [35.4, 37.5] | 26.6 [24.6, 28.3] | 78.4 [77.2, 79.6] | 79.5 [78.2, 80.7] | 76.4 [74.8, 77.8] | 66.0 [64.6, 67.3] |
| dqn | 91.5 [90.5, 92.5] | 90.8 [90.3, 91.2] | 99.0 [98.6, 99.4] | 68.3 [67.6, 69.0] | 57.6 [55.7, 59.2] | 95.3 [94.8, 95.8] | 95.3 [94.6, 96.0] | 94.5 [93.8, 95.2] | 88.2 [87.0, 89.3] |
| ddqn | 91.3 [90.4, 92.3] | 91.0 [89.8, 92.2] | 98.7 [98.4, 98.9] | 66.7 [65.0, 68.6] | 56.4 [54.8, 58.1] | 94.7 [94.1, 95.2] | 95.1 [94.7, 95.5] | 94.4 [93.8, 95.0] | 86.7 [85.1, 88.3] |
| greedy | 75.7 | 72.0 | 95.7 | 46.0 | 34.7 | 78.7 | 79.3 | 77.7 | 71.3 |
| greedy+memory | 95.0 | 94.0 | 99.7 | 79.0 | 71.7 | 93.3 | 92.7 | 94.3 | 93.0 |
| oracle | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

### SPL (x100)

| Policy | heldout | train_layouts | density_0.10 | density_0.30 | density_0.35 | slip_0.1 | slip_0.2 | slip_0.3 | size_20 |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.2 | 0.4 | 0.4 | 0.1 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| tabular | 0.9 [0.5, 1.3] | 1.4 [0.8, 2.1] | 6.7 [4.9, 8.5] | 0.2 [0.0, 0.3] | 0.2 [0.1, 0.3] | 3.8 [2.9, 4.9] | 6.2 [4.9, 7.5] | 7.8 [6.5, 9.1] | 0.6 [0.3, 0.9] |
| tabular_mem | 58.9 [57.9, 59.9] | 59.6 [58.2, 61.2] | 83.5 [82.3, 84.6] | 28.3 [27.5, 29.1] | 21.0 [19.5, 22.3] | 52.1 [51.3, 52.9] | 46.1 [45.3, 46.9] | 37.5 [36.6, 38.4] | 53.0 [51.7, 54.4] |
| dqn | 86.8 [85.8, 87.8] | 86.5 [85.4, 87.3] | 97.2 [96.6, 97.8] | 61.9 [61.1, 62.7] | 51.8 [49.9, 53.5] | 79.8 [78.9, 80.7] | 70.0 [69.0, 70.8] | 60.4 [59.5, 61.2] | 83.0 [81.4, 84.4] |
| ddqn | 86.0 [85.1, 87.0] | 86.1 [84.9, 87.2] | 96.6 [95.9, 97.0] | 60.4 [58.9, 61.9] | 50.6 [49.2, 52.1] | 78.8 [77.9, 79.5] | 69.2 [68.6, 69.8] | 59.0 [58.2, 59.7] | 80.6 [79.0, 82.0] |
| greedy | 59.5 | 58.1 | 83.1 | 34.1 | 25.2 | 53.7 | 48.9 | 43.0 | 54.5 |
| greedy+memory | 79.7 | 77.1 | 92.9 | 58.0 | 51.8 | 69.9 | 59.9 | 53.1 | 75.3 |
| oracle | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 89.1 | 77.3 | 67.5 | 100.0 |

![generalisation](figures/generalisation.png)

![learning curves](figures/learning_curves.png)

### What the results say
* **Function approximation matters.** DQN and Double DQN reach about **91 %** success and **0.86-0.87 SPL** on unseen layouts
  with 51 obstacles on average; the best tabular agent (with memory, 4x more training steps) reaches 72.5 % and the reactive
  tabular agent fails almost completely (in the rollout we inspected it oscillates between two cells; see `docs/ITERATIONS.md`).
* **DQN and Double DQN are statistically indistinguishable** here (held-out success 91.5 % vs 91.3 %, Holm-adjusted p = 1.0).
* **No overfitting to training layouts**: success on training layouts is the same as on unseen layouts (table below).
* **A strong hand-written heuristic is hard to beat.** "Greedy + memory" has the higher success rate on held-out layouts
  (95.0 % vs 91.5 %) and degrades more gracefully when maps get denser (30 % obstacles: 79.0 % vs 68.3 %) or larger
  (20x20: 93.0 % vs 88.2 %). The learned agents have the higher SPL (86.8 vs 79.7 on held-out layouts), i.e. they take
  shorter routes, but they bump into obstacles about 2.2-2.3 times per episode while the heuristics, which read the same sensor
  directly, never do. Under actuator slip, DQN success (94.5-95.3 %) is comparable to the heuristic (92.7-94.3 %); the
  heuristic's numbers come from 300 episodes only (about +-3 points at 95 % for a rate near 93 %), so this is not a clear gap.
* **Failure modes of the learned agents are timeouts**, either loops (layouts 100064 and 100067 in the figure) or being
  stuck bumping into an obstacle (layout 100060: 70 collisions). Small test-time exploration (epsilon = 0.05) raises success
  by about 3 points and lowers SPL, which is consistent with the loop explanation (table below, secondary analysis).

### Generalisation gap (success on training layouts minus held-out layouts)

| Agent | gap (pp) [95% CI] | Wilcoxon p |
|---|---|---|
| tabular | 0.6 [0.1, 1.2] | 0.078 |
| tabular_mem | 0.7 [-1.5, 2.9] | 0.574 |
| dqn | -0.7 [-1.8, 0.4] | 0.250 |
| ddqn | -0.3 [-2.2, 1.3] | 0.969 |

### Test-time exploration on held-out layouts (secondary analysis, not used for ranking)

| Agent | metric | greedy (eps=0) | eps=0.05 | Wilcoxon p |
|---|---|---|---|---|
| tabular | success | 0.9 [0.5, 1.4] | 5.4 [3.8, 7.0] | 0.002 |
| tabular | spl | 0.9 [0.5, 1.3] | 2.4 [1.6, 3.2] | 0.002 |
| tabular_mem | success | 72.5 [71.5, 73.6] | 76.8 [75.8, 77.9] | 0.002 |
| tabular_mem | spl | 58.9 [57.9, 59.9] | 56.0 [55.0, 57.1] | 0.002 |
| dqn | success | 91.5 [90.5, 92.4] | 94.6 [93.8, 95.3] | 0.002 |
| dqn | spl | 86.8 [85.8, 87.8] | 83.6 [82.8, 84.4] | 0.002 |
| ddqn | success | 91.3 [90.4, 92.3] | 94.0 [93.4, 94.7] | 0.002 |
| ddqn | spl | 86.0 [85.1, 87.0] | 82.4 [81.7, 83.1] | 0.002 |

Pairwise tests for every condition: [`results/summary.md`](results/summary.md) and `results/stats_pairwise.csv`.

## Reproduce
```bash
git clone https://github.com/idi235/robot-nav-r.git
cd robot-nav-r
pip install -e ".[dev]"          # numpy, scipy, pandas, matplotlib, pytest
pytest -q                         # 21 tests (layout validity, shaping, finite-difference gradient check, ...)
python experiments/run_experiments.py --seeds 10 --steps 500000 --workers 2
python experiments/run_experiments.py --algos tabular_mem --steps 2000000 --merge
python analysis/aggregate.py      # tables + statistics -> results/
python analysis/make_figures.py   # figures/
```
The full pipeline takes about an hour on 2 CPU cores. Trained weights of all 40 runs are in `models/`, so
`analysis/make_figures.py` and the evaluation can be re-run without retraining. Train a single agent:
`python -m robotnav.train --algo ddqn --seed 0 --steps 500000 --out models/my_run`.

## Repository layout
```
src/robotnav/   env.py  planners.py  nn.py  train.py  evaluate.py  stats.py  agents/{dqn,tabular}.py
experiments/    run_experiments.py        analysis/   aggregate.py  make_figures.py
tests/          environment, agents, gradient check, statistics
results/        results.csv (one row per run and condition), summary tables, learning curves
models/         trained weights    figures/   docs/   .github/workflows/ci.yml
```

## Limitations
* Random obstacle fields on a 4-connected grid with discrete actions: this is a controlled benchmark, not a physical robot
  or a continuous-control problem. Structured maps (rooms, corridors, mazes) are not covered.
* Agents see a 5x5 window; larger windows, recurrent policies or learned maps are natural next steps.
* One evaluation episode per test layout and 300 layouts per condition; the baselines have no seed-level variance.
* Only value-based methods are implemented (no PPO/SAC); everything is NumPy, which is slower than a PyTorch version
  but has no dependencies and makes every gradient explicit.
* Hyper-parameters were set a priori and only sanity-checked on validation layouts (see `docs/ITERATIONS.md`).

## Development notes
Parts of the code, tests and documentation were written with the help of an AI assistant (Claude, Anthropic). All
experiments in this repository were executed from the code it contains, and every table and figure is regenerated by the
scripts above.

## License and citation
MIT, see `LICENSE`. Citation metadata: `CITATION.cff`.
