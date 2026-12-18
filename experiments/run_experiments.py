"""Train every agent for every seed, evaluate on every condition, and write one CSV row per run/condition.

    python experiments/run_experiments.py --seeds 10 --steps 500000 --workers 2
    python experiments/run_experiments.py --algos tabular_mem --steps 2000000 --merge   # cheap agent, larger budget

Outputs (all produced by real runs; nothing is hand-edited):
    models/<algo>_seed<k>.npz              trained weights / Q-table
    results/runs/<algo>_seed<k>_curve.csv  validation curve during training
    results/results.csv                    one row per (algo, seed, condition)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # allows running without `pip install -e .`

from robotnav.evaluate import default_conditions, evaluate_policy
from robotnav.planners import GreedyPolicy, OraclePolicy, RandomPolicy
from robotnav.train import TrainConfig, train


def run_one(task):
    algo, seed, steps = task
    t0 = time.time()
    agent, curve = train(TrainConfig(algo=algo, seed=seed, steps=steps))
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results" / "runs").mkdir(parents=True, exist_ok=True)
    agent.save(str(ROOT / "models" / f"{algo}_seed{seed}.npz"))
    curve.to_csv(ROOT / "results" / "runs" / f"{algo}_seed{seed}_curve.csv", index=False)
    rows = []
    for cond in default_conditions():
        res = evaluate_policy(agent.greedy, cond, seed=10_000 + seed)
        rows.append({"algo": algo, "seed": seed, "train_steps": steps, **res})
    # secondary analysis (not used for ranking): the same agent with small test-time exploration, as in the Atari protocol
    held = [c for c in default_conditions() if c.name == "heldout"][0]
    agent.rng = np.random.default_rng(777 + seed)  # exploration noise is seeded too
    res = evaluate_policy(lambda o: agent.act(o, 0.05), held, seed=10_000 + seed)
    res["condition"] = "heldout_eps0.05"
    rows.append({"algo": algo, "seed": seed, "train_steps": steps, **res})
    print(f"done {algo} seed {seed} in {time.time() - t0:.0f}s", flush=True)
    return rows


def run_baselines():
    rows = []
    for cond in default_conditions():
        for name, make in {"random": lambda: RandomPolicy(0), "greedy": lambda: GreedyPolicy(memory=False, seed=0),
                           "greedy+memory": lambda: GreedyPolicy(memory=True, seed=0),
                           "oracle": OraclePolicy}.items():
            pol = make()
            res = evaluate_policy(pol.act, cond, seed=0, policy=pol)
            rows.append({"algo": name, "seed": 0, "train_steps": 0, **res})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algos", nargs="+", default=["tabular", "dqn", "ddqn"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default=str(ROOT / "results" / "results.csv"))
    p.add_argument("--merge", action="store_true",
                   help="keep existing rows of other algorithms in --out and replace only the rows of --algos")
    a = p.parse_args()
    tasks = [(algo, s, a.steps) for s in range(a.seeds) for algo in a.algos]
    with Pool(a.workers) as pool:
        results = [row for rows in pool.imap_unordered(run_one, tasks) for row in rows]
    df = pd.DataFrame(results)
    if a.merge and Path(a.out).exists():
        old = pd.read_csv(a.out)
        df = pd.concat([old[~old["algo"].isin(a.algos)], df])
    else:
        df = pd.concat([df, pd.DataFrame(run_baselines())])
    df = df.sort_values(["algo", "seed", "condition"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
