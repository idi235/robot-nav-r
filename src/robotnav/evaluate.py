"""Evaluation protocol: fixed, disjoint layout sets and per-condition metrics.

Layout seed ranges (never overlapping):
    0 .. 1999         training pool (the agent only ever trains on these layouts)
    50000 .. 50099    validation layouts (curves / hyper-parameter pilot only)
    100000 .. 100299  held-out test layouts (reported)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .env import GridNavEnv

TRAIN_SEEDS = tuple(range(2000))
VAL_SEEDS = tuple(range(50_000, 50_100))
TEST_SEEDS = tuple(range(100_000, 100_300))


@dataclass(frozen=True)
class Condition:
    name: str
    size: int
    density: float
    slip: float
    seeds: tuple[int, ...]


def default_conditions(n_layouts: int = 300) -> list[Condition]:
    test = TEST_SEEDS[:n_layouts]
    conds = [
        Condition("train_layouts", 16, 0.20, 0.0, TRAIN_SEEDS[:n_layouts]),
        Condition("heldout", 16, 0.20, 0.0, test),
        Condition("density_0.10", 16, 0.10, 0.0, test),
        Condition("density_0.30", 16, 0.30, 0.0, test),
        Condition("density_0.35", 16, 0.35, 0.0, test),
        Condition("slip_0.1", 16, 0.20, 0.1, test),
        Condition("slip_0.2", 16, 0.20, 0.2, test),
        Condition("slip_0.3", 16, 0.20, 0.3, test),
        Condition("size_20", 20, 0.20, 0.0, test),
    ]
    return conds


def run_episode(env: GridNavEnv, act: Callable[[np.ndarray], int], layout_seed: int, record: bool = False) -> dict:
    obs, info = env.reset(options={"layout_seed": layout_seed})
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(act(obs))
        done = terminated or truncated
    steps, opt = info["steps"], info["optimal_length"]
    success = bool(info["success"])
    out = {"success": success, "steps": steps, "collisions": info["collisions"], "optimal_length": opt,
           "spl": (opt / max(opt, steps)) if success else 0.0}
    if record:
        out["trajectory"] = list(env.trajectory)
    return out


def evaluate_policy(act: Callable[[np.ndarray], int], cond: Condition, seed: int = 0, policy=None) -> dict:
    """Run one greedy episode per layout of ``cond`` and aggregate the metrics."""
    env = GridNavEnv(size=cond.size, density=cond.density, slip_prob=cond.slip, layout_seeds=cond.seeds, seed=seed)
    if policy is not None and hasattr(policy, "bind"):
        policy.bind(env)
    rows = [run_episode(env, act, s) for s in cond.seeds]
    succ = np.array([r["success"] for r in rows], dtype=float)
    return {
        "condition": cond.name,
        "n_episodes": len(rows),
        "success": float(succ.mean()),
        "spl": float(np.mean([r["spl"] for r in rows])),
        "collisions": float(np.mean([r["collisions"] for r in rows])),
        "steps_when_success": float(np.mean([r["steps"] for r in rows if r["success"]])) if succ.any() else float("nan"),
    }
