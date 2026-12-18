"""Reference policies: random, reactive greedy heuristics and the full-map oracle.

All reactive baselines see exactly what the learned agents see (the observation vector), so the
comparison is fair.  The oracle is the only policy with access to the full map; it provides the
upper bound (success = 100 %, SPL = 1) and the optimal path length used by the SPL metric.
"""
from __future__ import annotations

import numpy as np

from .env import ACTIONS, GOAL_NORM, N_ACTIONS, VISIT_CAP


def _decode(obs: np.ndarray, radius: int):
    w = 2 * radius + 1
    occ = obs[: w * w].reshape(w, w)
    vis = obs[w * w: 2 * w * w].reshape(w, w) * VISIT_CAP
    gy, gx = np.rint(obs[-2:] * GOAL_NORM).astype(int)
    return occ, vis, gy, gx


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        return int(self.rng.integers(N_ACTIONS))


class GreedyPolicy:
    """Step to the free neighbour that most reduces the Manhattan distance to the goal.

    With ``memory=True`` cells visited before are penalised, which lets the heuristic escape
    simple dead ends; without it the policy is purely reactive and can loop forever.
    """

    def __init__(self, radius: int = 2, memory: bool = False, seed: int = 0):
        self.r, self.memory = radius, memory
        self.name = "greedy+memory" if memory else "greedy"
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> int:
        occ, vis, gy, gx = _decode(obs, self.r)
        best, best_score = [], np.inf
        for a, (dy, dx) in enumerate(ACTIONS):
            if occ[self.r + dy, self.r + dx] > 0.5:
                continue
            score = abs(gy - dy) + abs(gx - dx)
            if self.memory:
                score += 1.5 * vis[self.r + dy, self.r + dx]
            if score < best_score - 1e-9:
                best, best_score = [a], score
            elif abs(score - best_score) <= 1e-9:
                best.append(a)
        if not best:  # fully enclosed (cannot happen on solvable layouts)
            return int(self.rng.integers(N_ACTIONS))
        return int(self.rng.choice(best))


class OraclePolicy:
    """Follows a shortest path computed on the full map (privileged information)."""

    name = "oracle (full map)"

    def __init__(self):
        self.env = None

    def bind(self, env):
        self.env = env

    def act(self, obs: np.ndarray) -> int:
        from .env import bfs_distances

        lay = self.env.layout
        dist = bfs_distances(lay.grid, lay.goal)
        y, x = self.env.pos
        best, best_d = 0, 10 ** 9
        for a, (dy, dx) in enumerate(ACTIONS):
            ny, nx = y + dy, x + dx
            if 0 <= ny < lay.size and 0 <= nx < lay.size and dist[ny, nx] >= 0 and dist[ny, nx] < best_d:
                best, best_d = a, int(dist[ny, nx])
        return best
