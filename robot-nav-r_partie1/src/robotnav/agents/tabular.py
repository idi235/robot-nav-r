"""Tabular Q-learning on a compact, hand-designed local state."""
from __future__ import annotations

import numpy as np

from ..env import GOAL_NORM


def tabular_state(obs: np.ndarray, radius: int, memory: bool = False) -> int:
    """State = occupancy of the 3x3 neighbourhood (9 bits) x sign(dy) x sign(dx) of the goal direction.

    ``memory=False``: 4608 states, no memory of past positions, i.e. a purely reactive agent.
    ``memory=True``: additionally 4 bits telling which of the 4 neighbouring cells were already visited in
    the current episode (73 728 states), the tabular counterpart of the visit trace seen by the DQN.
    """
    w = 2 * radius + 1
    occ = obs[: w * w].reshape(w, w)[radius - 1: radius + 2, radius - 1: radius + 2]
    bits = int(sum(1 << k for k, v in enumerate(occ.ravel()) if v > 0.5))
    gy, gx = np.rint(obs[-2:] * GOAL_NORM)
    idx = bits * 9 + (int(np.sign(gy)) + 1) * 3 + (int(np.sign(gx)) + 1)
    if memory:
        vis = obs[w * w: 2 * w * w].reshape(w, w)
        c = radius
        seen = (vis[c - 1, c] > 0, vis[c + 1, c] > 0, vis[c, c - 1] > 0, vis[c, c + 1] > 0)
        idx = idx * 16 + sum(1 << k for k, v in enumerate(seen) if v)
    return idx


class TabularQAgent:
    N_STATES = 512 * 9

    def __init__(self, n_actions: int, radius: int = 2, alpha: float = 0.1, gamma: float = 0.98, seed: int = 0,
                 memory: bool = False):
        self.memory = memory
        n_states = self.N_STATES * (16 if memory else 1)
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)
        self.n_actions, self.r, self.alpha, self.gamma = n_actions, radius, alpha, gamma
        self.rng = np.random.default_rng(seed)
        self.name = "tabular_mem" if memory else "tabular"
        self.steps = 0

    def act(self, obs: np.ndarray, eps: float = 0.0) -> int:
        if eps > 0.0 and self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        q = self.Q[tabular_state(obs, self.r, self.memory)]
        best = np.flatnonzero(q >= q.max() - 1e-12)
        return int(self.rng.choice(best))  # random tie-breaking

    def greedy(self, obs: np.ndarray) -> int:
        return self.act(obs, 0.0)

    def observe(self, s, a, r, s2, terminated: bool):
        i, j = tabular_state(s, self.r, self.memory), tabular_state(s2, self.r, self.memory)
        target = r + (0.0 if terminated else self.gamma * self.Q[j].max())
        self.Q[i, a] += self.alpha * (target - self.Q[i, a])
        self.steps += 1

    def save(self, path: str) -> None:
        np.savez_compressed(path, Q=self.Q.astype(np.float32))

    @staticmethod
    def load(path: str, n_actions: int = 4, radius: int = 2, memory: bool = False) -> "TabularQAgent":
        agent = TabularQAgent(n_actions, radius, memory=memory)
        agent.Q[...] = np.load(path)["Q"]
        return agent
