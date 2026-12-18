"""Procedurally generated grid-navigation environment.

The API follows the Gymnasium convention (``reset`` -> ``(obs, info)``,
``step`` -> ``(obs, reward, terminated, truncated, info)``) but depends on NumPy only.

The robot moves on an ``size x size`` grid with randomly placed obstacles.  It does *not*
see the map: it observes a local ``(2r+1) x (2r+1)`` occupancy window (like a short-range
range sensor), a local trace of where it has already been, and the relative goal position.
Every layout (obstacles, start, goal) is generated from an integer seed and is guaranteed to
be solvable, so that train / validation / test layouts can be kept strictly disjoint.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

# Actions are (dy, dx) displacements: up, down, left, right.
ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_NAMES = ("up", "down", "left", "right")
N_ACTIONS = len(ACTIONS)

# Fixed normalisation constant for the goal vector, so that a policy trained on one map size
# can still be executed on a (slightly) larger map.
GOAL_NORM = 20.0
VISIT_CAP = 3


def bfs_distances(grid: np.ndarray, source: tuple[int, int]) -> np.ndarray:
    """Shortest 4-connected path length from ``source`` to every free cell (-1 if unreachable)."""
    n = grid.shape[0]
    free = (~grid).tolist()
    dist = [[-1] * n for _ in range(n)]
    dist[source[0]][source[1]] = 0
    queue = deque([source])
    while queue:
        y, x = queue.popleft()
        d = dist[y][x] + 1
        for dy, dx in ACTIONS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < n and 0 <= nx < n and free[ny][nx] and dist[ny][nx] < 0:
                dist[ny][nx] = d
                queue.append((ny, nx))
    return np.asarray(dist, dtype=np.int32)


@dataclass(frozen=True)
class Layout:
    """A solvable navigation task: obstacles, start, goal and the optimal path length."""

    size: int
    grid: np.ndarray  # bool (size, size); True = obstacle
    start: tuple[int, int]  # (y, x)
    goal: tuple[int, int]
    optimal_length: int
    seed: int
    density: float


def generate_layout(size: int, density: float, seed: int, min_goal_distance: Optional[int] = None,
                    max_tries: int = 5000) -> Layout:
    """Sample a random solvable layout.  Deterministic in ``(size, density, seed)``."""
    if not 0.0 <= density < 0.6:
        raise ValueError("density must be in [0, 0.6)")
    rng = np.random.default_rng(np.random.SeedSequence([size, int(round(density * 1000)), int(seed)]))
    min_d = size if min_goal_distance is None else min_goal_distance
    for _ in range(max_tries):
        grid = rng.random((size, size)) < density
        free = np.argwhere(~grid)
        if len(free) < 2:
            continue
        i, j = rng.choice(len(free), size=2, replace=False)
        start, goal = (int(free[i][0]), int(free[i][1])), (int(free[j][0]), int(free[j][1]))
        if abs(start[0] - goal[0]) + abs(start[1] - goal[1]) < min_d:
            continue
        dist = bfs_distances(grid, start)
        if dist[goal] < 0:
            continue
        grid.setflags(write=False)
        return Layout(size, grid, start, goal, int(dist[goal]), int(seed), float(density))
    raise RuntimeError(f"could not generate a layout (size={size}, density={density}, seed={seed})")


class GridNavEnv:
    """Local-sensing grid navigation with optional actuator slip.

    Parameters
    ----------
    size, density : map size and obstacle density (fraction of blocked cells).
    slip_prob : probability that the executed action is replaced by a uniformly random one
        (a simple model of an actuator fault / wheel slip).
    sensor_radius : the robot observes a (2r+1)x(2r+1) window around itself.
    layout_seeds : pool of layout seeds sampled at ``reset`` (unless ``layout_seed`` is given).
    max_steps : time limit (default ``6 * size``).
    Rewards: ``+goal_reward`` at the goal, ``-step_penalty`` per step, ``-collision_penalty`` when
    bumping into an obstacle or the border, plus potential-based shaping
    ``shaping * (gamma * phi(s') - phi(s))`` with ``phi(s) = -manhattan(s, goal) / size``
    (Ng et al., 1999), which leaves the optimal policy unchanged.
    """

    def __init__(self, size: int = 16, density: float = 0.2, slip_prob: float = 0.0,
                 sensor_radius: int = 2, max_steps: Optional[int] = None,
                 layout_seeds: Sequence[int] = tuple(range(2000)), gamma: float = 0.98,
                 goal_reward: float = 1.0, step_penalty: float = 0.01,
                 collision_penalty: float = 0.05, shaping: float = 1.0, seed: int = 0):
        self.size, self.density, self.slip_prob = size, density, slip_prob
        self.r = sensor_radius
        self.window = 2 * sensor_radius + 1
        self.max_steps = max_steps if max_steps is not None else 6 * size
        self.layout_seeds = list(layout_seeds)
        self.gamma, self.goal_reward = gamma, goal_reward
        self.step_penalty, self.collision_penalty, self.shaping = step_penalty, collision_penalty, shaping
        self.rng = np.random.default_rng(seed)
        self._cache: dict[int, Layout] = {}
        self.layout: Optional[Layout] = None
        self.n_actions = N_ACTIONS

    # ------------------------------------------------------------------ properties
    @property
    def obs_dim(self) -> int:
        return 2 * self.window * self.window + 2

    # ------------------------------------------------------------------ API
    def get_layout(self, layout_seed: int) -> Layout:
        lay = self._cache.get(layout_seed)
        if lay is None:
            lay = generate_layout(self.size, self.density, layout_seed)
            self._cache[layout_seed] = lay
        return lay

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        layout_seed = (options or {}).get("layout_seed")
        if layout_seed is None:
            layout_seed = int(self.rng.choice(self.layout_seeds))
        self.layout = self.get_layout(int(layout_seed))
        n, r = self.size, self.r
        self._occ = np.ones((n + 2 * r, n + 2 * r), dtype=np.float32)  # border counts as obstacle
        self._occ[r:r + n, r:r + n] = self.layout.grid
        self._vis = np.zeros((n + 2 * r, n + 2 * r), dtype=np.float32)
        self.pos = self.layout.start
        self._vis[self.pos[0] + r, self.pos[1] + r] += 1
        self.t = 0
        self.collisions = 0
        self.trajectory = [self.pos]
        info = {"layout_seed": self.layout.seed, "optimal_length": self.layout.optimal_length}
        return self._observe(), info

    def step(self, action: int):
        assert self.layout is not None, "call reset() first"
        n, r = self.size, self.r
        if self.slip_prob > 0.0 and self.rng.random() < self.slip_prob:
            action = int(self.rng.integers(N_ACTIONS))
        dy, dx = ACTIONS[action]
        y, x = self.pos
        ny, nx = y + dy, x + dx
        collision = not (0 <= ny < n and 0 <= nx < n) or bool(self.layout.grid[ny, nx])
        old_phi = self._phi(self.pos)
        if not collision:
            self.pos = (ny, nx)
        else:
            self.collisions += 1
        self._vis[self.pos[0] + r, self.pos[1] + r] += 1
        self.t += 1
        terminated = self.pos == self.layout.goal
        truncated = (not terminated) and self.t >= self.max_steps
        reward = -self.step_penalty - (self.collision_penalty if collision else 0.0)
        reward += self.shaping * (self.gamma * self._phi(self.pos) - old_phi)
        if terminated:
            reward += self.goal_reward
        self.trajectory.append(self.pos)
        info = {"collision": collision, "success": terminated, "steps": self.t, "collisions": self.collisions,
                "optimal_length": self.layout.optimal_length}
        return self._observe(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ helpers
    def _phi(self, pos: tuple[int, int]) -> float:
        g = self.layout.goal
        return -(abs(pos[0] - g[0]) + abs(pos[1] - g[1])) / self.size

    def _observe(self) -> np.ndarray:
        y, x = self.pos
        w = self.window
        occ = self._occ[y:y + w, x:x + w]
        vis = np.minimum(self._vis[y:y + w, x:x + w], VISIT_CAP) * (1.0 / VISIT_CAP)
        g = self.layout.goal
        goal_vec = np.clip(np.array([(g[0] - y) / GOAL_NORM, (g[1] - x) / GOAL_NORM], dtype=np.float32), -1, 1)
        return np.concatenate([occ.ravel(), vis.ravel(), goal_vec]).astype(np.float32)
