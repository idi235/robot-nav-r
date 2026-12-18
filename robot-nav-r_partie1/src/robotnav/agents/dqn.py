"""DQN and Double DQN (NumPy implementation)."""
from __future__ import annotations

import numpy as np

from ..nn import MLP, Adam


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        self.cap, self.n, self.i = capacity, 0, 0
        self.s = np.zeros((capacity, obs_dim), np.float32)
        self.s2 = np.zeros((capacity, obs_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.d = np.zeros(capacity, np.float32)

    def add(self, s, a, r, s2, d) -> None:
        i = self.i
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, d
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch: int, rng: np.random.Generator):
        idx = rng.integers(0, self.n, batch)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]

    def __len__(self) -> int:
        return self.n


class DQNAgent:
    """Value-based agent.  ``double=True`` selects the next action with the online network and
    evaluates it with the target network (van Hasselt et al., 2016)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden=(128, 128), lr: float = 5e-4, gamma: float = 0.98,
                 batch_size: int = 64, buffer_size: int = 100_000, target_update: int = 1000, double: bool = False,
                 grad_clip: float = 10.0, learn_start: int = 2000, train_freq: int = 2, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        sizes = [obs_dim, *hidden, n_actions]
        self.online, self.target = MLP(sizes, self.rng), MLP(sizes, self.rng)
        self.target.copy_from(self.online)
        self.opt = Adam(self.online.params, lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim)
        self.n_actions, self.gamma, self.batch = n_actions, gamma, batch_size
        self.target_update, self.double, self.grad_clip = target_update, double, grad_clip
        self.learn_start, self.train_freq = learn_start, train_freq
        self.updates, self.steps = 0, 0
        self.name = "ddqn" if double else "dqn"

    # -- acting
    def act(self, obs: np.ndarray, eps: float = 0.0) -> int:
        if eps > 0.0 and self.rng.random() < eps:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.online.predict(obs)))

    def greedy(self, obs: np.ndarray) -> int:
        return self.act(obs, 0.0)

    # -- learning
    def observe(self, s, a, r, s2, terminated: bool) -> float | None:
        self.buffer.add(s, a, r, s2, float(terminated))
        self.steps += 1
        if len(self.buffer) >= self.learn_start and self.steps % self.train_freq == 0:
            return self.update()
        return None

    def update(self) -> float:
        s, a, r, s2, d = self.buffer.sample(self.batch, self.rng)
        idx = np.arange(self.batch)
        q_next_t = self.target.predict(s2)
        if self.double:
            a2 = np.argmax(self.online.predict(s2), axis=1)
            q_next = q_next_t[idx, a2]
        else:
            q_next = q_next_t.max(axis=1)
        y = r + self.gamma * (1.0 - d) * q_next
        q = self.online.forward_train(s)
        td = q[idx, a] - y
        dout = np.zeros_like(q)
        dout[idx, a] = np.clip(td, -1.0, 1.0) / self.batch  # Huber loss (delta = 1)
        grads = self.online.backward(dout)
        norm = float(np.sqrt(sum(float((g * g).sum()) for g in grads)))
        if norm > self.grad_clip:
            scale = self.grad_clip / (norm + 1e-12)
            grads = [g * scale for g in grads]
        self.opt.step(grads)
        self.updates += 1
        if self.updates % self.target_update == 0:
            self.target.copy_from(self.online)
        return float(np.mean(np.where(np.abs(td) <= 1, 0.5 * td * td, np.abs(td) - 0.5)))

    # -- persistence
    def save(self, path: str) -> None:
        arrays = {f"W{i}": w for i, w in enumerate(self.online.W)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.online.b)})
        np.savez_compressed(path, sizes=np.array(self.online.sizes), **arrays)

    @staticmethod
    def load(path: str, double: bool = False) -> "DQNAgent":
        z = np.load(path)
        sizes = z["sizes"].tolist()
        agent = DQNAgent(sizes[0], sizes[-1], hidden=tuple(sizes[1:-1]), double=double, buffer_size=1)
        for i in range(len(agent.online.W)):
            agent.online.W[i][...] = z[f"W{i}"]
            agent.online.b[i][...] = z[f"b{i}"]
        agent.target.copy_from(agent.online)
        return agent
