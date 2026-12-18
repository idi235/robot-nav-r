"""Minimal fully connected network and Adam optimiser in NumPy (manual back-propagation)."""
from __future__ import annotations

import numpy as np


class MLP:
    def __init__(self, sizes: list[int], rng: np.random.Generator):
        self.sizes = list(sizes)
        self.W = [(rng.standard_normal((i, o)) * np.sqrt(2.0 / i)).astype(np.float32)
                  for i, o in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(o, dtype=np.float32) for o in sizes[1:]]
        self._inputs: list[np.ndarray] = []
        self._pre: list[np.ndarray] = []

    @property
    def params(self) -> list[np.ndarray]:
        return self.W + self.b

    def predict(self, x: np.ndarray) -> np.ndarray:
        h = x
        last = len(self.W) - 1
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if k < last:
                h = np.maximum(h, 0.0)
        return h

    def forward_train(self, x: np.ndarray) -> np.ndarray:
        self._inputs, self._pre = [], []
        h = x
        last = len(self.W) - 1
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            self._inputs.append(h)
            z = h @ W + b
            self._pre.append(z)
            h = np.maximum(z, 0.0) if k < last else z
        return h

    def backward(self, dout: np.ndarray) -> list[np.ndarray]:
        """Gradients [dW_0..dW_L, db_0..db_L] of a scalar loss given d loss / d output."""
        dW, db = [], []
        g = dout
        for k in range(len(self.W) - 1, -1, -1):
            dW.append(self._inputs[k].T @ g)
            db.append(g.sum(axis=0))
            if k > 0:
                g = (g @ self.W[k].T) * (self._pre[k - 1] > 0)
        dW.reverse()
        db.reverse()
        return dW + db

    def copy_from(self, other: "MLP") -> None:
        for p, q in zip(self.params, other.params):
            p[...] = q


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 5e-4, betas=(0.9, 0.999), eps: float = 1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps = params, lr, betas[0], betas[1], eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)
