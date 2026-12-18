"""Training loop shared by tabular Q-learning, DQN and Double DQN."""
from __future__ import annotations

import argparse
import time
from collections import deque
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

from .agents import DQNAgent, TabularQAgent
from .env import GridNavEnv
from .evaluate import VAL_SEEDS, Condition, evaluate_policy

DEFAULT_HP = {
    "tabular": dict(alpha=0.1, gamma=0.98),
    "tabular_mem": dict(alpha=0.1, gamma=0.98),
    "dqn": dict(lr=5e-4, gamma=0.98, batch_size=64, target_update=1000, hidden=(128, 128), train_freq=2),
    "ddqn": dict(lr=5e-4, gamma=0.98, batch_size=64, target_update=1000, hidden=(128, 128), train_freq=2),
}


@dataclass
class TrainConfig:
    algo: str = "ddqn"
    seed: int = 0
    steps: int = 300_000
    size: int = 16
    density: float = 0.20
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_frac: float = 0.3
    eval_every: int = 20_000
    n_train_layouts: int = 2000
    hp: dict = field(default_factory=dict)
    env_kwargs: dict = field(default_factory=dict)  # e.g. step_penalty, collision_penalty


def make_agent(algo: str, env: GridNavEnv, seed: int, hp: dict):
    params = {**DEFAULT_HP[algo], **hp}
    if algo in ("tabular", "tabular_mem"):
        return TabularQAgent(env.n_actions, env.r, alpha=params["alpha"], gamma=params["gamma"], seed=seed,
                             memory=(algo == "tabular_mem"))
    if algo in ("dqn", "ddqn"):
        return DQNAgent(env.obs_dim, env.n_actions, double=(algo == "ddqn"), seed=seed, **params)
    raise ValueError(f"unknown algorithm {algo!r}")


def train(cfg: TrainConfig, verbose: bool = False):
    """Train one agent; returns ``(agent, curve)`` where ``curve`` is a DataFrame of validation metrics."""
    env = GridNavEnv(size=cfg.size, density=cfg.density, layout_seeds=range(cfg.n_train_layouts),
                     gamma=cfg.hp.get("gamma", DEFAULT_HP[cfg.algo]["gamma"]), seed=cfg.seed * 1000 + 1,
                     **cfg.env_kwargs)
    agent = make_agent(cfg.algo, env, cfg.seed, cfg.hp)
    val = Condition("val", cfg.size, cfg.density, 0.0, VAL_SEEDS)
    returns, recent_success = deque(maxlen=100), deque(maxlen=100)
    curve = []
    obs, _ = env.reset()
    ep_ret, t0 = 0.0, time.time()
    for step in range(1, cfg.steps + 1):
        eps = max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * step / (cfg.eps_frac * cfg.steps))
        a = agent.act(obs, eps)
        obs2, r, terminated, truncated, info = env.step(a)
        agent.observe(obs, a, r, obs2, terminated)
        ep_ret += r
        obs = obs2
        if terminated or truncated:
            returns.append(ep_ret)
            recent_success.append(float(terminated))
            obs, _ = env.reset()
            ep_ret = 0.0
        if step % cfg.eval_every == 0 or step == cfg.steps:
            res = evaluate_policy(agent.greedy, val, seed=12345)
            curve.append({"step": step, "val_success": res["success"], "val_spl": res["spl"],
                          "train_return": float(np.mean(returns)) if returns else float("nan"),
                          "train_success": float(np.mean(recent_success)) if recent_success else float("nan"),
                          "epsilon": eps, "seconds": time.time() - t0})
            if verbose:
                c = curve[-1]
                print(f"[{cfg.algo} s{cfg.seed}] step {step:>7} val_success {c['val_success']:.3f} "
                      f"spl {c['val_spl']:.3f} train_succ {c['train_success']:.3f} eps {eps:.2f} ({c['seconds']:.0f}s)",
                      flush=True)
    return agent, pd.DataFrame(curve)


def main() -> None:
    p = argparse.ArgumentParser(description="Train one agent and save the model and learning curve.")
    p.add_argument("--algo", choices=list(DEFAULT_HP), default="ddqn")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300_000)
    p.add_argument("--out", default="models/run")
    a = p.parse_args()
    cfg = TrainConfig(algo=a.algo, seed=a.seed, steps=a.steps)
    agent, curve = train(cfg, verbose=True)
    agent.save(a.out + ".npz")
    curve.to_csv(a.out + "_curve.csv", index=False)


if __name__ == "__main__":
    main()
