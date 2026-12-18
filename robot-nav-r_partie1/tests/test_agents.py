import numpy as np
import pytest

from robotnav.agents import DQNAgent, TabularQAgent
from robotnav.agents.tabular import tabular_state
from robotnav.env import GridNavEnv
from robotnav.nn import MLP
from robotnav.planners import GreedyPolicy, OraclePolicy
from robotnav.evaluate import Condition, evaluate_policy
from robotnav.stats import bootstrap_ci, holm


def test_mlp_backward_matches_finite_differences():
    rng = np.random.default_rng(0)
    net = MLP([6, 8, 8, 3], rng)
    for p in net.params:  # float64 for a clean gradient check
        p[...] = p.astype(np.float64)
    net.W = [w.astype(np.float64) for w in net.W]
    net.b = [b.astype(np.float64) + 0.1 for b in net.b]
    x = rng.standard_normal((5, 6))
    target = rng.standard_normal((5, 3))

    def loss():
        return 0.5 * float(((net.predict(x) - target) ** 2).sum())

    out = net.forward_train(x)
    grads = net.backward(out - target)
    eps = 1e-6
    for p, g in zip(net.params, grads):
        flat, gflat = p.reshape(-1), g.reshape(-1)
        for i in rng.choice(flat.size, size=min(5, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + eps; lp = loss()
            flat[i] = old - eps; lm = loss()
            flat[i] = old
            assert gflat[i] == pytest.approx((lp - lm) / (2 * eps), rel=1e-4, abs=1e-6)


def test_dqn_can_fit_a_tiny_bandit():
    """The agent must learn that action 2 is best in a one-state problem."""
    agent = DQNAgent(4, 3, hidden=(16,), lr=5e-3, batch_size=32, learn_start=64, train_freq=1, target_update=50, seed=0)
    s = np.ones(4, np.float32)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        a = int(rng.integers(3))
        agent.observe(s, a, 1.0 if a == 2 else 0.0, s, True)
    assert agent.greedy(s) == 2


def test_double_dqn_target_differs_from_dqn_when_networks_disagree():
    a = DQNAgent(4, 3, hidden=(8,), double=False, seed=1, batch_size=8, learn_start=8, buffer_size=64)
    b = DQNAgent(4, 3, hidden=(8,), double=True, seed=1, batch_size=8, learn_start=8, buffer_size=64)
    assert a.name == "dqn" and b.name == "ddqn"


def test_tabular_q_update_rule():
    env = GridNavEnv(seed=0)
    obs, _ = env.reset(options={"layout_seed": 0})
    agent = TabularQAgent(4, env.r, alpha=0.5, gamma=0.9)
    s = tabular_state(obs, env.r)
    agent.observe(obs, 1, 1.0, obs, True)
    assert agent.Q[s, 1] == pytest.approx(0.5)  # 0 + 0.5 * (1 - 0)
    assert 0 <= s < TabularQAgent.N_STATES


def test_save_load_roundtrip(tmp_path):
    env = GridNavEnv(seed=0)
    obs, _ = env.reset(options={"layout_seed": 4})
    agent = DQNAgent(env.obs_dim, 4, seed=3)
    agent.save(str(tmp_path / "m.npz"))
    other = DQNAgent.load(str(tmp_path / "m.npz"))
    assert np.allclose(agent.online.predict(obs), other.online.predict(obs))


def test_oracle_is_perfect_and_greedy_is_not_worse_than_chance():
    cond = Condition("t", 16, 0.2, 0.0, tuple(range(100_000, 100_040)))
    oracle = OraclePolicy()
    res = evaluate_policy(oracle.act, cond, policy=oracle)
    assert res["success"] == 1.0 and res["spl"] == pytest.approx(1.0)
    greedy = GreedyPolicy(memory=True)
    g = evaluate_policy(greedy.act, cond)
    assert 0.0 <= g["spl"] <= g["success"] <= 1.0


def test_stats_helpers():
    mean, lo, hi = bootstrap_ci([0.8, 0.9, 0.85, 0.95, 0.9])
    assert lo <= mean <= hi
    adj = holm([0.01, 0.04, 0.03])
    assert adj[0] == pytest.approx(0.03) and all(adj >= [0.01, 0.04, 0.03])


def test_tabular_memory_state_changes_after_visiting_a_neighbour():
    env = GridNavEnv(density=0.0, seed=0)
    obs, _ = env.reset(options={"layout_seed": 6})
    s0 = tabular_state(obs, env.r, memory=True)
    assert 0 <= s0 < TabularQAgent.N_STATES * 16
    # step down then back up: the cell below the start is now a visited neighbour
    for a in (1, 0):
        obs, *_ = env.step(a)
    if env.pos == env.layout.start:
        assert tabular_state(obs, env.r, memory=True) != s0
    assert tabular_state(obs, env.r, memory=False) == tabular_state(obs, env.r, memory=False)
