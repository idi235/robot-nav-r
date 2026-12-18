import numpy as np
import pytest

from robotnav.env import GridNavEnv, bfs_distances, generate_layout, N_ACTIONS


@pytest.mark.parametrize("density", [0.0, 0.1, 0.2, 0.3, 0.35])
def test_layouts_are_solvable_and_valid(density):
    for seed in range(40):
        lay = generate_layout(16, density, seed)
        assert not lay.grid[lay.start] and not lay.grid[lay.goal]
        assert lay.start != lay.goal
        d = bfs_distances(lay.grid, lay.start)
        assert d[lay.goal] == lay.optimal_length > 0
        assert abs(lay.start[0] - lay.goal[0]) + abs(lay.start[1] - lay.goal[1]) >= 16


def test_layout_generation_is_deterministic_and_seed_dependent():
    a, b, c = generate_layout(16, 0.2, 7), generate_layout(16, 0.2, 7), generate_layout(16, 0.2, 8)
    assert (a.grid == b.grid).all() and a.start == b.start and a.goal == b.goal
    assert not (a.grid == c.grid).all()


def test_obstacle_density_is_respected():
    dens = [generate_layout(16, 0.2, s).grid.mean() for s in range(200)]
    assert abs(np.mean(dens) - 0.2) < 0.02
    assert np.mean([generate_layout(16, 0.2, s).grid.sum() for s in range(50)]) > 30  # far more than 7 obstacles


def test_observation_shape_and_range():
    env = GridNavEnv(seed=0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (env.obs_dim,) == (52,)
    assert obs.min() >= -1 and obs.max() <= 1
    centre = 2 * 5 + 2
    assert obs[centre] == 0.0  # the robot never stands on an obstacle


def test_collision_keeps_position_and_is_counted():
    env = GridNavEnv(density=0.0, seed=0)
    env.reset(options={"layout_seed": 3})
    y, x = env.pos
    action = 0 if y == 0 else (2 if x == 0 else None)
    if action is None:  # walk to the top border first
        while env.pos[0] > 0:
            env.step(0)
        action = 0
    before = env.pos
    _, _, _, _, info = env.step(action)
    assert info["collision"] and env.pos == before and info["collisions"] >= 1


def test_goal_terminates_and_gives_reward():
    env = GridNavEnv(density=0.0, seed=0)
    env.reset(options={"layout_seed": 5})
    from robotnav.planners import OraclePolicy

    pol = OraclePolicy()
    pol.bind(env)
    obs, total, done = env._observe(), 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(pol.act(obs))
        total += r
        done = term or trunc
    assert term and info["success"] and info["steps"] == info["optimal_length"]
    assert total > 0.5


def test_shaping_is_potential_based():
    """Sum of shaping terms along any trajectory telescopes to gamma^T*phi(s_T) - phi(s_0) (discounted)."""
    env = GridNavEnv(seed=0, gamma=1.0, step_penalty=0.0, collision_penalty=0.0, goal_reward=0.0)
    env.reset(options={"layout_seed": 11})
    phi0 = env._phi(env.pos)
    total, rng = 0.0, np.random.default_rng(0)
    for _ in range(30):
        _, r, term, trunc, _ = env.step(int(rng.integers(N_ACTIONS)))
        total += r
        if term or trunc:
            break
    assert total == pytest.approx(env._phi(env.pos) - phi0, abs=1e-6)


def test_time_limit_truncates():
    env = GridNavEnv(seed=0, max_steps=5)
    env.reset(options={"layout_seed": 1})
    for _ in range(5):
        _, _, term, trunc, _ = env.step(0)
    assert trunc or term


def test_slip_changes_the_executed_action():
    env = GridNavEnv(density=0.0, slip_prob=1.0, seed=0)
    env.reset(options={"layout_seed": 2})
    moved = set()
    for _ in range(200):
        env.reset(options={"layout_seed": 2})
        start = env.pos
        env.step(1)
        moved.add((env.pos[0] - start[0], env.pos[1] - start[1]))
    assert len(moved) > 2  # with slip=1 the commanded action is irrelevant
