"""Produce all figures from the stored results and trained models (no numbers are typed by hand)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robotnav.agents import DQNAgent, TabularQAgent  # noqa: E402
from robotnav.env import GridNavEnv, bfs_distances  # noqa: E402
from robotnav.evaluate import TEST_SEEDS, VAL_SEEDS, Condition, evaluate_policy, run_episode  # noqa: E402
from robotnav.planners import GreedyPolicy  # noqa: E402
from robotnav.stats import bootstrap_ci  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
# Okabe-Ito colour-blind-safe palette
COL = {"tabular": "#E69F00", "tabular_mem": "#6A3D9A", "dqn": "#0072B2", "ddqn": "#D55E00", "greedy": "#999999", "greedy+memory": "#009E73",
       "random": "#CC79A7", "oracle": "#000000"}
LABEL = {"tabular": "Tabular Q (reactive)", "tabular_mem": "Tabular Q + visit memory", "dqn": "DQN", "ddqn": "Double DQN", "greedy": "Greedy (reactive)",
         "greedy+memory": "Greedy + memory", "random": "Random", "oracle": "Oracle (full map)"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120,
                     "axes.grid": True, "grid.alpha": 0.25})


def learning_curves():
    runs = sorted((ROOT / "results" / "runs").glob("*_curve.csv"))
    frames = []
    for f in runs:
        algo, seed = f.stem.replace("_curve", "").rsplit("_seed", 1)
        d = pd.read_csv(f)
        d["algo"], d["seed"] = algo, int(seed)
        frames.append(d)
    cur = pd.concat(frames)
    val = Condition("val", 16, 0.20, 0.0, VAL_SEEDS)
    base = {k: evaluate_policy(p.act, val) for k, p in
            {"greedy": GreedyPolicy(memory=False), "greedy+memory": GreedyPolicy(memory=True)}.items()}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, (metric, title) in zip(axes, (("val_success", "Success rate"), ("val_spl", "SPL"))):
        for algo in ("tabular", "tabular_mem", "dqn", "ddqn"):
            g = cur[cur.algo == algo]
            if g.empty:
                continue
            steps = sorted(g.step.unique())
            stats = [bootstrap_ci(g[g.step == s][metric].values, n_boot=2000, seed=3) for s in steps]
            m, lo, hi = (np.array(x) for x in zip(*stats))
            ax.plot(steps, m, color=COL[algo], label=f"{LABEL[algo]} ({int(max(steps)/1000)}k steps, n={g.seed.nunique()})")
            ax.fill_between(steps, lo, hi, color=COL[algo], alpha=0.2)
        key = "success" if metric == "val_success" else "spl"
        for name, res in base.items():
            ax.axhline(res[key], color=COL[name], ls="--", lw=1.2, label=LABEL[name])
        ax.set_xlabel("Training steps")
        ax.set_ylabel(title + " (validation layouts)")
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=8)
    fig.suptitle("Learning curves on 100 validation layouts (16x16, 20% obstacles); band = 95% bootstrap CI over seeds",
                 fontsize=10)
    fig.savefig(FIG / "learning_curves.png", dpi=200)
    plt.close(fig)


def sweeps():
    df = pd.read_csv(ROOT / "results" / "results.csv")
    panels = [("Obstacle density (16x16)", ["density_0.10", "heldout", "density_0.30", "density_0.35"],
               ["10%", "20%\n(training density)", "30%", "35%"]),
              ("Actuator slip probability", ["heldout", "slip_0.1", "slip_0.2", "slip_0.3"], ["0", "0.1", "0.2", "0.3"]),
              ("Map size (20% obstacles)", ["heldout", "size_20"], ["16x16\n(training size)", "20x20"])]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharey="row", layout="constrained")
    for r, (metric, ylab) in enumerate((("success", "Success rate"), ("spl", "SPL"))):
        for c, (title, conds, labels) in enumerate(panels):
            ax = axes[r, c]
            x = np.arange(len(conds))
            for algo in ("tabular", "tabular_mem", "dqn", "ddqn"):
                st = [bootstrap_ci(df[(df.algo == algo) & (df.condition == k)][metric].values, seed=4) for k in conds]
                m, lo, hi = (np.array(v) for v in zip(*st))
                ax.errorbar(x + {"tabular": -0.09, "tabular_mem": -0.03, "dqn": 0.03, "ddqn": 0.09}[algo], m, yerr=[m - lo, hi - m],
                            color=COL[algo], marker="o", capsize=3, label=LABEL[algo])
            for algo in ("greedy", "greedy+memory", "oracle"):
                v = [df[(df.algo == algo) & (df.condition == k)][metric].iloc[0] for k in conds]
                ax.plot(x, v, color=COL[algo], ls="--", marker="s", ms=4, lw=1.1, label=LABEL[algo])
            ax.set_xticks(x, labels)
            ax.set_ylim(0, 1.03)
            if r == 0:
                ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(ylab)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=8)
    fig.suptitle("Generalisation of agents trained at 16x16 / 20% obstacles / no slip  (300 held-out layouts per point; "
                 "bars = 95% bootstrap CI over training seeds)", fontsize=9.5)
    fig.savefig(FIG / "generalisation.png", dpi=200)
    plt.close(fig)


def draw_layout(ax, lay, traj, opt_path, title, color):
    n = lay.size
    ax.imshow(lay.grid, cmap="Greys", vmin=0, vmax=1.6, origin="upper")
    if opt_path:
        py, px = zip(*opt_path)
        ax.plot(px, py, color="#56B4E9", lw=4, alpha=0.55, label="optimal path")
    ty, tx = zip(*traj)
    ax.plot(tx, ty, color=color, lw=1.8, marker=".", ms=4, label="agent")
    ax.scatter([lay.start[1]], [lay.start[0]], c="#009E73", s=70, zorder=5, edgecolors="k", label="start")
    ax.scatter([lay.goal[1]], [lay.goal[0]], c="#F0E442", marker="*", s=170, zorder=5, edgecolors="k", label="goal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(title, fontsize=8.5)


def optimal_path(lay):
    dist = bfs_distances(lay.grid, lay.goal)
    pos, path = lay.start, [lay.start]
    while pos != lay.goal:
        y, x = pos
        nbrs = [(y + dy, x + dx) for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= y + dy < lay.size and 0 <= x + dx < lay.size and dist[y + dy, x + dx] >= 0]
        pos = min(nbrs, key=lambda q: dist[q])
        path.append(pos)
    return path


def rollouts(algo="ddqn", seed=0, n=3):
    agent = DQNAgent.load(str(ROOT / "models" / f"{algo}_seed{seed}.npz"), double=(algo == "ddqn"))
    env = GridNavEnv(size=16, density=0.20, layout_seeds=TEST_SEEDS, seed=0)
    first, fails = [], []
    for s in TEST_SEEDS:  # fixed order, selection rule independent of the outcome for the top row
        res = run_episode(env, agent.greedy, s, record=True)
        lay = env.layout
        item = (lay, res)
        if len(first) < n:
            first.append(item)
        if not res["success"] and len(fails) < n:
            fails.append(item)
        if len(first) >= n and len(fails) >= n:
            break
    rows = [("first %d held-out layouts" % n, first), ("first %d held-out layouts where the agent fails" % n, fails)]
    rows = [r for r in rows if r[1]]
    fig, axes = plt.subplots(len(rows), n, figsize=(3.6 * n, 4.2 * len(rows)), squeeze=False, layout="constrained")
    for r, (name, items) in enumerate(rows):
        for c in range(n):
            ax = axes[r, c]
            if c >= len(items):
                ax.axis("off")
                continue
            lay, res = items[c]
            ok = res["success"]
            draw_layout(ax, lay, res["trajectory"], optimal_path(lay),
                        f"layout {lay.seed}: {'reached goal' if ok else 'timeout'}\n{res['steps']} steps "
                        f"(optimal {lay.optimal_length}), {res['collisions']} collisions", COL[algo])
        axes[r, 0].set_ylabel(name, fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=8)
    fig.suptitle(f"Real greedy rollouts of {LABEL[algo]} (seed {seed}) on held-out layouts, 16x16, 20% obstacles",
                 fontsize=10)
    fig.savefig(FIG / "rollouts.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    learning_curves()
    sweeps()
    rollouts()
    print("figures written to", FIG)
