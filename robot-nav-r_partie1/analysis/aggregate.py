"""Aggregate results.csv into summary tables with bootstrap CIs and hypothesis tests.

The unit of replication is the independent training run (seed), not the evaluation episode.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from robotnav.stats import bootstrap_ci, holm, mann_whitney  # noqa: E402

LEARNED = ["tabular", "tabular_mem", "dqn", "ddqn"]
BASELINES = ["random", "greedy", "greedy+memory", "oracle"]
METRICS = ["success", "spl", "collisions"]


def main(results=ROOT / "results" / "results.csv"):
    df = pd.read_csv(results)
    rows = []
    for (algo, cond), g in df.groupby(["algo", "condition"]):
        for m in METRICS:
            if algo in LEARNED:
                mean, lo, hi = bootstrap_ci(g[m].values, seed=1)
            else:
                mean = lo = hi = float(g[m].iloc[0])
            rows.append({"algo": algo, "condition": cond, "metric": m, "mean": mean, "ci_low": lo, "ci_high": hi,
                         "n_runs": len(g) if algo in LEARNED else 1})
    summary = pd.DataFrame(rows)
    summary.to_csv(ROOT / "results" / "summary.csv", index=False)

    # pairwise Mann-Whitney on per-seed success, Holm-corrected over all (pair, condition) tests
    tests = []
    for cond in df["condition"].unique():
        for a, b in itertools.combinations(LEARNED, 2):
            x = df[(df.algo == a) & (df.condition == cond)]["success"].values
            y = df[(df.algo == b) & (df.condition == cond)]["success"].values
            u, p = mann_whitney(x, y)
            tests.append({"condition": cond, "A": a, "B": b, "mean_A": x.mean(), "mean_B": y.mean(), "U": u, "p": p})
    tdf = pd.DataFrame(tests)
    tdf["p_holm"] = holm(tdf["p"].values)
    tdf.to_csv(ROOT / "results" / "stats_pairwise.csv", index=False)

    # generalisation gap: same agents on training layouts vs held-out layouts (paired by seed)
    gaps = []
    for algo in LEARNED:
        a = df[(df.algo == algo) & (df.condition == "train_layouts")].sort_values("seed")["success"].values
        b = df[(df.algo == algo) & (df.condition == "heldout")].sort_values("seed")["success"].values
        d = a - b
        mean, lo, hi = bootstrap_ci(d, seed=2)
        try:
            p = float(sps.wilcoxon(a, b).pvalue)
        except ValueError:
            p = float("nan")
        gaps.append({"algo": algo, "gap_mean": mean, "gap_ci_low": lo, "gap_ci_high": hi, "wilcoxon_p": p})
    pd.DataFrame(gaps).to_csv(ROOT / "results" / "generalisation_gap.csv", index=False)

    # effect of small test-time exploration (secondary analysis)
    eps_rows = []
    for algo in LEARNED:
        a = df[(df.algo == algo) & (df.condition == "heldout")].sort_values("seed")
        b = df[(df.algo == algo) & (df.condition == "heldout_eps0.05")].sort_values("seed")
        for m in ("success", "spl"):
            m0, l0, h0 = bootstrap_ci(a[m].values, seed=5)
            m1, l1, h1 = bootstrap_ci(b[m].values, seed=6)
            p = float(sps.wilcoxon(a[m].values, b[m].values).pvalue)
            eps_rows.append({"algo": algo, "metric": m, "greedy": m0, "greedy_lo": l0, "greedy_hi": h0,
                             "eps005": m1, "eps005_lo": l1, "eps005_hi": h1, "wilcoxon_p": p})
    eps_df = pd.DataFrame(eps_rows)
    eps_df.to_csv(ROOT / "results" / "test_time_exploration.csv", index=False)
    write_markdown(summary, tdf, pd.DataFrame(gaps), eps_df)
    print((ROOT / "results" / "summary.md").read_text())


def fmt(row):
    if row["n_runs"] == 1:
        return f"{row['mean'] * 100:.1f}"
    return f"{row['mean'] * 100:.1f} [{row['ci_low'] * 100:.1f}, {row['ci_high'] * 100:.1f}]"


def write_markdown(summary, tdf, gaps, eps_df):
    order = BASELINES[:1] + LEARNED + BASELINES[1:]
    lines = []
    for metric, title, scale in (("success", "Success rate (%)", 100), ("spl", "SPL (x100)", 100)):
        conds = ["heldout", "train_layouts", "density_0.10", "density_0.30", "density_0.35", "slip_0.1", "slip_0.2",
                 "slip_0.3", "size_20"]
        lines.append(f"### {title}\n")
        lines.append("| Policy | " + " | ".join(conds) + " |")
        lines.append("|---|" + "---|" * len(conds))
        for algo in order:
            cells = []
            for c in conds:
                r = summary[(summary.algo == algo) & (summary.condition == c) & (summary.metric == metric)]
                cells.append(fmt(r.iloc[0]) if len(r) else "-")
            lines.append(f"| {algo} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.append("### Pairwise Mann-Whitney U on per-seed success (Holm-adjusted)\n")
    lines.append("| Condition | A | B | mean A | mean B | p | p (Holm) |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in tdf.iterrows():
        lines.append(f"| {r.condition} | {r.A} | {r.B} | {r.mean_A:.3f} | {r.mean_B:.3f} | {r.p:.4f} | {r.p_holm:.4f} |")
    lines.append("")
    lines.append("### Generalisation gap (success on training layouts minus held-out layouts)\n")
    lines.append("| Agent | gap (pp) [95% CI] | Wilcoxon p |")
    lines.append("|---|---|---|")
    for _, r in gaps.iterrows():
        lines.append(f"| {r.algo} | {r.gap_mean * 100:.1f} [{r.gap_ci_low * 100:.1f}, {r.gap_ci_high * 100:.1f}] | {r.wilcoxon_p:.3f} |")
    lines.append("")
    lines.append("### Test-time exploration on held-out layouts (secondary analysis, not used for ranking)\n")
    lines.append("| Agent | metric | greedy (eps=0) | eps=0.05 | Wilcoxon p |")
    lines.append("|---|---|---|---|---|")
    for _, r in eps_df.iterrows():
        lines.append(f"| {r.algo} | {r.metric} | {r.greedy * 100:.1f} [{r.greedy_lo * 100:.1f}, {r.greedy_hi * 100:.1f}] | "
                     f"{r.eps005 * 100:.1f} [{r.eps005_lo * 100:.1f}, {r.eps005_hi * 100:.1f}] | {r.wilcoxon_p:.3f} |")
    (ROOT / "results" / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
