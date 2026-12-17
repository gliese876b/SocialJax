"""
Old vs new Harvest runs around the 2026-12-09 observation fix (TENTATIVE helper; merge or delete at the tidy-up).

Before the fix, harvest_timeout's _get_obs one-hot had one class too few: the LAST agent (agent 9 with 10 agents) was
invisible in every agent's observation and its own "self" channel showed agent 8's position (decisions_log 2026-12-09).
This script compares runs trained before the fix (OLD, e.g. wandb/harvest__fixes) with runs trained after it (NEW,
wandb/harvest__obsfix), on the seeds present in both, per condition:
  runs    group return / sustainability / equality / peace and phi_bar (mean / min / max over agents)
  agents  per-agent own return, phi and its components, frozen steps; agent 9 against agents 0-8 of the same run
Inputs: the agents.csv / runs.csv written by harvest_social_metric.py for each root (same estimator: last --last
training-time evaluation checkpoints), plus frozen_steps read from the per-agent eval JSONs.
phi direction: higher = more DEFECTIVE (harvest_social_metric.py). frozen_steps: steps per 1000-step episode the agent
spent frozen after being zapped (higher = zapped more), mean over episodes of the last --last checkpoints.
Descriptive only: old and new runs with the same seed are different trainings (different code), not paired samples.

usage: python harvest_obsfix_compare.py OLD_ROOT NEW_ROOT [--metric-dir social_metric_train] [--last 50] [--out DIR]
  writes runs_compare.csv, agents_compare.csv, last_agent_gap.csv and summary.txt to NEW_ROOT/compare_vs_<OLD name>
"""
import argparse, glob, os, subprocess, sys

import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

from aggregate_alpha import load_agents, METRICS

AGENT_COLS = ["own_return", "phi", "act", "pull", "zap", "consume", "p_fwd_noapple", "opp_idle_tgt", "frozen_steps"]
RUN_COLS = list(METRICS) + ["phi", "phi_min", "phi_max"]


def frozen(root, agents, last):
    """Mean frozen_steps per agent over the episodes of the last `last` checkpoints, for every run in agents.csv."""
    rows = []
    for (cond, run), _ in agents.groupby(["cond", "run"]):
        d = f"{root}/{cond}/{run}/files/evaluation"
        seed, A, steps = load_agents(d)
        for i, a in enumerate(A):
            v = np.array([a[s]["frozen_steps"] for s in steps[-last:]], float)
            rows.append(dict(cond=cond, run=run, agent=i, frozen_steps=v.mean()))
    return agents.merge(pd.DataFrame(rows), on=["cond", "run", "agent"], how="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old_root"); ap.add_argument("new_root")
    ap.add_argument("--metric-dir", default="social_metric_train", help="harvest_social_metric.py output folder in each root")
    ap.add_argument("--last", type=int, default=50, help="checkpoints for frozen_steps (use the --last of the metric run)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.new_root, "compare_vs_" + os.path.basename(a.old_root.rstrip("/")))
    os.makedirs(out, exist_ok=True)

    V = {}
    for ver, root in (("old", a.old_root), ("new", a.new_root)):
        ag = pd.read_csv(f"{root}/{a.metric_dir}/agents.csv"); rn = pd.read_csv(f"{root}/{a.metric_dir}/runs.csv")
        ag = frozen(root, ag, a.last)
        V[ver] = (ag.assign(version=ver), rn.assign(version=ver))
    conds = sorted(set(V["old"][1].cond) & set(V["new"][1].cond))
    seeds = {c: sorted(set(V["old"][1].query("cond == @c").seed) & set(V["new"][1].query("cond == @c").seed)) for c in conds}
    keep = lambda df: pd.concat([df[(df.cond == c) & df.seed.isin(seeds[c])] for c in conds])
    ag = pd.concat([keep(V[v][0]) for v in V]); rn = pd.concat([keep(V[v][1]) for v in V])
    n_ag = int(ag.agent.max()) + 1; last_i = n_ag - 1

    # runs: mean and sd over seeds
    R = rn.groupby(["cond", "version"])[RUN_COLS].agg(["mean", "std"])
    R.columns = [f"{m}_{s}" for m, s in R.columns]
    R.insert(0, "n_seeds", rn.groupby(["cond", "version"]).size())
    R.reset_index().to_csv(f"{out}/runs_compare.csv", index=False)

    # agents: mean over seeds per agent index
    A = ag.groupby(["cond", "version", "agent"])[AGENT_COLS].mean().reset_index()
    A.to_csv(f"{out}/agents_compare.csv", index=False)

    # last agent vs the others, per run
    rows = []
    for (cond, ver, seed), g in ag.groupby(["cond", "version", "seed"]):
        g = g.set_index("agent"); oth = g.drop(index=last_i)
        r = dict(cond=cond, version=ver, seed=seed)
        for k in AGENT_COLS:
            r[f"{k}_last"] = g.loc[last_i, k]; r[f"{k}_others"] = oth[k].mean(); r[f"{k}_gap"] = g.loc[last_i, k] - oth[k].mean()
        r["return_rank_last"] = int((g.own_return > g.loc[last_i, "own_return"]).sum()) + 1     # 1 = highest of 10
        r["frozen_rank_last"] = int((g.frozen_steps > g.loc[last_i, "frozen_steps"]).sum()) + 1  # 1 = most frozen
        rows.append(r)
    gap = pd.DataFrame(rows); gap.to_csv(f"{out}/last_agent_gap.csv", index=False)

    # summary
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    L = [f"cmd: python {' '.join(sys.argv)}", f"git HEAD {head} (working tree may be dirty)",
         f"old = {a.old_root}, new = {a.new_root}, metric dir {a.metric_dir}, last {a.last} training-time checkpoints",
         "seeds in both: " + "; ".join(f"{c} {seeds[c]}" for c in conds), f"last agent = agent {last_i}", ""]
    L.append("== runs: mean (sd) over seeds ==")
    for c in conds:
        for v in ("old", "new"):
            x = R.loc[(c, v)]
            L.append(f"{c:12s} {v}  n={int(x.n_seeds)}  " + "  ".join(
                f"{m} {x[m + '_mean']:.3f} ({x[m + '_std']:.3f})" for m in RUN_COLS))
    L.append("\n== last agent vs mean of the other agents (gap = last - others), mean (sd) over seeds; "
             "Mann-Whitney old vs new on the per-seed gaps ==")
    for c in conds:
        for k in ("own_return", "phi", "frozen_steps", "act", "pull", "zap", "opp_idle_tgt"):
            s = []
            for v in ("old", "new"):
                g = gap[(gap.cond == c) & (gap.version == v)]
                s.append(f"{v}: last {g[k + '_last'].mean():.3f} others {g[k + '_others'].mean():.3f} "
                         f"gap {g[k + '_gap'].mean():+.3f} ({g[k + '_gap'].std():.3f})")
            o, n = (gap[(gap.cond == c) & (gap.version == v)][k + "_gap"] for v in ("old", "new"))
            p = mannwhitneyu(o, n).pvalue if len(o) > 1 and len(n) > 1 else np.nan
            L.append(f"{c:12s} {k:14s} " + " | ".join(s) + f" | MWU p {p:.3f}")
        for v in ("old", "new"):
            g = gap[(gap.cond == c) & (gap.version == v)]
            L.append(f"{c:12s} {v}: return rank of last agent (1 = highest) {g.return_rank_last.tolist()}; "
                     f"frozen rank (1 = most frozen) {g.frozen_rank_last.tolist()}")
    L.append("\n== per agent index (mean over seeds): own_return / phi / frozen_steps ==")
    for c in conds:
        for v in ("old", "new"):
            x = A[(A.cond == c) & (A.version == v)].set_index("agent")
            L.append(f"{c:12s} {v} return " + " ".join(f"{x.own_return[i]:6.1f}" for i in range(n_ag)))
            L.append(f"{c:12s} {v} phi    " + " ".join(f"{x.phi[i]:6.3f}" for i in range(n_ag)))
            L.append(f"{c:12s} {v} frozen " + " ".join(f"{x.frozen_steps[i]:6.1f}" for i in range(n_ag)))
    open(f"{out}/summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L)); print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
