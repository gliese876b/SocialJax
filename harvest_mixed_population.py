"""
Mixed-population analysis for Harvest (Experiment A, decisions_log 2026-12-10): populations of k agents of policy A
(default heuristic defective) and N - k agents of policy B (heuristic cooperative), from
fixed_policy/harvest_timeout_reference.py --mix A B --counts ...

phi is the Harvest social behaviour metric of harvest_social_metric.py (imported, not re-implemented).
Direction: higher = more DEFECTIVE. Per agent, phi_i = mean of the per-episode score over all pseudo-checkpoints and
episodes of a seed (same estimator as harvest_social_metric.agent_table).

Aggregators over the N agents of a population (one value per population and seed):
  mean, median, min, max of phi_i, and share_def = share of agents with phi_i >= phi_d.
Group metrics (aggregate_alpha.group_metrics): return, sustainability, equality, peace (means over checkpoints).

Outputs (ROOT/mixed_analysis by default):
  runs.csv       one row per (k, seed): aggregators, group metrics, mean phi and return of each policy type,
                 greed_only_* = phi with the zap term set to 0 (w * greed term)
  --pull-baseline chance: phi with the fixed Pull baseline of harvest_social_metric (outputs in ROOT/mixed_analysis_pullchance)
  summary.csv    mean and std over seeds per k
  breakpoints.csv  per group metric: one-breakpoint piecewise-linear fit vs a straight line, group metric on
                 mean-aggregated phi_bar over all (k, seed) rows; leave-one-seed-out CV error of both models and the
                 breakpoint with a seed-bootstrap 95% interval (descriptive; compared with phi_d)
  metrics_vs_phi.pdf      each group metric against phi_bar (mean aggregator), one point per seed, thresholds shaded
  phi_by_type.pdf         phi of each policy type against k (is phi a property of the policy, or does it drift?)
  schelling.pdf           per-agent return of each policy type against the number of OTHER agents of policy A
No titles; plain-text axis labels (symbols go in the paper captions).

usage: python harvest_mixed_population.py ROOT [--a defective] [--b cooperative] [--phi-c -0.05] [--phi-d 0.05]
                                           [--w 0.75] [--out DIR] [--no-usetex]
  expects ROOT/<A><k>_<B><N-k>/seed_<s>/files/evaluation/ (with population.json)
"""
import argparse, glob, json, os, re

import numpy as np, pandas as pd

import harvest_social_metric as hsm
from harvest_social_metric import load_runs, episodes, phi as phi_score, _plt, REGION_COL
from aggregate_alpha import METRICS

METRIC_LABEL = {"return": "Return", "sustainability": "Sustainability", "equality": "Equality", "peace": "Peace"}
TYPE_COL = {"cooperative": "#2a9d8f", "defective": "#c8553d"}


def load(root, A, B, T, w, phi_d):
    conds = sorted([os.path.basename(p) for p in glob.glob(f"{root}/{A}*_{B}*")
                    if re.fullmatch(rf"{re.escape(A)}\d+_{re.escape(B)}\d+", os.path.basename(p))],
                   key=lambda c: int(re.match(rf"{re.escape(A)}(\d+)_", c)[1]))
    runs = load_runs(root, conds, T)
    rows, agents = [], []
    for r in runs:
        k = int(re.match(rf"{re.escape(A)}(\d+)_", r["cond"])[1])
        kinds = json.load(open(f"{root}/{r['cond']}/{r['run']}/files/evaluation/population.json"))["policies"]
        t = episodes(r["C"])
        pj = phi_score(t, w).mean((1, 2))                               # phi_i, all checkpoints and episodes
        greed_only = (w * t["greed_term"]).mean((1, 2))                 # phi_i with the zap term set to 0
        ret = r["C"]["return"].mean((1, 2))
        kinds = np.array(kinds)
        row = dict(k=k, seed=r["seed"], greed_only_mean=greed_only.mean(), phi_mean=pj.mean(), phi_median=np.median(pj), phi_min=pj.min(), phi_max=pj.max(),
                   share_def=(pj >= phi_d).mean(), **{m: float(np.mean(r["G"][m])) for m in METRICS})
        for t in (A, B):
            sel = kinds == t
            row[f"phi_{t}"] = pj[sel].mean() if sel.any() else np.nan
            row[f"greed_only_{t}"] = greed_only[sel].mean() if sel.any() else np.nan
            row[f"return_{t}"] = ret[sel].mean() if sel.any() else np.nan
        rows.append(row)
        agents += [dict(k=k, seed=r["seed"], agent=i, policy=kinds[i], phi=pj[i], own_return=ret[i]) for i in range(len(pj))]
    return pd.DataFrame(rows).sort_values(["k", "seed"]), pd.DataFrame(agents)


def fit_line(x, y):
    X = np.c_[np.ones_like(x), x]
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fit_hinge(x, y, grid):
    """y = a + b x + c max(x - x0, 0); x0 by grid search (least squares)."""
    best = None
    for x0 in grid:
        X = np.c_[np.ones_like(x), x, np.maximum(x - x0, 0)]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = ((X @ beta - y) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, x0, beta)
    return best[1], best[2]


def predict_hinge(x, x0, beta):
    return beta[0] + beta[1] * x + beta[2] * np.maximum(x - x0, 0)


def breakpoints(df, n_boot=1000, seed=0):
    x_all = df.phi_mean.to_numpy()
    grid = np.linspace(np.quantile(x_all, 0.05), np.quantile(x_all, 0.95), 181)
    seeds = np.sort(df.seed.unique())
    rng = np.random.default_rng(seed)
    out = []
    for m in METRICS:
        x, y = x_all, df[m].to_numpy()
        cv_lin, cv_hinge = [], []
        for s in seeds:                                                  # leave-one-seed-out
            tr, te = df.seed.to_numpy() != s, df.seed.to_numpy() == s
            b = fit_line(x[tr], y[tr]); cv_lin.append(((b[0] + b[1] * x[te] - y[te]) ** 2).mean())
            x0, beta = fit_hinge(x[tr], y[tr], grid); cv_hinge.append(((predict_hinge(x[te], x0, beta) - y[te]) ** 2).mean())
        x0, beta = fit_hinge(x, y, grid)
        boot = []
        for _ in range(n_boot):                                          # resample seeds (all k of a seed together)
            pick = rng.choice(seeds, len(seeds))
            idx = np.concatenate([np.flatnonzero(df.seed.to_numpy() == s) for s in pick])
            boot.append(fit_hinge(x[idx], y[idx], grid)[0])
        out.append(dict(metric=m, breakpoint=x0, bp_lo=np.quantile(boot, 0.025), bp_hi=np.quantile(boot, 0.975),
                        slope_before=beta[1], slope_after=beta[1] + beta[2],
                        cv_mse_line=np.mean(cv_lin), cv_mse_hinge=np.mean(cv_hinge)))
    return pd.DataFrame(out)


def shade(ax, phi_c, phi_d, lim):
    ax.axvspan(lim[0], phi_c, color=REGION_COL["cooperative"], alpha=0.08, lw=0)
    ax.axvspan(phi_c, phi_d, color=REGION_COL["ambiguous"], alpha=0.12, lw=0)
    ax.axvspan(phi_d, lim[1], color=REGION_COL["defective"], alpha=0.08, lw=0)
    ax.set_xlim(*lim)


def plots(plt, df, ag, bp, A, B, a, out):
    N = int(ag.groupby(["k", "seed"]).size().max())
    lim = (min(df.phi_min.min(), a.phi_c) - 0.05, max(df.phi_max.max(), a.phi_d) + 0.05)
    cmap = plt.get_cmap("viridis")
    # group metrics vs phi_bar (mean aggregator)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, m in zip(axes, METRICS):
        shade(ax, a.phi_c, a.phi_d, lim)
        sc = ax.scatter(df.phi_mean, df[m], c=df.k, cmap=cmap, vmin=0, vmax=N, s=14, zorder=3)
        r = bp.set_index("metric").loc[m]
        xs = np.linspace(df.phi_mean.min(), df.phi_mean.max(), 200)       # fit drawn over the data range only
        b = df[["phi_mean", m]].to_numpy()
        x0, beta = fit_hinge(b[:, 0], b[:, 1], [r.breakpoint])
        ax.plot(xs, predict_hinge(xs, x0, beta), color="k", lw=1)
        ax.axvline(r.breakpoint, color="k", ls=":", lw=1)
        ax.set_xlabel("Defectiveness (mean over agents)")
        ax.set_ylabel(METRIC_LABEL[m])
    cb = fig.colorbar(sc, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label(f"Number of {A} agents")
    fig.savefig(f"{out}/metrics_vs_phi.pdf", bbox_inches="tight"); plt.close(fig)
    # phi of each type vs k
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for t in (A, B):
        g = df.groupby("k")[f"phi_{t}"].agg(["mean", "std"]).dropna()
        ax.errorbar(g.index, g["mean"], g["std"], marker="o", ms=4, capsize=2, color=TYPE_COL.get(t), label=t.capitalize())
    ax.axhspan(a.phi_c, a.phi_d, color=REGION_COL["ambiguous"], alpha=0.15, lw=0)
    ax.set_xlabel(f"Number of {A} agents"); ax.set_ylabel("Defectiveness of the agent")
    ax.legend(frameon=False)
    fig.savefig(f"{out}/phi_by_type.pdf", bbox_inches="tight"); plt.close(fig)
    # Schelling diagram: own return vs number of OTHER A agents
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ag = ag.assign(others_a=ag.k - (ag.policy == A))
    for t in (A, B):
        g = ag[ag.policy == t].groupby(["others_a", "seed"]).own_return.mean().groupby("others_a").agg(["mean", "std"])
        ax.errorbar(g.index, g["mean"], g["std"], marker="o", ms=4, capsize=2, color=TYPE_COL.get(t), label=t.capitalize())
    ax.set_xlabel(f"Number of other {A} agents"); ax.set_ylabel("Return of the agent")
    ax.legend(frameon=False)
    fig.savefig(f"{out}/schelling.pdf", bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--a", default="defective"); ap.add_argument("--b", default="cooperative")
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--w", type=float, default=0.75)
    ap.add_argument("--phi-c", type=float, default=-0.05); ap.add_argument("--phi-d", type=float, default=0.05)
    ap.add_argument("--out", default=None); ap.add_argument("--no-usetex", action="store_true")
    ap.add_argument("--pull-baseline", choices=["own", "chance"], default="own",
                    help="Pull baseline (harvest_social_metric): own P(fwd | no apple ahead) or fixed PULL_BASE_CHANCE")
    a = ap.parse_args()
    hsm.PULL_BASE = hsm.PULL_BASE_CHANCE if a.pull_baseline == "chance" else None
    out = a.out or f"{a.root}/mixed_analysis" + ("_pullchance" if hsm.PULL_BASE is not None else "")
    os.makedirs(out, exist_ok=True)
    df, ag = load(a.root, a.a, a.b, a.T, a.w, a.phi_d)
    df.to_csv(f"{out}/runs.csv", index=False); ag.to_csv(f"{out}/agents.csv", index=False)
    cols = ["phi_mean", "phi_median", "phi_min", "phi_max", "share_def", *METRICS,
            f"phi_{a.a}", f"phi_{a.b}", f"return_{a.a}", f"return_{a.b}", f"greed_only_{a.a}", f"greed_only_{a.b}"]
    summ = df.groupby("k")[cols].agg(["mean", "std"])
    summ.to_csv(f"{out}/summary.csv")
    bp = breakpoints(df)
    bp.to_csv(f"{out}/breakpoints.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"pull baseline: {'own P(fwd | no apple ahead)' if hsm.PULL_BASE is None else hsm.PULL_BASE}")
    print(f"\n{len(df)} populations ({df.k.nunique()} compositions x {df.seed.nunique()} seeds); phi_c {a.phi_c}, phi_d {a.phi_d}")
    print("\nmeans over seeds per k:")
    print(df.groupby("k")[cols].mean().round(3).to_string())
    print("\nstd over seeds per k:")
    print(df.groupby("k")[["phi_mean", *METRICS]].std().round(3).to_string())
    print("\nbreakpoints (group metric vs phi_bar mean):")
    print(bp.round(3).to_string(index=False))
    plots(_plt(not a.no_usetex), df, ag, bp, a.a, a.b, a, out)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
