"""
Aggregators of the Harvest social behaviour metric over the agents of a population (TENTATIVE; decisions_log 2026-12-15).

phi_i: per-agent score of harvest_social_metric.py (higher = more DEFECTIVE), as written per population by
harvest_mixed_population.py (runs.csv: one row per (k, seed); phi_mean / phi_median / phi_min / phi_max over the N agents).
Aggregators (paper symbols): mean = bar phi, median = tilde phi, min = phi_min (the most COOPERATIVE agent),
max = phi_max (the most DEFECTIVE agent). No aggregator is chosen (user 2026-12-15); all are shown with their agreement
with the group outcomes (return, sustainability, equality, peace).

Agreement: Spearman rho between the aggregated phi and each group metric over all populations (k, seed) of one
experiment (mix of two policy types, k = number of type-A agents, k = 0..N); 95 % interval from a bootstrap over seeds
(--boot resamples). Expected sign: negative (more defective population -> lower return, sustainability, equality, peace).

Inputs: experiment folders with mixed_analysis/runs.csv (EXPERIMENTS below). Outputs (--out):
  agreement.csv, summary.txt, aggregators_vs_k.pdf (one panel per experiment: the four aggregators against k, mean +- sd
  over seeds, regions shaded), aggregators_vs_metrics_<name>.pdf (one panel per group metric: metric against each
  aggregator, one point per population; rho in the legend). No titles.
usage: python harvest_aggregators.py [--out wandb/harvest__aggregators] [--boot 1000] [--no-usetex]
"""
import argparse, os, subprocess, sys

import numpy as np, pandas as pd
from scipy.stats import spearmanr

from harvest_social_metric import _plt, REGION_COL
from aggregate_alpha import METRICS

# name -> (folder, A type, B type, label of k, appendix?)
EXPERIMENTS = {
    "A_heuristic": ("wandb/harvest__mixed/defcamp_coop", "defective_camp_p0.25", "cooperative", "heuristic defectors", False),
    "B_ippo_coop": ("wandb/harvest__mixed_learned/ippo_vs_cooperative", "cooperative", "ippo", "heuristic cooperators (rest IPPO)", False),
    "B_ippo_def": ("wandb/harvest__mixed_learned/ippo_vs_defective_camp_p0.25", "defective_camp_p0.25", "ippo", "heuristic defectors (rest IPPO)", False),
    "B_ia_coop": ("wandb/harvest__mixed_learned/ia_vs_cooperative", "cooperative", "ia", "heuristic cooperators (rest IA)", False),
    "B_ia_def": ("wandb/harvest__mixed_learned/ia_vs_defective_camp_p0.25", "defective_camp_p0.25", "ia", "heuristic defectors (rest IA)", False),
    "B_svo_coop": ("wandb/harvest__mixed_learned/svo_vs_cooperative", "cooperative", "svo", "heuristic cooperators (rest SVO)", False),
    "B_svo_def": ("wandb/harvest__mixed_learned/svo_vs_defective_camp_p0.25", "defective_camp_p0.25", "svo", "heuristic defectors (rest SVO)", False),
    "C_ippo_ia": ("wandb/harvest__mixed_pairs/ippo_vs_ia", "ippo", "ia", "IPPO agents (rest IA)", True),
    "C_ippo_svo": ("wandb/harvest__mixed_pairs/ippo_vs_svo", "ippo", "svo", "IPPO agents (rest SVO)", True),
    "C_ia_svo": ("wandb/harvest__mixed_pairs/ia_vs_svo", "ia", "svo", "IA agents (rest SVO)", True),
}
AGG = {"phi_mean": r"$\bar{\phi}$", "phi_median": r"$\tilde{\phi}$", "phi_min": r"$\phi_{\min}$", "phi_max": r"$\phi_{\max}$"}
AGG_STYLE = {"phi_mean": ("#1f4e79", "o"), "phi_median": ("#b8860b", "s"), "phi_min": ("#2e8b57", "v"), "phi_max": ("#7b3294", "^")}
METRIC_LABEL = {"return": "Return", "sustainability": "Sustainability", "equality": "Equality", "peace": "Peace"}


def rho(x, y):
    return spearmanr(x, y).correlation


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="wandb/harvest__aggregators")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--phi-c", type=float, default=-0.05); ap.add_argument("--phi-d", type=float, default=0.05)
    ap.add_argument("--no-usetex", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)

    data, rows = {}, []
    for name, (folder, A, B, klab, app) in EXPERIMENTS.items():
        df = pd.read_csv(f"{folder}/mixed_analysis/runs.csv"); data[name] = df
        seeds = np.array(sorted(df.seed.unique()))
        by_seed = {s: df[df.seed == s] for s in seeds}
        for agg in AGG:
            for m in METRICS:
                r = rho(df[agg], df[m])
                boots = []
                for _ in range(a.boot):
                    b = pd.concat([by_seed[s] for s in rng.choice(seeds, len(seeds))])
                    boots.append(rho(b[agg], b[m]))
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
                rows.append(dict(experiment=name, appendix=app, aggregator=agg, metric=m, rho=r, ci_lo=lo, ci_hi=hi,
                                 n_populations=len(df), n_seeds=len(seeds)))
    ag = pd.DataFrame(rows); ag.to_csv(f"{a.out}/agreement.csv", index=False)

    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    S = [f"cmd: python {' '.join(sys.argv)}", f"git HEAD {head} (working tree may be dirty)",
         "Spearman rho of the aggregated phi (higher = more defective) with each group metric over all populations of an "
         f"experiment; [95 % bootstrap over seeds, {a.boot} resamples]; expected sign negative", ""]
    for name, (folder, A, B, klab, app) in EXPERIMENTS.items():
        S.append(f"== {name}{' (appendix)' if app else ''}: {folder}; k = number of {klab}; "
                 f"{int(ag[ag.experiment == name].n_populations.iloc[0])} populations ==")
        S.append("  aggregator  | " + " | ".join(f"{m:>26s}" for m in METRICS))
        for agg in AGG:
            g = ag[(ag.experiment == name) & (ag.aggregator == agg)].set_index("metric")
            S.append(f"  {agg:11s} | " + " | ".join(f"{g.rho[m]:+.3f} [{g.ci_lo[m]:+.3f}, {g.ci_hi[m]:+.3f}]".rjust(26) for m in METRICS))
        df = data[name]
        mk = df.groupby("k")[list(AGG)].mean()
        S.append("  per k (mean over seeds): k | " + "  ".join(f"{x:>10s}" for x in AGG))
        for k, r in mk.iterrows():
            S.append(f"    {k:2d} | " + "  ".join(f"{r[x]:+10.3f}" for x in AGG))
        S.append("")
    open(f"{a.out}/summary.txt", "w").write("\n".join(S) + "\n"); print("\n".join(S))

    plt = _plt(not a.no_usetex)
    def regions(ax, lo, hi, horizontal=True):
        span = ax.axhspan if horizontal else ax.axvspan
        line = ax.axhline if horizontal else ax.axvline
        span(lo, a.phi_c, color=REGION_COL["cooperative"], alpha=0.10, lw=0, zorder=0)
        span(a.phi_c, a.phi_d, color=REGION_COL["ambiguous"], alpha=0.18, lw=0, zorder=0)
        span(a.phi_d, hi, color=REGION_COL["defective"], alpha=0.10, lw=0, zorder=0)
        for t in (a.phi_c, a.phi_d):
            line(t, color="#7f7f7f", ls="--", lw=0.6, zorder=1)
    # aggregators vs k, one panel per experiment
    names = list(EXPERIMENTS)
    nc = 4; nr = int(np.ceil(len(names) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.2 * nr), squeeze=False)
    for ax, name in zip(axes.flat, names):
        df = data[name]
        for agg, lab in AGG.items():
            g = df.groupby("k")[agg].agg(["mean", "std"])
            c, mk = AGG_STYLE[agg]
            ax.errorbar(g.index, g["mean"], g["std"], marker=mk, ms=3.5, capsize=2, color=c, label=lab)
        lo, hi = ax.get_ylim(); regions(ax, lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"Number of {EXPERIMENTS[name][3]}", fontsize=8); ax.set_ylabel(r"$\phi$ of the population", fontsize=9)
        ax.text(0.02, 0.97, name.replace("_", " "), transform=ax.transAxes, va="top", fontsize=8)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{a.out}/aggregators_vs_k.pdf", bbox_inches="tight"); plt.close(fig)
    # group metrics vs each aggregator, per experiment
    for name in names:
        df = data[name]
        fig, axes = plt.subplots(1, len(METRICS), figsize=(4.2 * len(METRICS), 3.4))
        for ax, m in zip(axes, METRICS):
            xs = np.r_[[df[x] for x in AGG]].ravel(); lo, hi = xs.min() - 0.05, xs.max() + 0.05
            regions(ax, lo, hi, horizontal=False); ax.set_xlim(lo, hi)
            for agg, lab in AGG.items():
                c, mk = AGG_STYLE[agg]
                r = ag[(ag.experiment == name) & (ag.aggregator == agg) & (ag.metric == m)].rho.iloc[0]
                ax.scatter(df[agg], df[m], s=9, marker=mk, color=c, alpha=0.6, label=rf"{lab}: $\rho$ = {r:+.2f}")
            ax.set_xlabel(r"$\phi$ of the population"); ax.set_ylabel(METRIC_LABEL[m])
            ax.legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(f"{a.out}/aggregators_vs_metrics_{name}.pdf", bbox_inches="tight"); plt.close(fig)
    print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()
