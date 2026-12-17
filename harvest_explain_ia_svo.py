"""
Empirical checks of the user's explanation of the IA / SVO results (decisions_log 2026-12-15; TENTATIVE script):
  E1  IA/SVO are not restrained on endangered apples: P(fwd | endangered apple ahead) vs P(fwd | safe apple ahead).
  E2  Their restraint is abundance-dependent: P(fwd | apple ahead) falls with V, the number of visible apples.
  E3  It goes with standing: P(fwd | apple ahead) is lower when the agent is AHEAD of the others (theta < 45 deg) than
      when behind, also at fixed V (eating more when ahead would widen the gap).
  E5  as E4 with the standing mix (share of apple-ahead states per standing bin) instead of the V mix.
  E4  More heuristic defectors push the field to sparse states (more apple-ahead states with low V), where IA/SVO eat
      more: consume rises with k, and the rise is mostly the state mix: predicted consume(k) = sum_b share_b(k) *
      p_b(k = 0) (state mix of k, within-bin rates of the pure population) vs actual consume(k).
Rates are per opportunity (counters of the env / evaluator, see harvest_conditional_rates.py, whose agent_rows is used
unchanged; bins with < --min-opp opportunities are NaN). P(fwd | ...) higher = more harvesting (greedier).
Theta = atan2(mean others' reward trace, own trace) (STANDING_BINS); theta < 45 = ahead of the others.
Input: Experiment B folders ROOT/<method>_vs_<heuristic>/<pop>/seed_*/files/evaluation (+ population.json);
learned agents only (heuristic agents are dropped), pooled over all pseudo-checkpoints.

usage: python harvest_explain_ia_svo.py [ROOT=wandb/harvest__mixed_learned] [--methods ippo ia svo]
           [--heuristics cooperative defective_camp_p0.25] [--min-opp 10]
writes ROOT/explanation/{agents.csv, by_k.csv, summary.txt}
"""
import argparse, glob, json, os, re, subprocess, sys

import numpy as np, pandas as pd

from harvest_conditional_rates import agent_rows, VISIBLE_APPLE_BINS
from socialjax.environments.common_harvest.harvest_timeout import STANDING_BINS

NICE = {"ippo": "IPPO", "ia": "IPPO + IA", "svo": "IPPO + SVO"}
N_ST = len(STANDING_BINS) - 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default="wandb/harvest__mixed_learned")
    ap.add_argument("--methods", nargs="+", default=["ippo", "ia", "svo"])
    ap.add_argument("--heuristics", nargs="+", default=["cooperative", "defective_camp_p0.25"])
    ap.add_argument("--min-opp", type=int, default=10)
    a = ap.parse_args()
    out = os.path.join(a.root, "explanation"); os.makedirs(out, exist_ok=True)

    rows = []
    for L in a.methods:
        for H in a.heuristics:
            pr = f"{a.root}/{L}_vs_{H}"
            for pop in sorted(os.listdir(pr)):
                m = re.fullmatch(rf"{re.escape(H)}(\d+)_{L}(\d+)", pop)
                if not m or int(m[2]) == 0:
                    continue
                df = agent_rows(pr, pop, a.min_opp)
                for run, g in df.groupby("run"):
                    kinds = json.load(open(f"{pr}/{pop}/{run}/files/evaluation/population.json"))["policies"]
                    g = g[[kinds[i] == L for i in g.agent]]
                    rows.append(g.assign(method=L, heuristic=H, k=int(m[1])))
    ag = pd.concat(rows, ignore_index=True)
    ag.to_csv(f"{out}/agents.csv", index=False)

    # pooled per (method, heuristic, k, seed) from the opportunity counts (not means of agent rates)
    vis = [f"p_vis{b}" for b in VISIBLE_APPLE_BINS]
    def pooled(g):
        r = {}
        for b in VISIBLE_APPLE_BINS:
            n = g[f"n_apple_ahead_vis{b}"].sum(); f = g[f"n_apple_ahead_vis{b}_fwd"].sum()
            r[f"n_vis{b}"], r[f"p_vis{b}"] = n, (f / n if n >= a.min_opp else np.nan)
        tot = sum(r[f"n_vis{b}"] for b in VISIBLE_APPLE_BINS)
        tot_st = sum(g[f"n_apple_ahead_st{i}"].sum() for i in range(N_ST))
        for b in VISIBLE_APPLE_BINS:
            r[f"share_vis{b}"] = r[f"n_vis{b}"] / tot
        for i in range(N_ST):
            n = g[f"n_apple_ahead_st{i}"].sum(); f = g[f"n_apple_ahead_st{i}_fwd"].sum()
            r[f"n_st{i}"], r[f"p_st{i}"] = n, (f / n if n >= a.min_opp else np.nan)
            r[f"share_st{i}"] = n / tot_st
            for v in ("vlo", "vhi"):
                n = g[f"n_apple_ahead_st{i}_{v}"].sum(); f = g[f"n_apple_ahead_st{i}_{v}_fwd"].sum()
                r[f"p_st{i}_{v}"] = f / n if n >= a.min_opp else np.nan
        for num, den, name in (("endangered_ahead_fwd", "endangered_ahead", "p_fwd_end"), ("safe_ahead_fwd", "safe_ahead", "p_fwd_safe")):
            r[name] = g[f"n_{num}"].sum() / g[f"n_{den}"].sum()
        r["consume"] = (g["n_endangered_ahead_fwd"].sum() + g["n_safe_ahead_fwd"].sum()) / (g["n_endangered_ahead"].sum() + g["n_safe_ahead"].sum())
        r["endangered_share"] = g["n_endangered_ahead"].sum() / (g["n_endangered_ahead"].sum() + g["n_safe_ahead"].sum())
        return pd.Series(r)
    per = ag.groupby(["method", "heuristic", "k", "seed"]).apply(pooled).reset_index()
    # E4: state-mix prediction with the k = 0 within-bin rates of the same seed
    base = per[per.k == 0].set_index(["method", "heuristic", "seed"])
    pred = []
    for _, r in per.iterrows():
        b0 = base.loc[(r.method, r.heuristic, r.seed)]
        p0 = np.array([b0[f"p_vis{b}"] for b in VISIBLE_APPLE_BINS], float)
        sh = np.array([r[f"share_vis{b}"] for b in VISIBLE_APPLE_BINS], float)
        ok = np.isfinite(p0) & (sh > 0)
        pred.append(np.sum(sh[ok] * p0[ok]) / np.sum(sh[ok]))
    per["consume_pred_mix"] = pred
    # E5: the same prediction with the STANDING mix of k and the k = 0 within-standing-bin rates
    pred = []
    for _, r in per.iterrows():
        b0 = base.loc[(r.method, r.heuristic, r.seed)]
        p0 = np.array([b0[f"p_st{i}"] for i in range(N_ST)], float)
        sh = np.array([r[f"share_st{i}"] for i in range(N_ST)], float)
        ok = np.isfinite(p0) & (sh > 0)
        pred.append(np.sum(sh[ok] * p0[ok]) / np.sum(sh[ok]))
    per["consume_pred_standing"] = pred
    per.to_csv(f"{out}/by_k_seed.csv", index=False)
    byk = per.groupby(["method", "heuristic", "k"]).agg(["mean", "std"])
    byk.columns = [f"{x}_{s}" for x, s in byk.columns]
    byk = byk.reset_index(); byk.to_csv(f"{out}/by_k.csv", index=False)

    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    S = [f"cmd: python {' '.join(sys.argv)}", f"git HEAD {head} (working tree may be dirty)",
         f"learned agents only; rates pooled per (k, seed) over agents, pseudo-checkpoints and episodes; mean (sd) over seeds; "
         f"min opp {a.min_opp}; V bins (lower edges) {VISIBLE_APPLE_BINS}; standing bins {STANDING_BINS} deg (theta < 45 = ahead)", ""]
    f = lambda r, x: f"{r[x + '_mean']:.3f} ({r[x + '_std']:.3f})" if np.isfinite(r[x + '_mean']) else "  nan"
    k0 = byk[(byk.k == 0) & (byk.heuristic == a.heuristics[0])]
    S.append("== E1: pure populations (k = 0): P(fwd | endangered ahead) vs P(fwd | safe ahead), share of endangered among apple-ahead ==")
    for _, r in k0.iterrows():
        S.append(f"  {NICE.get(r.method, r.method):11s} endangered {f(r, 'p_fwd_end')}  safe {f(r, 'p_fwd_safe')}  "
                 f"endangered share {f(r, 'endangered_share')}")
    S.append("\n== E2: pure populations (k = 0): P(fwd | apple ahead, V bin); share of apple-ahead states per bin ==")
    S.append("  V bin lower edge: " + "  ".join(f"{b:>15d}" for b in VISIBLE_APPLE_BINS))
    for _, r in k0.iterrows():
        S.append(f"  {NICE.get(r.method, r.method):11s} p   " + "  ".join(f"{f(r, f'p_vis{b}'):>15s}" for b in VISIBLE_APPLE_BINS))
        S.append(f"  {'':11s} share " + "  ".join(f"{r[f'share_vis{b}_mean']:15.3f}" for b in VISIBLE_APPLE_BINS))
    S.append("\n== E3: pure populations (k = 0): P(fwd | apple ahead, standing bin), all V / V < 11 / V >= 11 ==")
    S.append("  standing bins: " + "  ".join(f"[{STANDING_BINS[i]},{STANDING_BINS[i + 1]})" for i in range(N_ST)))
    for _, r in k0.iterrows():
        for suf, lab in (("", "all V "), ("_vlo", "V < 11"), ("_vhi", "V >=11")):
            S.append(f"  {NICE.get(r.method, r.method):11s} {lab} " + "  ".join(f"{f(r, f'p_st{i}{suf}'):>15s}" for i in range(N_ST)))
    S.append("\n== E4: vs k; consume = P(fwd | apple ahead), actual vs predicted from the state mix of k with the k = 0 "
             "within-bin rates; share of apple-ahead states with V < 6 (bins 1 and 3) ==")
    for L in a.methods:
        for H in a.heuristics:
            S.append(f"  {NICE.get(L, L)} with {H}")
            S.append("     k | consume actual | predicted (V mix) | predicted (standing mix) | share V<6 | share far behind (65-90) | P(fwd|endangered)")
            for _, r in byk[(byk.method == L) & (byk.heuristic == H)].iterrows():
                lo6 = per[(per.method == L) & (per.heuristic == H) & (per.k == r.k)][["share_vis1", "share_vis3"]].sum(axis=1)
                S.append(f"    {int(r.k):2d} | {f(r, 'consume')} | {f(r, 'consume_pred_mix')} | {f(r, 'consume_pred_standing')} | "
                         f"{lo6.mean():.3f} ({lo6.std():.3f}) | {f(r, f'share_st{N_ST - 1}')} | {f(r, 'p_fwd_end')}")
    open(f"{out}/summary.txt", "w").write("\n".join(S) + "\n")
    print("\n".join(S)); print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
