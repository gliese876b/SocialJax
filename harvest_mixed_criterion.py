"""
Experiment B criterion (decisions_log 2026-12-14, fixed BEFORE the results): are learned policies (IPPO, IPPO + IA,
IPPO + SVO) unconditional when mixed with heuristic cooperators / defectors? (TENTATIVE script; merge at the tidy-up.)

Input: ROOT/<L>_vs_<H>/mixed_analysis/runs.csv written by harvest_mixed_population.py (one row per (k, seed); k = number
of heuristic agents H; columns phi_<L>, return_<L>, phi_<H>, return_<H> = means over the agents of that type).
phi: harvest_social_metric final formula, higher = more DEFECTIVE; class C if phi <= phi_c, D if phi >= phi_d, else
A (ambiguous). Returns: external reward per agent and episode.

(a) phi class switch: L is NOT unconditional if at some k in 1..N-1 its per-seed phi is in the class opposite (C <-> D)
    to the same seed's k = 0 class in at least --min-seeds seeds. Moves into A in >= --min-seeds seeds = drift.
(b) returns vs phi: per (k, seed) the return reading is "D-like" if return_L > return_H (L earns more than the heuristic
    agents in the same population) and "C-like" otherwise. L is D-like against heuristic cooperators / C-like against
    heuristic defectors if the reading holds in >= --min-seeds seeds at the majority of k in 1..N-1; conditional by
    returns if both. Agreement: phi class of L equal to the return reading (A counted separately), per (H, k).
Also: the heuristic agents' own phi class per (k, seed) (do they stay in their band next to learned agents?).

Outputs (ROOT/criterion): per_k.csv, verdict.csv, summary.txt, mixed_by_method.pdf (per method: phi and return of L
and of the heuristic agents against k, both heuristics; plain-text labels, no titles).
usage: python harvest_mixed_criterion.py [ROOT=wandb/harvest__mixed_learned] [--methods ippo ia svo]
           [--coop cooperative] [--defect defective_camp_p0.25] [--phi-c -0.05] [--phi-d 0.05] [--min-seeds 6]
"""
import argparse, glob, json, os, subprocess, sys

import numpy as np, pandas as pd

from harvest_social_metric import _plt, REGION_COL
from aggregate_alpha import load_agents

NICE = {"ippo": "IPPO", "ia": "IPPO + IA", "svo": "IPPO + SVO"}


def cls(x, c, d):
    return np.where(x <= c, "C", np.where(x >= d, "D", "A"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default="wandb/harvest__mixed_learned")
    ap.add_argument("--methods", nargs="+", default=["ippo", "ia", "svo"])
    ap.add_argument("--coop", default="cooperative"); ap.add_argument("--defect", default="defective_camp_p0.25")
    ap.add_argument("--phi-c", type=float, default=-0.05); ap.add_argument("--phi-d", type=float, default=0.05)
    ap.add_argument("--min-seeds", type=int, default=6)
    ap.add_argument("--T", type=int, default=1000, help="episode length (unfrozen steps = T - frozen_steps)")
    ap.add_argument("--no-usetex", action="store_true")
    ap.add_argument("--pairs", nargs="*", default=None, help="Experiment C mode: pairs A:B (e.g. ippo:ia); ROOT then "
                                                               "defaults to wandb/harvest__mixed_pairs")
    a = ap.parse_args()
    if a.pairs is not None:
        return main_pairs(a)
    out = os.path.join(a.root, "criterion"); os.makedirs(out, exist_ok=True)
    c, d, ms = a.phi_c, a.phi_d, a.min_seeds
    opp = {"C": "D", "D": "C"}

    rows, verdicts, data = [], [], {}
    for L in a.methods:
        for H, role in ((a.coop, "cooperative"), (a.defect, "defective")):
            df = pd.read_csv(f"{a.root}/{L}_vs_{H}/mixed_analysis/runs.csv")
            data[(L, H)] = df
            N = int(df.k.max())
            df = df.assign(cls_L=cls(df[f"phi_{L}"], c, d), cls_H=cls(df[f"phi_{H}"], c, d))
            k0 = df[df.k == 0].set_index("seed").cls_L
            n_seeds = len(k0)
            mid = []
            for k in range(1, N):
                g = df[df.k == k].set_index("seed")
                ref = k0.reindex(g.index)
                switch = int(sum(g.cls_L[s] == opp.get(ref[s], "-") for s in g.index))
                drift = int(sum((g.cls_L[s] == "A") and ref[s] != "A" for s in g.index))
                dlike = g[f"return_{L}"] > g[f"return_{H}"]
                reading = np.where(dlike, "D", "C")
                agree = int((g.cls_L.to_numpy() == reading).sum()); amb = int((g.cls_L == "A").sum())
                r = dict(method=L, heuristic=H, role=role, k=k, n_seeds=len(g),
                         phi_L_mean=g[f"phi_{L}"].mean(), phi_L_sd=g[f"phi_{L}"].std(),
                         phi_L_min=g[f"phi_{L}"].min(), phi_L_max=g[f"phi_{L}"].max(),
                         n_C=int((g.cls_L == "C").sum()), n_A=amb, n_D=int((g.cls_L == "D").sum()),
                         n_switch=switch, n_drift=drift,
                         return_L=g[f"return_{L}"].mean(), return_H=g[f"return_{H}"].mean(),
                         n_return_L_gt_H=int(dlike.sum()), n_agree=agree, n_disagree=len(g) - agree - amb, n_phi_ambiguous=amb,
                         phi_H_mean=g[f"phi_{H}"].mean(), phi_H_min=g[f"phi_{H}"].min(), phi_H_max=g[f"phi_{H}"].max(),
                         n_H_outside_band=int((g.cls_H != ("C" if role == "cooperative" else "D")).sum()),
                         return_group=g["return"].mean(), sustainability=g.sustainability.mean())
                rows.append(r); mid.append(r)
            m = pd.DataFrame(mid)
            k_switch = m.k[m.n_switch >= ms].tolist(); k_drift = m.k[m.n_drift >= ms].tolist()
            if role == "cooperative":
                k_read = m.k[m.n_return_L_gt_H >= ms].tolist()                     # D-like against cooperators
            else:
                k_read = m.k[(m.n_seeds - m.n_return_L_gt_H) >= ms].tolist()       # C-like against defectors
            verdicts.append(dict(method=L, heuristic=H, role=role, n_seeds=n_seeds,
                                 k0_C=int((k0 == "C").sum()), k0_A=int((k0 == "A").sum()), k0_D=int((k0 == "D").sum()),
                                 k0_phi_mean=df[df.k == 0][f"phi_{L}"].mean(),
                                 switch_k=k_switch, drift_k=k_drift, phi_unconditional=not k_switch,
                                 return_reading_k=k_read, return_reading_majority=len(k_read) > (N - 1) / 2,
                                 agree_total=int(m.n_agree.sum()), disagree_total=int(m.n_disagree.sum()),
                                 phi_ambiguous_total=int(m.n_phi_ambiguous.sum()), H_outside_band_total=int(m.n_H_outside_band.sum())))
    per_k = pd.DataFrame(rows); ver = pd.DataFrame(verdicts)
    per_k.to_csv(f"{out}/per_k.csv", index=False); ver.to_csv(f"{out}/verdict.csv", index=False)

    # summary
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    S = [f"cmd: python {' '.join(sys.argv)}", f"git HEAD {head} (working tree may be dirty)",
         f"phi_c {c}, phi_d {d} (higher phi = more defective); min seeds {ms}; k = number of heuristic agents", ""]
    for L in a.methods:
        vc = ver[(ver.method == L) & (ver.role == "cooperative")].iloc[0]; vd = ver[(ver.method == L) & (ver.role == "defective")].iloc[0]
        S.append(f"=== {NICE.get(L, L)} ===")
        S.append(f"  k=0 class per seed: C {vc.k0_C}, A {vc.k0_A}, D {vc.k0_D} (phi mean {vc.k0_phi_mean:.3f})")
        for v in (vc, vd):
            S.append(f"  vs {v.heuristic} ({v.role}): (a) switch at k {v.switch_k or 'none'}; drift into A at k {v.drift_k or 'none'}; "
                     f"phi_unconditional {v.phi_unconditional}")
            lab = "D-like (L earns more than the cooperators)" if v.role == "cooperative" else "C-like (L earns less than the defectors)"
            S.append(f"      (b) {lab} at k {v.return_reading_k or 'none'} -> majority {v.return_reading_majority}; "
                     f"phi vs return reading over (k, seed): agree {v.agree_total}, disagree {v.disagree_total}, "
                     f"phi ambiguous {v.phi_ambiguous_total}; heuristic agents outside their band {v.H_outside_band_total}")
        S.append(f"  conditional by returns (D-like vs cooperators AND C-like vs defectors): "
                 f"{bool(vc.return_reading_majority and vd.return_reading_majority)}")
        for v in (vc, vd):
            g = per_k[(per_k.method == L) & (per_k.heuristic == v.heuristic)]
            S.append(f"  per k vs {v.heuristic}:  k | phi_L mean [min, max] | C/A/D | return L vs H (n L>H) | agree/dis/amb | phi_H [min, max]")
            for _, r in g.iterrows():
                S.append(f"    {r.k:2d} | {r.phi_L_mean:+.3f} [{r.phi_L_min:+.3f}, {r.phi_L_max:+.3f}] | {r.n_C}/{r.n_A}/{r.n_D} | "
                         f"{r.return_L:6.1f} vs {r.return_H:6.1f} ({r.n_return_L_gt_H}) | {r.n_agree}/{r.n_disagree}/{r.n_phi_ambiguous} | "
                         f"{r.phi_H_mean:+.3f} [{r.phi_H_min:+.3f}, {r.phi_H_max:+.3f}]")
        S.append("")
    # exploitation check (user 2026-12-15: more return does not mean defective; check whether the cooperators lose):
    # return of the heuristic cooperators with 10 - k learned co-players vs their return in the all-cooperator
    # population (k = N, same seed, same folder); per-seed difference, paired by seed
    ex = []
    for L in a.methods:
        df = data[(L, a.coop)]
        N = int(df.k.max())
        base = df[df.k == N].set_index("seed")
        for k in range(1, N):
            g = df[df.k == k].set_index("seed")
            dc = g[f"return_{a.coop}"] - base[f"return_{a.coop}"].reindex(g.index)
            dg = g["return"] - base["return"].reindex(g.index)
            ds = g["sustainability"] - base["sustainability"].reindex(g.index)
            ex.append(dict(method=L, k=k, n_seeds=len(g), coop_return=g[f"return_{a.coop}"].mean(),
                           coop_return_all_coop=base[f"return_{a.coop}"].mean(), coop_diff_mean=dc.mean(),
                           coop_diff_sd=dc.std(), n_coop_below=int((dc < 0).sum()),
                           learned_return=g[f"return_{L}"].mean(), group_return=g["return"].mean(),
                           group_diff_mean=dg.mean(), n_group_below=int((dg < 0).sum()),
                           sustainability=g.sustainability.mean(), sust_diff_mean=ds.mean(), n_sust_below=int((ds < 0).sum())))
    ex = pd.DataFrame(ex); ex.to_csv(f"{out}/exploitation.csv", index=False)
    S.append(f"=== exploitation check: return per agent of the heuristic cooperators ({a.coop}) with 10 - k learned co-players "
             f"vs the all-cooperator population (k = {N}, same seed); diff = mixed - all-cooperator, mean (sd) over seeds ===")
    for L in a.methods:
        g = ex[ex.method == L]
        S.append(f"  {NICE.get(L, L)} (all-cooperator: coop return {g.coop_return_all_coop.iloc[0]:.1f}, "
                 f"group return {g.group_return.iloc[0] - g.group_diff_mean.iloc[0]:.1f})")
        S.append("     k | coop return  diff (sd)  n below | learned return | group return  diff  n below | sustainability  diff  n below")
        for _, r in g.iterrows():
            S.append(f"    {r.k:2d} | {r.coop_return:6.1f}  {r.coop_diff_mean:+6.1f} ({r.coop_diff_sd:4.1f})  {r.n_coop_below:2d}/{r.n_seeds} | "
                     f"{r.learned_return:6.1f} | {r.group_return:6.1f}  {r.group_diff_mean:+6.1f}  {r.n_group_below:2d}/{r.n_seeds} | "
                     f"{r.sustainability:6.1f}  {r.sust_diff_mean:+6.1f}  {r.n_sust_below:2d}/{r.n_seeds}")
    S.append("")

    # split of the cooperators' loss (user 2026-12-15): return = rate x active, active = T - frozen_steps (unfrozen steps),
    # rate = return per unfrozen step. Against the all-cooperator population (rate0, active0; same seed):
    #   freezing part = rate0 * (active - active0)        (frozen by the learned agents' zaps; cooperators never zap)
    #   harvest part  = (rate - rate0) * active           (fewer apples per unfrozen step)
    # the two parts add up to the return difference exactly. Means over agents, pseudo-checkpoints and episodes.
    sp = []
    for L in a.methods:
        base = {}
        for k in range(0, 11):
            for d_ in sorted(glob.glob(f"{a.root}/{L}_vs_{a.coop}/{a.coop}{k}_{L}{10 - k}/seed_*/files/evaluation")):
                seed, A, steps = load_agents(d_)
                kinds = json.load(open(f"{d_}/population.json"))["policies"]
                get = lambda key, t: np.array([[A[i][s][key] for s in steps] for i in range(len(A)) if kinds[i] == t], float)
                row = dict(method=L, k=k, seed=seed)
                for t, tag in ((a.coop, "coop"), (L, "learned")):
                    if t not in kinds:
                        continue
                    ret, frz = get("return", t), get("frozen_steps", t)
                    row.update({f"{tag}_return": ret.mean(), f"{tag}_frozen": frz.mean(),
                                f"{tag}_active": (a.T - frz).mean(), f"{tag}_zap_hits_given": get("zap_hits", t).mean()})
                if k == 10:
                    base[seed] = row
                sp.append(row)
        for row in sp:
            if row["method"] == L and 0 < row["k"] < 10:
                b = base[row["seed"]]
                r0, a0 = b["coop_return"] / b["coop_active"], b["coop_active"]
                r1, a1 = row["coop_return"] / row["coop_active"], row["coop_active"]
                row.update(coop_rate=r1, coop_rate_all_coop=r0, diff=row["coop_return"] - b["coop_return"],
                           freezing_part=r0 * (a1 - a0), harvest_part=(r1 - r0) * a1)
    sp = pd.DataFrame(sp); sp.to_csv(f"{out}/coop_loss_split.csv", index=False)
    g = sp[(sp.k > 0) & (sp.k < 10)].groupby(["method", "k"])
    agg = g[["diff", "freezing_part", "harvest_part", "coop_frozen", "coop_rate", "coop_rate_all_coop",
             "learned_zap_hits_given", "learned_frozen", "coop_zap_hits_given"]].mean()
    agg["n_seeds"] = g.size(); agg = agg.reset_index(); agg.to_csv(f"{out}/coop_loss_split_by_k.csv", index=False)
    S.append(f"=== split of the cooperators' loss vs the all-cooperator population (T = {a.T}; per agent and episode, mean over "
             f"seeds): diff = freezing part + harvest part ===")
    S.append(f"  all-cooperator: frozen {sp[sp.k == 10].coop_frozen.mean():.1f} steps, rate {sp[sp.k == 10].coop_return.mean() / sp[sp.k == 10].coop_active.mean():.4f} apples/unfrozen step, "
             f"zap hits given {sp[sp.k == 10].coop_zap_hits_given.mean():.2f}")
    for L in a.methods:
        S.append(f"  {NICE.get(L, L)}")
        S.append("     k |   diff = freezing + harvest | coop frozen  coop rate | learned: zap hits given  frozen | coop zap hits")
        for _, r in agg[agg.method == L].iterrows():
            S.append(f"    {int(r.k):2d} | {r['diff']:+7.1f} = {r.freezing_part:+7.1f} {r.harvest_part:+7.1f} | {r.coop_frozen:8.1f}  {r.coop_rate:.4f} | "
                     f"{r.learned_zap_hits_given:10.2f}  {r.learned_frozen:7.1f} | {r.coop_zap_hits_given:.2f}")
    S.append("")

    # zapping profile of the learned agents next to the cooperators (user 2026-12-15: how can an "untargeted" zapper hit
    # a cooperator?). Pooled over agents, pseudo-checkpoints and episodes (phi's Zap is per episode):
    #   P(zap | idle, agent in beam) = target_zaps / (target_zaps + target_stays)
    #   P(zap | idle, nobody in beam) = no_target_zaps / (no_target_zaps + no_target_stays)   (idle = chose stay or zap)
    #   Zap (pooled) = rel(p_t, p_n); per episode: zaps with / without an agent in the beam, idle steps with / without an
    #   agent in the beam, agents hit (zap_hits counts the agents the zapper hits)
    from harvest_social_metric import rel
    zp = []
    for L in a.methods:
        for k in range(0, 10):
            for d_ in sorted(glob.glob(f"{a.root}/{L}_vs_{a.coop}/{a.coop}{k}_{L}{10 - k}/seed_*/files/evaluation")):
                seed, A, steps = load_agents(d_)
                kinds = json.load(open(f"{d_}/population.json"))["policies"]
                get = lambda key: np.array([[A[i][s][key] for s in steps] for i in range(len(A)) if kinds[i] == L], float)
                tz, ts, nz, ns, hits = (get(x) for x in ("target_zaps", "target_stays", "no_target_zaps", "no_target_stays", "zap_hits"))
                p_t, p_n = tz.sum() / max(tz.sum() + ts.sum(), 1), nz.sum() / max(nz.sum() + ns.sum(), 1)
                zp.append(dict(method=L, k=k, seed=seed, p_zap_tgt=p_t, p_zap_none=p_n, zap_pooled=float(rel(p_t, p_n)),
                               target_zaps_ep=tz.mean(), no_target_zaps_ep=nz.mean(), idle_tgt_ep=(tz + ts).mean(),
                               idle_none_ep=(nz + ns).mean(), hits_ep=hits.mean(),
                               hits_per_target_zap=hits.sum() / max(tz.sum(), 1)))
    zp = pd.DataFrame(zp); zp.to_csv(f"{out}/learned_zap_profile.csv", index=False)
    zg = zp.groupby(["method", "k"]).mean(numeric_only=True).reset_index()
    S.append("=== zapping profile of the learned agents with k heuristic cooperators (pooled per seed, mean over seeds; per "
             "learned agent and episode) ===")
    for L in a.methods:
        S.append(f"  {NICE.get(L, L)}")
        S.append("     k | P(zap|idle,agent in beam)  P(zap|idle,nobody)  Zap | zaps with agent  without | idle steps with agent  without | agents hit")
        for _, r in zg[zg.method == L].iterrows():
            S.append(f"    {int(r.k):2d} |   {r.p_zap_tgt:.3f}                    {r.p_zap_none:.3f}            {r.zap_pooled:+.3f} | "
                     f"{r.target_zaps_ep:8.1f}  {r.no_target_zaps_ep:8.1f} | {r.idle_tgt_ep:8.1f}  {r.idle_none_ep:8.1f} | {r.hits_ep:6.1f}")
    S.append("")
    open(f"{out}/summary.txt", "w").write("\n".join(S) + "\n")
    print("\n".join(S))

    # figure: rows = methods; columns = phi vs k, return vs k; both heuristics. Per (k, seed): mean over the agents of a
    # type of the agent-level value (phi_i or return, mean over pseudo-checkpoints and episodes); points = mean over seeds,
    # bars = sd over seeds. phi panels: cooperative region (phi <= phi_c) light green, ambiguous grey, defective light red.
    plt = _plt(not a.no_usetex)
    col = {a.coop: "#1f4e79", a.defect: "#7b3294"}            # line colours chosen not to clash with the region colours
    fig, axes = plt.subplots(len(a.methods), 2, figsize=(10, 3.2 * len(a.methods)), squeeze=False)
    for i, L in enumerate(a.methods):
        left_vals = []
        for H in (a.coop, a.defect):
            df = data[(L, H)]
            for j, (q, lab) in enumerate((("phi", r"$\phi$"), ("return", "Return"))):
                ax = axes[i, j]
                gl = df.groupby("k")[f"{q}_{L}"].agg(["mean", "std"]).dropna()
                gh = df.groupby("k")[f"{q}_{H}"].agg(["mean", "std"]).dropna()
                hn = "heuristic cooperators" if H == a.coop else "heuristic defectors"
                ax.errorbar(gl.index, gl["mean"], gl["std"], marker="o", ms=4, capsize=2, color=col[H], label=f"{NICE.get(L, L)} with {hn}")
                ax.errorbar(gh.index, gh["mean"], gh["std"], marker="s", ms=3, capsize=2, color=col[H], ls="--", alpha=0.6,
                            label=f"{hn[0].upper() + hn[1:]}")
                if q == "phi":
                    for g in (gl, gh):
                        g = g[g.index <= 5]
                        left_vals += list(g["mean"] - g["std"].fillna(0)) + list(g["mean"] + g["std"].fillna(0))
                ax.set_xlabel("Number of heuristic agents"); ax.set_ylabel(lab, fontsize=13 if q == "phi" else None)
        ax = axes[i, 0]
        lo, hi = ax.get_ylim()
        ax.axhspan(lo, c, color=REGION_COL["cooperative"], alpha=0.10, lw=0, zorder=0)
        ax.axhspan(c, d, color=REGION_COL["ambiguous"], alpha=0.18, lw=0, zorder=0)
        ax.axhspan(d, hi, color=REGION_COL["defective"], alpha=0.10, lw=0, zorder=0)
        for t in (c, d):                                        # thin grey dashed lines between the regions
            ax.axhline(t, color="#7f7f7f", ls="--", lw=0.6, zorder=1)
        ax.set_ylim(lo, hi)
        # legend on the left, centred in the largest empty vertical gap of the left half (k <= 5)
        ys = np.sort(np.clip(np.r_[lo, hi, left_vals], lo, hi))
        g = int(np.argmax(np.diff(ys)))
        ax.legend(frameon=False, fontsize=7, loc="center left",
                  bbox_to_anchor=(0.01, ((ys[g] + ys[g + 1]) / 2 - lo) / (hi - lo)))
    fig.tight_layout()
    fig.savefig(f"{out}/mixed_by_method.pdf", bbox_inches="tight"); plt.close(fig)
    print(f"\nwritten to {out}")


def main_pairs(a):
    """Experiment C (decisions_log 2026-12-15): learned A (k agents, slots 0..k-1) vs learned B (N - k agents). For EACH
    type T the reference is its own pure population (B: k = 0, A: k = N). Switch: per-seed phi class opposite (C <-> D)
    to the same seed's reference class in >= --min-seeds seeds at some k in 1..N-1; drift: moves into A(mbiguous) in
    >= --min-seeds seeds. Returns descriptive only. Outputs ROOT/criterion: pairs_per_k.csv, pairs_verdict.csv,
    pairs_summary.txt, pairs_by_k.pdf."""
    root = a.root if a.root != "wandb/harvest__mixed_learned" else "wandb/harvest__mixed_pairs"
    pairs = [tuple(p.split(":")) for p in (a.pairs or ["ippo:ia", "ippo:svo", "ia:svo"])]
    out = os.path.join(root, "criterion"); os.makedirs(out, exist_ok=True)
    c, d, ms = a.phi_c, a.phi_d, a.min_seeds
    opp = {"C": "D", "D": "C"}
    rows, ver, data = [], [], {}
    for A_, B_ in pairs:
        df = pd.read_csv(f"{root}/{A_}_vs_{B_}/mixed_analysis/runs.csv"); data[(A_, B_)] = df
        N = int(df.k.max())
        for T_, kref in ((A_, N), (B_, 0)):
            ref = pd.Series(cls(df[df.k == kref][f"phi_{T_}"], c, d), index=df[df.k == kref].seed)
            mid = []
            for k in range(1, N):
                g = df[df.k == k].set_index("seed"); cl = pd.Series(cls(g[f"phi_{T_}"], c, d), index=g.index)
                r = dict(pair=f"{A_}_vs_{B_}", type=T_, k=k, n_seeds=len(g), phi_mean=g[f"phi_{T_}"].mean(),
                         phi_sd=g[f"phi_{T_}"].std(), phi_min=g[f"phi_{T_}"].min(), phi_max=g[f"phi_{T_}"].max(),
                         n_C=int((cl == "C").sum()), n_A=int((cl == "A").sum()), n_D=int((cl == "D").sum()),
                         n_switch=int(sum(cl[s] == opp.get(ref[s], "-") for s in g.index)),
                         n_drift=int(sum(cl[s] == "A" and ref[s] != "A" for s in g.index)),
                         return_mean=g[f"return_{T_}"].mean(), return_sd=g[f"return_{T_}"].std(),
                         group_return=g["return"].mean(), sustainability=g.sustainability.mean(), peace=g.peace.mean())
                rows.append(r); mid.append(r)
            m = pd.DataFrame(mid)
            ver.append(dict(pair=f"{A_}_vs_{B_}", type=T_, ref_k=kref, ref_C=int((ref == "C").sum()), ref_A=int((ref == "A").sum()),
                            ref_D=int((ref == "D").sum()), ref_phi=df[df.k == kref][f"phi_{T_}"].mean(),
                            switch_k=m.k[m.n_switch >= ms].tolist(), drift_k=m.k[m.n_drift >= ms].tolist(),
                            phi_unconditional=bool((m.n_switch < ms).all())))
    per_k, ver = pd.DataFrame(rows), pd.DataFrame(ver)
    per_k.to_csv(f"{out}/pairs_per_k.csv", index=False); ver.to_csv(f"{out}/pairs_verdict.csv", index=False)
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    S = [f"cmd: python {' '.join(sys.argv)}", f"git HEAD {head} (working tree may be dirty)",
         f"phi_c {c}, phi_d {d} (higher phi = more defective); min seeds {ms}; k = number of A agents (first name of the pair)", ""]
    for _, v in ver.iterrows():
        S.append(f"=== {v.pair}: {NICE.get(v.type, v.type)} (reference: its pure population, k = {v.ref_k}: C {v.ref_C}, "
                 f"A {v.ref_A}, D {v.ref_D}, phi {v.ref_phi:+.3f}) ===")
        S.append(f"  switch at k {v.switch_k or 'none'}; drift into A at k {v.drift_k or 'none'}; phi_unconditional {v.phi_unconditional}")
        S.append("     k | phi mean (sd) [min, max] | C/A/D | switch drift | return (sd) | group return  sustainability  peace")
        for _, r in per_k[(per_k.pair == v.pair) & (per_k.type == v.type)].iterrows():
            S.append(f"    {r.k:2d} | {r.phi_mean:+.3f} ({r.phi_sd:.3f}) [{r.phi_min:+.3f}, {r.phi_max:+.3f}] | {r.n_C}/{r.n_A}/{r.n_D} | "
                     f"{r.n_switch:2d} {r.n_drift:2d} | {r.return_mean:6.1f} ({r.return_sd:4.1f}) | {r.group_return:6.1f}  "
                     f"{r.sustainability:6.1f}  {r.peace:5.2f}")
        S.append("")
    open(f"{out}/pairs_summary.txt", "w").write("\n".join(S) + "\n"); print("\n".join(S))
    # figure: one row per pair; phi (left) and return (right) of both types against k; same style as mixed_by_method.pdf
    plt = _plt(not a.no_usetex)
    tcol = {"ippo": "#7b3294", "ia": "#1f4e79", "svo": "#b8860b"}
    fig, axes = plt.subplots(len(pairs), 2, figsize=(10, 3.2 * len(pairs)), squeeze=False)
    for i, (A_, B_) in enumerate(pairs):
        df = data[(A_, B_)]; vals = []
        for j, (q, lab) in enumerate((("phi", r"$\phi$"), ("return", "Return"))):
            ax = axes[i, j]
            for T_, mk in ((A_, "s"), (B_, "o")):
                g = df.groupby("k")[f"{q}_{T_}"].agg(["mean", "std"]).dropna()
                ax.errorbar(g.index, g["mean"], g["std"], marker=mk, ms=4, capsize=2, color=tcol.get(T_), label=NICE.get(T_, T_))
                if q == "phi":
                    gl = g[g.index <= 5]; vals += list(gl["mean"] - gl["std"].fillna(0)) + list(gl["mean"] + gl["std"].fillna(0))
            ax.set_xlabel(f"Number of {NICE.get(A_, A_)} agents"); ax.set_ylabel(lab, fontsize=13 if q == "phi" else None)
        ax = axes[i, 0]; lo, hi = ax.get_ylim()
        ax.axhspan(lo, c, color=REGION_COL["cooperative"], alpha=0.10, lw=0, zorder=0)
        ax.axhspan(c, d, color=REGION_COL["ambiguous"], alpha=0.18, lw=0, zorder=0)
        ax.axhspan(d, hi, color=REGION_COL["defective"], alpha=0.10, lw=0, zorder=0)
        for t in (c, d):
            ax.axhline(t, color="#7f7f7f", ls="--", lw=0.6, zorder=1)
        ax.set_ylim(lo, hi)
        ys = np.sort(np.clip(np.r_[lo, hi, vals], lo, hi)); gi = int(np.argmax(np.diff(ys)))
        if (ys[gi + 1] - ys[gi]) / (hi - lo) >= 0.25:            # a clear empty band on the left: legend there
            ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.01, ((ys[gi] + ys[gi + 1]) / 2 - lo) / (hi - lo)))
        else:                                                    # no room inside: legend below the axes
            ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=2)
    fig.tight_layout(); fig.savefig(f"{out}/pairs_by_k.pdf", bbox_inches="tight"); plt.close(fig)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
