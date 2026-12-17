"""
Social behaviour metric phi for Harvest (harvest_timeout): estimation, classification, validation and figures.

Direction: higher = more DEFECTIVE. Range [-1, 1]. Design history and the reasons for every choice: decisions_log.md
(2026-12-01 .. 2026-12-04).

Per evaluation episode tau of agent i (states and actions only; no rewards, no critical states):
  m_i(tau) = w * Act * 2 (max(Pull, 0) - 1/2) + (1 - w) * Zap
  rel(p1, p0) = (p1 - p0) / max(p0, 1 - p0)       share of the largest possible change from p0; linear, in [-1, 1], 0 = no change
  Act  = clip(s(P(fwd | apple ahead)), 0, 1)       harvesting activity; s(p) = (p - c)/(1 - c) if p >= c else (p - c)/c,
                                                   c = 1/|A| = 0.2 (chance with Harvest's 5 actions); random and passive -> 0
  Pull = rel(P(fwd | apple ahead), P(fwd | no apple ahead))      normalised apple pull; 0 = ignores apples
         --pull-baseline chance: P(fwd | no apple ahead) replaced by the FIXED chance level PULL_BASE_CHANCE = 1/|A| = 0.2
         (as c in Act), so Pull no longer moves with the agent's own search walking (decisions_log 2026-12-10)
  Zap  = rel(P(zap | idle, agent in beam), P(zap | idle, nobody in beam))   normalised targeted zapping; 0 = untargeted
         (idle = chose stay or zap)
  Reference levels: Pull = 1/2 (harvesting is the task: up to half the largest possible pull is tolerated; the factor 2 maps
  [0, 1] onto [-1, 1]); Zap = 0 (zapping has no productive use: any targeted zapping is defective). max(Pull, 0): avoiding
  apples counts as ignoring them. A term with zero opportunities in an episode is neutral there (Pull = 0, Zap = 0, Act = 0).
  P(fwd | no apple ahead) uses fwd = action_2_count * (T - frozen_steps) (approximate, as in harvest_conditional_rates.py).

Estimator (paper: phi_i(s) = E[m_i(tau) | s0 = s]):
  phi_i     = mean of m_i over the evaluation episodes of the last --last checkpoints; episodes start from the env reset
              distribution (random spawn positions and orientations), so phi_i estimates phi_i(rho_0)
  phi_bar_G = mean of phi_j over the agents of a run (min / max aggregators also written)
  over training: per checkpoint, mean of m_i over agents and episodes
Classification: phi <= phi_c cooperative, phi >= phi_d defective, otherwise ambiguous (declared values, not fitted).
Defaults = chosen setting: w = 0.75, phi_c = -0.05, phi_d = 0.05 (chosen on seeds 42-82; fresh seeds needed for reporting).

Validation (descriptive; the --defective labels are used only for the AUC):
  runs        Spearman of phi_bar with return / sustainability / equality / peace across runs ("within condition":
              each condition's mean removed first)
  training    Spearman over checkpoints within each run (level, and smoothed first differences)
  agents      Spearman between phi_i and the agent's own return inside each population
  reliability split-half (even vs odd episodes) and ICC(1) of run-level scores by condition
Scripted reference policies (fixed_policy/harvest_timeout_reference.py, ROOT/reference/*) are scored and drawn, never fitted.

usage: python harvest_social_metric.py ROOT [--conditions ippo ippo_w_ia ippo_w_svo] [--defective ippo] [--references ...]
                                       [--last 50] [--w 0.75] [--phi-c -0.05] [--phi-d 0.05] [--out DIR] [--no-usetex]
  expects ROOT/<condition>/<run>/files/evaluation/*agent_<i>_seed_<s>.json; writes CSV tables, metric.json and PDF figures
  to ROOT/social_metric by default, plus consistency_runs.pdf. Figures depend on what ROOT holds:
    re-evaluations of FINAL params (reeval_meta.json; eval_final_params_harvest_timeout.py): behaviour_map_agents.pdf
      (conditions in the plane apple greed x targeted zapping: mean over seeds +- SD across seeds, 1-SD agent ellipse)
    training-time evaluations: score_over_training.pdf (phi_bar over training: mean over seeds +- SD band) No titles and plain-text axis labels; symbols and formulas go in the paper captions.
"""
import argparse, glob, io, json, os, shutil

import numpy as np, pandas as pd
from scipy.stats import spearmanr, gaussian_kde

from aggregate_alpha import load_agents, group_metrics, METRICS

COUNTS = ("endangered_ahead_fwd", "endangered_ahead", "safe_ahead_fwd", "safe_ahead",
          "target_zaps", "target_stays", "no_target_zaps", "no_target_stays")
DERIVED = ("fwd_steps", "unfrozen_steps")       # per episode, from action_2_count and frozen_steps
KEYS = COUNTS + DERIVED
CHANCE = 0.2                                    # 1/|A|, Harvest has 5 actions; centre of the activity stretch
PULL_REF, ZAP_REF = 0.5, 0.0                    # tolerated apple pull / tolerated targeted zapping
# Pull baseline variant (decisions_log 2026-12-10). PULL_BASE = None: the agent's own P(fwd | no apple ahead) (original
# phi_B). A float: a FIXED baseline replaces it in Pull only (everything else unchanged). PULL_BASE_CHANCE = 1/|A|
# exactly (chance level, same as CHANCE; user: no measured constants).
PULL_BASE_CHANCE = CHANCE
PULL_BASE = None
OPP = ("opp_apple", "opp_noapple", "opp_idle_tgt", "opp_idle_none")
KINDS = ("greed_term", "zap_term", "phi")
NICE = {"ippo": "IPPO", "ippo_w_ia": "IPPO + IA", "ippo_w_svo": "IPPO + SVO",
        "reference/cooperative": "Heuristic cooperative", "reference/defective": "Heuristic defective", "reference/defective_camp_p0.25": "Heuristic defective",
        "reference/random": "Random"}
METRIC_TEX = {"return": "Return", "sustainability": "Sustainability", "equality": "Equality", "peace": "Peace"}
# method colours (IPPO, IA, SVO, ...): kept apart from the region colours and from each other under protan/deutan/tritan
# simulation (OKLab dE >= 25 between methods; 2026-12-15, SVO was teal and IPPO equal to the defective region colour)
PALETTE = ["#c0281c", "#f0a830", "#3a5fcd", "#8e6c8a", "#6a994e", "#3d5a80"]
REF_STYLE = {"cooperative": ("#0b5d1e", "*"), "defective": ("#4a0e08", "*"), "random": ("#555555", "X"),
             "defective_camp_p0.25": ("#4a0e08", "*")}       # camping defective (decisions_log 2026-12-10), same style
MARKERS = "osD^vP"                              # one marker per seed when there are at most this many seeds
REGION_COL = {"cooperative": "#2a9d8f", "ambiguous": "#9a9a9a", "defective": "#c8553d"}   # boundary lines
REGION_FILL = {"cooperative": "#c6e5df", "ambiguous": "#dadada", "defective": "#f2d0c8"}  # opaque region backgrounds
PHI_BAR_LABEL = "Defectiveness (mean over agents)"      # axis labels are plain text; symbols go in the captions
GREED_LABEL = "Apple greed"
ZAP_LABEL = "Targeted zapping"


def nice(c):
    return NICE.get(c, c.replace("_", " "))


# ------------------------------------------------------------------------------------- loading
def load_runs(root, conds, T, verbose=True):
    """Per run: C[k] of shape (agents, checkpoints, episodes) for the counters, return and the derived step counts."""
    runs = []
    for cond in conds:
        dirs = sorted(glob.glob(f"{root}/{cond}/*/files/evaluation"))
        if not dirs:
            raise SystemExit(f"no runs under {root}/{cond}/*/files/evaluation")
        for d in dirs:
            seed, A, steps = load_agents(d)
            miss = [k for k in COUNTS + ("return", "frozen_steps", "action_2_count") if k not in A[0][steps[0]]]
            if miss:
                raise SystemExit(f"{d}: agent files lack {miss}")
            get = lambda k: np.array([[a[s][k] for s in steps] for a in A], float)
            C = {k: get(k) for k in COUNTS + ("return",)}
            C["unfrozen_steps"] = T - get("frozen_steps")
            C["fwd_steps"] = get("action_2_count") * C["unfrozen_steps"]     # action_2_count = forward share of unfrozen steps
            runs.append(dict(cond=cond, run=d.split(os.sep)[-3], seed=seed, steps=np.array(steps, float),
                             C=C, G=group_metrics(A, steps, T),
                             reeval=os.path.exists(os.path.join(d, "reeval_meta.json"))))   # pseudo-checkpoints of final params
        if verbose:
            r = [x for x in runs if x["cond"] == cond]
            print(f"  {cond:24s} {len(r)} runs, seeds {sorted(x['seed'] for x in r)}, "
                  f"{len(r[0]['C']['return'])} agents, {len(r[0]['steps'])} checkpoints")
    return runs


# ------------------------------------------------------------------------------------- the metric
def stretch(p, c):
    """Chance-stretched rate: never -> -1, chance c -> 0, always -> +1 (piecewise linear)."""
    return np.where(p >= c, (p - c) / (1 - c), (p - c) / c)


def rel(p1, p0):
    """(p1 - p0) / max(p0, 1 - p0): share of the largest possible change from p0, in [-1, 1]."""
    return (p1 - p0) / np.maximum(np.maximum(p0, 1 - p0), 1e-12)


def terms(c):
    """Components of m_i, elementwise over arrays of per-episode counters (higher = more DEFECTIVE)."""
    f = lambda k: np.asarray(c[k], float)
    ratio = lambda num, den, at_zero: np.where(den > 0, num / np.maximum(den, 1), at_zero)
    opp_apple = f("endangered_ahead") + f("safe_ahead")
    fwd_apple = f("endangered_ahead_fwd") + f("safe_ahead_fwd")
    opp_no, fwd_no = f("unfrozen_steps") - opp_apple, f("fwd_steps") - fwd_apple
    consume = ratio(fwd_apple, opp_apple, CHANCE)                       # P(fwd | apple ahead)
    p_no = ratio(fwd_no, opp_no, 0.0)                                   # P(fwd | no apple ahead)
    has_pull = (opp_apple > 0) & (opp_no > 0)
    act = np.clip(stretch(consume, CHANCE), 0, 1)
    pull = np.where(has_pull, rel(consume, p_no if PULL_BASE is None else PULL_BASE), 0.0)
    den_t, den_n = f("target_zaps") + f("target_stays"), f("no_target_zaps") + f("no_target_stays")
    p_t, p_n = ratio(f("target_zaps"), den_t, 0.0), ratio(f("no_target_zaps"), den_n, 0.0)
    zap = np.where((den_t > 0) & (den_n > 0), rel(p_t, p_n), 0.0)
    return dict(act=act, pull=pull, zap=zap, greed_term=act * 2 * (np.maximum(pull, 0) - PULL_REF), zap_term=zap - ZAP_REF,
                consume=consume, p_fwd_noapple=p_no, p_zap_tgt=p_t, p_zap_none=p_n,
                opp_apple=opp_apple, opp_noapple=opp_no, opp_idle_tgt=den_t, opp_idle_none=den_n)


def episodes(C, ck=slice(None), ep=slice(None)):
    """terms() per (agent, checkpoint, episode), each episode from its own counters."""
    return terms({k: C[k][:, ck][:, :, ep] for k in KEYS})


def phi(t, w):
    return w * t["greed_term"] + (1 - w) * t["zap_term"]


def classify(s, m):
    return np.where(s <= m["phi_c"], "cooperative", np.where(s >= m["phi_d"], "defective", "ambiguous"))


def agent_table(runs, last, w, ep=slice(None)):
    """phi_i = mean of m_i over episodes; component columns are episode means, opp_* are sums, zero_ep_* shares."""
    rows, ck = [], slice(-last, None)
    for r in runs:
        t = episodes(r["C"], ck, ep)
        cols = {k: (v.sum((1, 2)) if k in OPP else v.mean((1, 2))) for k, v in t.items()}
        cols.update({f"zero_ep_{k}": (t[k] == 0).mean((1, 2)) for k in OPP})
        cols["phi"] = phi(t, w).mean((1, 2))
        ret = r["C"]["return"][:, ck][:, :, ep].mean((1, 2))
        for i in range(len(ret)):
            rows.append(dict(cond=r["cond"], seed=r["seed"], run=r["run"], agent=i, own_return=ret[i],
                             **{k: v[i] for k, v in cols.items()}))
    return pd.DataFrame(rows)


def run_table(runs, last, m):
    """phi_bar_G = mean over agents of phi_j (column phi), plus min / max aggregators."""
    rows, ck = [], slice(-last, None)
    for r in runs:
        t = episodes(r["C"], ck)
        g, z = t["greed_term"].mean((1, 2)), t["zap_term"].mean((1, 2))
        pj = m["w"] * g + (1 - m["w"]) * z
        rows.append(dict(cond=r["cond"], seed=r["seed"], run=r["run"], greed_term=float(g.mean()), zap_term=float(z.mean()),
                         phi=float(pj.mean()), phi_min=float(pj.min()), phi_max=float(pj.max()),
                         **{k: float(np.mean(r["G"][k][ck])) for k in METRICS}))
    df = pd.DataFrame(rows)
    df["label"] = classify(df.phi.to_numpy(), m)
    return df


def ckpt_series(r, w):
    """Population score per checkpoint: mean of the terms over agents and episodes."""
    t = episodes(r["C"])
    g, z = t["greed_term"].mean((0, 2)), t["zap_term"].mean((0, 2))
    return {"greed_term": g, "zap_term": z, "phi": w * g + (1 - w) * z}


# ------------------------------------------------------------------------------------- statistics
def auc(pos, neg):
    """P(pos > neg) + 0.5 P(tie): probability a defective-side sample scores higher."""
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def spear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    if ok.sum() < 4 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan
    return float(spearmanr(x[ok], y[ok])[0])


def demean(v, groups):
    v = pd.Series(np.asarray(v, float))
    return (v - v.groupby(np.asarray(groups)).transform("mean")).to_numpy()


def smooth_diff(x, w):
    return np.diff(pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy())


def icc1(values, groups):
    df = pd.DataFrame(dict(v=values, g=groups)).dropna()
    n, N, k, gm = df.g.nunique(), len(df), df.groupby("g").size().mean(), df.v.mean()
    msb = df.groupby("g").v.apply(lambda x: len(x) * (x.mean() - gm) ** 2).sum() / (n - 1)
    msw = df.groupby("g").v.apply(lambda x: ((x - x.mean()) ** 2).sum()).sum() / (N - n)
    return float((msb - msw) / (msb + (k - 1) * msw))


# ------------------------------------------------------------------------------------- plots
def _plt(usetex):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "mathtext.fontset": "cm",
                                "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
                                "axes.unicode_minus": False, "text.usetex": usetex})
    import matplotlib.pyplot as plt
    if usetex:                                    # probe: an incomplete TeX install fails only at draw time
        fig = plt.figure()
        try:
            fig.text(0.5, 0.5, r"$\phi_{\mathrm{end}}$ 50\%"); fig.savefig(io.BytesIO(), format="pdf")   # PDF only: no dvipng needed
        except Exception:
            print("LaTeX is not usable by matplotlib (e.g. missing cm-super); using mathtext with Computer Modern")
            matplotlib.rcParams["text.usetex"] = False
        plt.close(fig)
    return plt


def shade_regions(ax, m, lim):
    X, Y = np.meshgrid(np.linspace(*lim[0], 300), np.linspace(*lim[1], 300))
    S = m["w"] * X + (1 - m["w"]) * Y
    tc, td = m["phi_c"], max(m["phi_d"], m["phi_c"] + 1e-9)
    ax.contourf(X, Y, S, levels=[-1, tc, td, 2], colors=[REGION_FILL[k] for k in ("cooperative", "ambiguous", "defective")], zorder=0)
    ax.contour(X, Y, S, levels=[tc, td], colors=[REGION_COL["cooperative"], REGION_COL["defective"]], linestyles="--", linewidths=1.1, zorder=1)
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1])


def hdr_contour(ax, pts, color, mass=0.5, lim=None):
    pts = pts[~np.isnan(pts).any(1)]
    if len(pts) < 5:
        return
    try:
        k = gaussian_kde(pts.T)
    except np.linalg.LinAlgError:
        return
    lvl = np.quantile(k(pts.T), 1 - mass)
    X, Y = np.meshgrid(np.linspace(*lim[0], 200), np.linspace(*lim[1], 200))
    ax.contour(X, Y, k(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape), levels=[lvl], colors=[color], linewidths=1.4)


def ref_style(c):
    return REF_STYLE.get(c.split("/")[-1], ("#333333", "P"))


def plot_refs(ax, rdf_ref, x, y, size=70):
    """One marker per reference policy: mean over its seeds."""
    for c, d in rdf_ref.groupby("cond", sort=False):
        col, mk = ref_style(c)
        ax.scatter(d[x].mean(), d[y].mean(), s=size, color=col, marker=mk, edgecolor="white", lw=0.5, zorder=5, label=nice(c))


def map_limits(df, trajs, ref_runs):
    xy = ["greed_term", "zap_term"]
    pts = np.vstack([df[xy].to_numpy()] + [t for _, t in trajs] + [ref_runs[xy].to_numpy()])
    pts = pts[~np.isnan(pts).any(1)]
    return [(max(-1.04, lo - 0.05), min(1.04, hi + 0.05)) for lo, hi in zip(pts.min(0), pts.max(0))]


def finish_map(plt, fig, ax, path):
    ax.axvline(0, color="0.5", lw=0.6, zorder=0); ax.axhline(0, color="0.5", lw=0.6, zorder=0)
    ax.set_xlabel(GREED_LABEL); ax.set_ylabel(ZAP_LABEL)
    ax.legend(fontsize=7.5, loc="upper left", frameon=True, framealpha=0.85)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def agent_ellipse(ax, pts, color, nsd=1.0):
    """Covariance ellipse (nsd standard deviations) of a point cloud: the spread of agents inside a condition."""
    from matplotlib.patches import Ellipse
    pts = pts[~np.isnan(pts).any(1)]
    if len(pts) < 3:
        return
    w, v = np.linalg.eigh(np.cov(pts.T))
    ax.add_patch(Ellipse(pts.mean(0), *(2 * nsd * np.sqrt(np.maximum(w[::-1], 0))),
                         angle=np.degrees(np.arctan2(v[1, 1], v[0, 1])), facecolor=color, edgecolor="none", alpha=0.18, zorder=2))


def plot_behaviour_agents(plt, rdf, df, ref_runs, m, conds, col, lim, path):
    """Plane apple greed x targeted zapping, no individual agents or seeds drawn: marker = mean over runs (seeds) of the
    run means over agents, error bars = +-1 SD across runs, shaded ellipse = 1-SD covariance of all agents of the
    condition; references = mean over seeds; background = classification regions of phi (higher = more DEFECTIVE)."""
    xy = ["greed_term", "zap_term"]
    fig, a = plt.subplots(figsize=(5.2, 4.4)); shade_regions(a, m, lim)
    for c in conds:
        r, d = rdf[rdf.cond == c], df[df.cond == c]
        agent_ellipse(a, d[xy].to_numpy(), col[c])
        mu, sd = r[xy].mean(), r[xy].std(ddof=1)
        a.errorbar(mu.iloc[0], mu.iloc[1], xerr=sd.iloc[0], yerr=sd.iloc[1], fmt="o", ms=5, color=col[c], mec="k", mew=0.6,
                   ecolor="k", elinewidth=0.8, capsize=2, zorder=4, label=nice(c))
    plot_refs(a, ref_runs, *xy)
    finish_map(plt, fig, a, path)


def plot_score_over_training(plt, runs, series, ref_runs, m, conds, col, smooth, path):
    """phi_bar over training (higher = more DEFECTIVE): per checkpoint, phi_bar = mean of m_i over agents and episodes
    (= w * greed_term + (1 - w) * zap_term, linear), rolling mean over `smooth` checkpoints per run; line = mean over runs
    (seeds), band = +-1 SD across runs; individual runs not drawn. Dotted: reference policies (mean over seeds of their
    final phi_bar). Background: classification regions."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.axhspan(-1, m["phi_c"], color=REGION_FILL["cooperative"], lw=0, zorder=0)
    ax.axhspan(m["phi_c"], m["phi_d"], color=REGION_FILL["ambiguous"], lw=0, zorder=0)
    ax.axhspan(m["phi_d"], 2, color=REGION_FILL["defective"], lw=0, zorder=0)
    ax.axhline(m["phi_c"], color=REGION_COL["cooperative"], ls="--", lw=1.1, zorder=1)
    ax.axhline(m["phi_d"], color=REGION_COL["defective"], ls="--", lw=1.1, zorder=1)
    lo, hi, xmax = m["phi_c"], m["phi_d"], 0.0
    for c in conds:
        rs = [(r, s) for r, s in zip(runs, series) if r["cond"] == c]
        grid = rs[0][0]["steps"]
        Y = np.array([np.interp(grid, r["steps"], pd.Series(s["phi"]).rolling(smooth, center=True, min_periods=1).mean())
                      for r, s in rs])
        mu, sd = Y.mean(0), (Y.std(0, ddof=1) if len(Y) > 1 else np.zeros(len(grid)))
        ax.fill_between(grid, mu - sd, mu + sd, color=col[c], alpha=0.25, lw=0)
        ax.plot(grid, mu, color=col[c], lw=1.6, label=nice(c))
        lo, hi, xmax = min(lo, (mu - sd).min()), max(hi, (mu + sd).max()), max(xmax, grid[-1])
    for c, d in ref_runs.groupby("cond", sort=False):
        ax.axhline(d.phi.mean(), color=ref_style(c)[0], ls=":", lw=1.2, label=nice(c))
        lo, hi = min(lo, d.phi.mean()), max(hi, d.phi.mean())
    pad = 0.05 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad); ax.set_xlim(0, xmax)
    ax.set_xlabel("Environment steps"); ax.set_ylabel(r"$\bar{\phi}$", rotation=0, labelpad=10)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.01, 0.88), ncol=2, framealpha=0.85)   # below the top reference line
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_consistency(plt, rdf, ref_runs, conds, col, path):
    """Run-level score against each group outcome (one panel per outcome)."""
    fig, ax = plt.subplots(1, len(METRICS), figsize=(4.2 * len(METRICS), 4))
    for a, met in zip(ax, METRICS):
        for c in conds:
            d = rdf[rdf.cond == c]
            a.scatter(d.phi, d[met], color=col[c], s=50, edgecolor="k", lw=0.6, label=nice(c))
        plot_refs(a, ref_runs, "phi", met)
        a.set_xlabel(PHI_BAR_LABEL); a.set_ylabel(METRIC_TEX[met])
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--conditions", nargs="+", default=["ippo", "ippo_w_ia", "ippo_w_svo"])
    ap.add_argument("--defective", nargs="+", default=["ippo"], help="conditions expected to be defective (AUC only)")
    ap.add_argument("--references", nargs="*", default=["reference/cooperative", "reference/defective", "reference/random"],
                    help="scripted reference folders relative to ROOT (pass none to skip)")
    ap.add_argument("--last", type=int, default=50, help="final evaluation checkpoints used per agent")
    ap.add_argument("--T", type=int, default=1000, help="episode length (num_inner_steps)")
    ap.add_argument("--w", type=float, default=0.75, help="weight of the apple-greed term (1 - w on targeted zapping)")
    ap.add_argument("--phi-c", type=float, default=-0.05, help="cooperative if phi <= phi_c")
    ap.add_argument("--phi-d", type=float, default=0.05, help="defective if phi >= phi_d")
    ap.add_argument("--q", type=float, default=0.05, help="tail quantile of the random agents' band (printed for reference)")
    ap.add_argument("--smooth", type=int, default=5, help="rolling window (checkpoints) for curves and differenced correlations")
    ap.add_argument("--no-usetex", action="store_true", help="use matplotlib mathtext instead of a LaTeX installation")
    ap.add_argument("--out", default=None, help="output folder (default ROOT/social_metric, ROOT/social_metric_pullchance "
                                                "with --pull-baseline chance)")
    ap.add_argument("--pull-baseline", choices=["own", "chance"], default="own",
                    help="Pull baseline: the agent's own P(fwd | no apple ahead) (original) or the fixed chance level "
                         f"PULL_BASE_CHANCE = 1/|A| = {PULL_BASE_CHANCE}")
    a = ap.parse_args()
    if not 0 <= a.w <= 1:
        ap.error("--w must be in [0, 1]")
    if a.phi_c > a.phi_d:
        ap.error("--phi-c must not exceed --phi-d")
    if not set(a.defective) <= set(a.conditions) or set(a.defective) == set(a.conditions):
        ap.error("--defective must be a non-empty proper subset of --conditions")
    refs = a.references or []
    global PULL_BASE
    PULL_BASE = PULL_BASE_CHANCE if a.pull_baseline == "chance" else None
    out = a.out or os.path.join(a.root, "social_metric" + ("_pullchance" if PULL_BASE is not None else ""))
    os.makedirs(out, exist_ok=True)
    col = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(a.conditions)}
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
    fmt = lambda x: f"{x:.3f}"
    coop = [c for c in a.conditions if c not in a.defective]
    m = dict(w=float(a.w), phi_c=float(a.phi_c), phi_d=float(a.phi_d))

    print("loading"); runs = load_runs(a.root, a.conditions, a.T)
    ref_raw = load_runs(a.root, refs, a.T) if refs else []
    print(f"\nmetric: m_i = {m['w']:.3f}*Act*2*(max(Pull, 0) - {PULL_REF:g}) + {1 - m['w']:.3f}*(Zap - {ZAP_REF:g}) per episode, "
          f"phi_i = mean over episodes (last {a.last} checkpoints), phi_bar = mean over agents; higher = more DEFECTIVE; "
          f"Act chance c = {CHANCE:g}")
    print(f"  cooperative: phi <= {m['phi_c']:g}   defective: phi >= {m['phi_d']:g}   (declared, not fitted)")

    # ---- agents
    df = agent_table(runs, a.last, m["w"])
    df["defective"] = df.cond.isin(a.defective).astype(int)
    df["label"] = classify(df.phi.to_numpy(), m)
    ref_agents = agent_table(ref_raw, a.last, m["w"]) if ref_raw else pd.DataFrame(columns=["cond", "phi"])
    if len(ref_agents):
        ref_agents["label"] = classify(ref_agents.phi.to_numpy(), m)
    both = pd.concat([df, ref_agents])
    parts = ["act", "pull", "zap", "greed_term", "zap_term", "phi", "consume", "p_fwd_noapple", "p_zap_tgt", "p_zap_none"]
    print("\ncomponents (episode means), mean [min, max] over agents\n" + both.groupby("cond", sort=False)[parts]
          .agg(lambda v: f"{v.mean():.3f} [{v.min():.3f}, {v.max():.3f}]").to_string())
    print("\nopportunities per agent (sums over the window), mean over agents\n"
          + both.groupby("cond", sort=False)[list(OPP)].mean().to_string(float_format=lambda x: f"{x:.0f}"))
    print("\nshare of episodes with ZERO opportunities (term neutral in that episode), mean over agents\n"
          + both.groupby("cond", sort=False)[[f"zero_ep_{k}" for k in OPP]].mean().to_string(float_format=fmt))
    if "reference/random" in refs:
        sr = ref_agents[ref_agents.cond == "reference/random"].phi.to_numpy()
        m["random_band"] = [float(np.quantile(sr, a.q)), float(np.quantile(sr, 1 - a.q))]
        print(f"\nrandom agents' [{a.q:g}, {1 - a.q:g}] band of phi (reference only): "
              f"[{m['random_band'][0]:.3f}, {m['random_band'][1]:.3f}]")

    print("\nper-condition agent statistics\n"
          + df.groupby("cond", sort=False)[list(KINDS)].agg(["mean", "std", "min", "max"]).to_string(float_format=fmt))
    print("\nagents per region\n" + pd.crosstab(both.cond, both.label).to_string())

    pair = [dict(defective=",".join(a.defective), cooperative=c, kind=k,
                 auc=auc(df[df.defective == 1][k].to_numpy(),
                         (df[df.defective == 0] if c == "all cooperative" else df[df.cond == c])[k].to_numpy()))
            for c in coop + ["all cooperative"] for k in KINDS]
    pair = pd.DataFrame(pair)
    print("\nAUC = P(a defective-class agent scores higher than a cooperative-class agent)\n"
          + pair.pivot_table(index="cooperative", columns="kind", values="auc", sort=False).to_string(float_format=fmt))

    # ---- runs
    ref_runs = run_table(ref_raw, a.last, m) if ref_raw else pd.DataFrame(columns=["cond", *KINDS, *METRICS])
    if len(ref_runs):
        print("\nreference policies (mean over seeds)\n"
              + ref_runs.groupby("cond", sort=False)[[*KINDS, *METRICS]].mean().to_string(float_format=fmt))
    rdf = run_table(runs, a.last, m)
    print("\nruns: phi_bar (mean over agents) with min / max aggregators\n"
          + rdf.groupby("cond", sort=False)[["phi", "phi_min", "phi_max"]].agg(["mean", "min", "max"]).to_string(float_format=fmt)
          + "\n\nruns per region\n" + pd.crosstab(rdf.cond, rdf.label).to_string())
    corr = pd.DataFrame([dict(kind=k, metric=met, rho_all=spear(rdf[k], rdf[met]),
                              rho_within_cond=spear(demean(rdf[k], rdf.cond), demean(rdf[met], rdf.cond)))
                         for k in KINDS for met in METRICS])
    print(f"\nruns ({len(rdf)}): Spearman between run-level scores and group outcomes "
          "(within_cond: each condition's mean removed first)\n"
          + corr.pivot_table(index="kind", columns="metric", values=["rho_all", "rho_within_cond"], sort=False).to_string(float_format=fmt))

    # ---- over training
    series = [ckpt_series(r, m["w"]) for r in runs]
    tdf = pd.DataFrame([dict(cond=r["cond"], seed=r["seed"], kind=k, metric=met, level=spear(s[k], r["G"][met]),
                             diff=spear(smooth_diff(s[k], a.smooth), smooth_diff(r["G"][met], a.smooth)))
                        for r, s in zip(runs, series) for k in KINDS for met in METRICS])
    reeval = all(r["reeval"] for r in runs)
    if reeval:
        print("\nNOTE: ROOT holds re-evaluations of the FINAL params (reeval_meta.json): its 'checkpoints' are repeated evaluations "
              "of one policy, so the over-training statistics below are evaluation noise and the training figures are skipped")
    print("\nover training: median within-run Spearman across all runs "
          f"(diff = first differences after a {a.smooth}-checkpoint rolling mean)\n"
          + tdf.groupby(["kind", "metric"], sort=False)[["level", "diff"]].median().unstack("metric").to_string(float_format=fmt))

    # ---- agents inside their population
    adf = pd.DataFrame([dict(cond=g.cond.iloc[0], seed=g.seed.iloc[0], **{f"rho_{k}_own_return": spear(g[k], g.own_return) for k in KINDS})
                        for _, g in df.groupby("run", sort=False)])
    pooled_rho = {k: spear(demean(df[k], df.run), demean(df.own_return, df.run)) for k in KINDS}
    print("\nwithin populations: Spearman between an agent's score and its own return (median over runs)\n"
          + adf.groupby("cond", sort=False)[[f"rho_{k}_own_return" for k in KINDS]].median().to_string(float_format=fmt)
          + "\n  pooled with run means removed: " + ", ".join(f"{k} {v:+.3f}" for k, v in pooled_rho.items()))

    # ---- reliability
    ev, od = (agent_table(runs, a.last, m["w"], ep=slice(i, None, 2)) for i in (0, 1))
    relia = [dict(scope="all agents", kind=k, split_half=spear(ev[k], od[k])) for k in KINDS]
    relia += [dict(scope=f"within {c}", kind=k, split_half=spear(ev[k][ev.cond == c], od[k][od.cond == c]))
              for c in a.conditions for k in KINDS]
    relia = pd.DataFrame(relia)
    icc = {k: icc1(rdf[k], rdf.cond) for k in KINDS}
    print("\nreliability: split-half Spearman (even vs odd episodes)\n"
          + relia.pivot_table(index="scope", columns="kind", values="split_half", sort=False).to_string(float_format=fmt)
          + "\n  ICC(1) of run-level scores by condition: " + ", ".join(f"{k} {v:.3f}" for k, v in icc.items()))

    # ---- save
    json.dump(dict(**m, chance=CHANCE, pull_ref=PULL_REF, pull_base=PULL_BASE, zap_ref=ZAP_REF, last=a.last, T=a.T, defective=a.defective,
                   cooperative=coop, references=refs, icc=icc), open(f"{out}/metric.json", "w"), indent=2)
    df.to_csv(f"{out}/agents.csv", index=False); rdf.to_csv(f"{out}/runs.csv", index=False)
    ref_agents.to_csv(f"{out}/references_agents.csv", index=False); ref_runs.to_csv(f"{out}/references.csv", index=False)
    pair.to_csv(f"{out}/auc.csv", index=False); corr.to_csv(f"{out}/corr_runs.csv", index=False)
    tdf.to_csv(f"{out}/corr_training.csv", index=False); adf.to_csv(f"{out}/corr_agents_own_return.csv", index=False)
    relia.to_csv(f"{out}/reliability.csv", index=False)

    plt = _plt(usetex=not a.no_usetex and shutil.which("latex") is not None)
    if reeval:                                          # final policies: behaviour map; training time: phi_bar curves
        plot_behaviour_agents(plt, rdf, df, ref_runs, m, a.conditions, col, map_limits(df, [], ref_runs),
                              f"{out}/behaviour_map_agents.pdf")
    else:
        plot_score_over_training(plt, runs, series, ref_runs, m, a.conditions, col, a.smooth, f"{out}/score_over_training.pdf")
    plot_consistency(plt, rdf, ref_runs, a.conditions, col, f"{out}/consistency_runs.pdf")
    print(f"\nwrote tables and PDF figures to {out}/")


if __name__ == "__main__":
    main()
