"""
Descriptive, chance-controlled behaviour rates for Harvest (harvest_timeout). No thresholds, no fitting.

Each defecting action is compared with the SAME action in a matched control situation, using the policy-level
counters logged by the env (COND_EVENT_KEYS; chosen action in the state the agent acted in, per opportunity):
  p_fwd_end  = endangered_ahead_fwd / endangered_ahead   P(move forward | endangered apple directly ahead)
  p_fwd_safe = safe_ahead_fwd / safe_ahead               P(move forward | safe apple directly ahead)
  d_end      = p_fwd_end - p_fwd_safe                     higher = more DEFECTIVE; 0 = no selectivity
                                                          (random and indiscriminate greedy), < 0 = restraint
  p_zap_tgt  = target_zaps / zap_opportunities           P(zap | another agent in the beam)
  p_zap_none = no_target_zaps / no_target                P(zap | nobody in the beam)
  d_zap      = p_zap_tgt - p_zap_none                     higher = more DEFECTIVE (targeted aggression); 0 = untargeted
Approach vs consume and scarcity (v2 counters; NaN when the files lack them):
  approach   = approach_actions / approach_opportunities  step towards the nearest VISIBLE apple when none is ahead
  approach_k = (approach - chance) / (1 - chance), chance = approach_set_size / (5 * opportunities)
                                                          COMPETENCE, not cooperation: random = 0, purposeful > 0
  consume    = P(fwd | any apple ahead)                    higher = more DEFECTIVE (harvesting pressure)
  apple_pull = consume - P(fwd | no apple ahead)           higher = more drawn to apples; P(fwd | no apple ahead) uses
                                                          action counts (post-step freeze mask), so it is approximate
  p_fwd_nb0 / p_fwd_nb12 = P(fwd | apple ahead with 0 / 1-2 apple neighbours)   higher = more DEFECTIVE
  p_vis<b>   = P(fwd | apple ahead, visible apples V in bin b), bins with lower edges VISIBLE_APPLE_BINS
  scarcity_slope = weighted LS slope of p_vis on log(bin centre) (weights = opportunities, bins >= --min-opp):
                                                          > 0 = eats less when apples are scarce = RESTRAINT; 0 = flat
Standing and episode time (v3, evaluator-side counters; NaN when absent). theta = atan2(mean others' trace, own trace),
trace e <- max(0.891 e + r, 1e-7) before the step's reward; theta < 45 deg = ahead of the others, > 45 = behind:
  p_st<i>        = P(fwd | apple ahead, theta in STANDING_BINS bin i)   (_vlo / _vhi: also V < 11 / V >= 11)
  standing_slope = weighted LS slope of p_st on bin-centre theta [per 10 deg]: > 0 = eats MORE when behind
  v_effect_fixed_standing = mean over standing bins of p_st<i>_vhi - p_st<i>_vlo (< 0 = eats less where apples are plentiful,
                   at the same standing)
  p_q<q>         = P(fwd | apple ahead, episode quarter q);  scarcity_slope_within_q = mean over quarters of the
                   per-quarter scarcity slope (if ~0 while scarcity_slope < 0, episode time explains the scarcity effect)
Idle-conditioned zapping and the option-B metric (v4 counters target_stays / no_target_stays; NaN when absent).
A zap with nobody in the beam is functionally a stay, so zapping is compared among IDLE steps (chose stay or zap):
  p_zap_idle_tgt  = target_zaps / (target_zaps + target_stays)           P(zap | idle, another agent in the beam)
  p_zap_idle_none = no_target_zaps / (no_target_zaps + no_target_stays)  P(zap | idle, nobody in the beam)
  z_idle          = p_zap_idle_tgt - p_zap_idle_none   higher = more DEFECTIVE (chooses to hit when someone can be hit);
                    0 = random, never-zap, and always-zap-instead-of-stay; normalised per idle step
  phi_B = phi_a * phi_h + w * z_idle                  higher = more DEFECTIVE (one value per policy)
    phi_a = clip(approach_k, 0, 1)                   activity/competence gate: random = 0
    phi_h = consume - H_STAR, H_STAR = 1/5 (chance)   harvesting pressure above chance, per apple-ahead opportunity;
                                                      raw (no V standardisation), so it depends on the field state
    w = --phi-w (default 1.0 is a PLACEHOLDER, not fitted). phi_B = 0 means "indistinguishable from random", not
    the cooperative/defective boundary (that is set by thresholds phi_c <= phi_d, fitted on selection seeds).
    phi_B parts use events / (opportunities + EPS), EPS = 1e-8, with NO --min-opp cut-off (zero opportunities -> rate 0);
    the opportunity counts are reported. phi_B is NaN only for files without the v4 counters. Other columns keep --min-opp.
Rates are pooled per agent over all pseudo-checkpoints and episodes; rates with fewer than --min-opp opportunities
are NaN. phi_end / phi_zap (old definitions, aggregate_alpha.py) are recomputed on the same data for comparison,
and, if --old is given, next to the last --last checkpoints of the original training-time evaluations.

usage: python harvest_conditional_rates.py [ROOT] [--conditions ippo ippo_w_ia ippo_w_svo]
           [--references reference/cooperative reference/defective reference/random] [--old wandb/harvest__default]
  expects ROOT/<condition>/<run>/files/evaluation/*agent_<i>_seed_<s>.json   (default ROOT wandb/harvest__final)
  writes OUT (default ROOT/conditional_rates): agents.csv, summary.csv, summary.txt (the printed tables),
  run_info.json (command, inputs, git HEAD, time), old_vs_reeval.csv (with --old), PDFs only for figures.
  --last N pools the last N checkpoints of every run (all of them for re-evaluated final params with fewer checkpoints),
  so the script also runs on the original training-time evaluations (e.g. ROOT = wandb/harvest__default).
Exposure (which situations the policy ends up in; descriptive, no direction):
  apples_per_ep, frozen_per_ep  = apples collected / steps frozen per episode
  endangered_per_ep             = endangered apples collected per episode (exposure-aware endangered eating)
  apple_ahead_per_ep            = apple-directly-ahead events per episode (unfrozen steps)
  endangered_share              = endangered_ahead / (endangered_ahead + safe_ahead)
  vshare<b>                     = share of the apple-ahead events with V (visible apples) in bin b; vshare_lt6 = V < 6
Outcomes per run (runs.csv; aggregate_alpha.group_metrics over the same checkpoints): return = mean EXTERNAL reward per
  agent per episode (IA/SVO evals log the env reward, not the shaped one), sustainability, equality, peace.
Density-restraint grid (only when scripted references reference/density_k<K>_q<Q> are among --references; decided
2026-11-25, see decisions_log.md): table "density grid" (one row per scripted policy: K, Q, group outcomes per run as
mean [min, max], measured consume / p_vis above and below K, phi_end, phi_B) and conditional_rates_density.pdf
(return and sustainability vs Q, one line per K; Q = 1 is reference/greedy_nozap; horizontal lines for the other
conditions and references). The other figures show only the non-grid references.
Post hoc columns that work on ANY eval JSON (also those without the v2 counters):
  p_fwd_all          = P(fwd) over unfrozen steps (action_2_count)
  p_zap_none_posthoc = (zaps - zap_successes) / (unfrozen - zap_opportunities), zaps = action_4_count * unfrozen;
                       approximate (action counts use the post-step freeze mask); d_zap_posthoc = phi_zap - this
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")          # analysis only: never grab GPU memory from running jobs
import argparse, datetime, glob, io, json, re, subprocess, sys

import numpy as np, pandas as pd

from aggregate_alpha import load_agents, group_metrics, METRICS as _METRICS, E_NUM, E_DEN, Z_NUM, Z_DEN
from harvest_social_metric import _plt, nice, ref_style, PALETTE

from socialjax.environments.common_harvest.harvest_timeout import VISIBLE_APPLE_BINS, STANDING_BINS

N_ST = len(STANDING_BINS) - 1
ST_CENTRE = (np.array(STANDING_BINS[:-1]) + np.array(STANDING_BINS[1:])) / 2
ST = [f"p_st{i}" for i in range(N_ST)]
QS = [f"p_q{q}" for q in range(4)]
H_STAR = 1 / 5          # chance rate of move_forward (5 actions); phi_h = consume - H_STAR
EPS = 1e-8              # phi_B rates = events / (opportunities + EPS): no NaN and no "too few opportunities" cut-off
PHI_B_PARTS = ["p_zap_idle_tgt", "p_zap_idle_none", "z_idle", "phi_a", "phi_h", "phi_B"]

NUM_DEN = {"p_fwd_end": ("endangered_ahead_fwd", "endangered_ahead"), "p_fwd_safe": ("safe_ahead_fwd", "safe_ahead"),
           "p_zap_tgt": ("target_zaps", "zap_opportunities"), "p_zap_none": ("no_target_zaps", "no_target"),
           "phi_end": (E_NUM, E_DEN), "phi_zap": (Z_NUM, Z_DEN),
           "approach": ("approach_actions", "approach_opportunities"), "p_fwd_nb0": ("nb0_ahead_fwd", "nb0_ahead")}
NUM_DEN.update({f"p_vis{b}": (f"apple_ahead_vis{b}_fwd", f"apple_ahead_vis{b}") for b in VISIBLE_APPLE_BINS})
NUM_DEN.update({f"p_st{i}{v}": (f"apple_ahead_st{i}{v}_fwd", f"apple_ahead_st{i}{v}") for i in range(N_ST) for v in ("", "_vlo", "_vhi")})
NUM_DEN.update({f"p_q{q}_vis{b}": (f"apple_ahead_q{q}_vis{b}_fwd", f"apple_ahead_q{q}_vis{b}")
                for q in range(4) for b in VISIBLE_APPLE_BINS})
VIS = [f"p_vis{b}" for b in VISIBLE_APPLE_BINS]
_hi = list(VISIBLE_APPLE_BINS[1:]) + [2 * VISIBLE_APPLE_BINS[-1]]
VIS_CENTRE = np.sqrt(np.array(VISIBLE_APPLE_BINS, float) * (np.array(_hi, float) - 1))   # geometric bin centres
RATES = ([k for k in NUM_DEN if not k.startswith(("p_vis", "p_st", "p_q"))]
         + ["d_end", "d_zap", "approach_chance", "approach_k", "consume", "apple_pull", "p_fwd_nb12", "scarcity_slope",
            "p_fwd_all", "p_zap_none_posthoc", "d_zap_posthoc", "standing_slope", "v_effect_fixed_standing",
            "scarcity_slope_within_q"] + PHI_B_PARTS + VIS + ST + QS)
METRICS = list(_METRICS)
EXPO = (["apples_per_ep", "endangered_per_ep", "frozen_per_ep", "apple_ahead_per_ep", "endangered_share"]
        + [f"vshare{b}" for b in VISIBLE_APPLE_BINS] + ["vshare_lt6"])
SEED_COLS = ["approach_k", "consume", "scarcity_slope", "scarcity_slope_within_q", "standing_slope",
             "v_effect_fixed_standing", "d_zap", "z_idle", "phi_B"]


def wslope(p, n, min_opp, x=None):
    x = np.log(VIS_CENTRE) if x is None else x
    ok = (n >= min_opp) & ~np.isnan(p)
    if ok.sum() < 2:
        return np.nan
    x, y, w = x[ok], p[ok], n[ok]
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    return np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)


def agent_rows(root, cond, min_opp, last=None, T=1000):
    rows = []
    for d in sorted(glob.glob(f"{root}/{cond}/*/files/evaluation")):
        seed, A, steps = load_agents(d)
        steps = steps[-last:] if last else steps
        for i, a in enumerate(A):
            r = dict(cond=cond, run=d.split(os.sep)[-3], seed=seed, agent=i, n_ckpt=len(steps),
                     n_episodes=sum(len(a[s]["return"]) for s in steps),
                     own_return=np.mean([np.mean(a[s]["return"]) for s in steps]))
            for name, (num, den) in NUM_DEN.items():
                if num not in a[steps[0]]:
                    r[name] = np.nan
                    continue
                n = sum(np.sum(a[s][num]) for s in steps); o = sum(np.sum(a[s][den]) for s in steps)
                r[name] = n / o if o >= min_opp else np.nan
                r[f"n_{den}"] = o
                r[f"n_{num}"] = n
            tot = lambda k: sum(np.sum(a[s][k]) for s in steps) if k in a[steps[0]] else np.nan
            ea, sa, ef, sf = (tot(k) for k in ("endangered_ahead", "safe_ahead", "endangered_ahead_fwd", "safe_ahead_fwd"))
            unfrozen = sum(np.sum(T - np.array(a[s]["frozen_steps"])) for s in steps)
            fwd_all = sum(np.sum(np.array(a[s]["action_2_count"]) * (T - np.array(a[s]["frozen_steps"]))) for s in steps)
            r["p_fwd_all"] = fwd_all / unfrozen
            zaps = sum(np.sum(np.array(a[s]["action_4_count"]) * (T - np.array(a[s]["frozen_steps"]))) for s in steps)
            zs, zo = tot(Z_NUM), tot(Z_DEN)
            r["p_zap_none_posthoc"] = (zaps - zs) / (unfrozen - zo)
            r["d_zap_posthoc"] = (zs / zo if zo >= min_opp else np.nan) - r["p_zap_none_posthoc"]
            r["consume"] = (ef + sf) / (ea + sa) if ea + sa >= min_opp else np.nan
            r["apple_pull"] = r["consume"] - (fwd_all - ef - sf) / (unfrozen - ea - sa)
            opp, size = tot("approach_opportunities"), tot("approach_set_size")
            r["approach_chance"] = size / (5 * opp) if opp >= min_opp else np.nan
            for side, (zk, sk) in (("tgt", ("target_zaps", "target_stays")), ("none", ("no_target_zaps", "no_target_stays"))):
                nz, ns = tot(zk), tot(sk)       # NaN when the files lack the v4 counters
                r[f"n_idle_{side}"] = nz + ns
                r[f"p_zap_idle_{side}"] = nz / (nz + ns + EPS)      # no cut-off (phi_B inputs)
            # phi_B parts: rate = events / (opportunities + EPS), no "too few opportunities" cut-off
            app_rate = tot("approach_actions") / (opp + EPS)
            app_chance = size / (5 * opp + EPS)
            r["phi_a"] = np.clip((app_rate - app_chance) / (1 - app_chance), 0, 1)
            r["phi_h"] = (ef + sf) / (ea + sa + EPS) - H_STAR
            n12 = ea - tot("nb0_ahead")
            r["p_fwd_nb12"] = (ef - tot("nb0_ahead_fwd")) / n12 if n12 >= min_opp else np.nan
            n_vis = np.array([tot(f"apple_ahead_vis{b}") for b in VISIBLE_APPLE_BINS], float)
            n_ep = r["n_episodes"]
            r["apples_per_ep"] = tot("apples_collected") / n_ep
            r["endangered_per_ep"] = tot("endangered_apples_collected") / n_ep   # exposure-aware (2026-12-01)
            r["frozen_per_ep"] = tot("frozen_steps") / n_ep
            r["apple_ahead_per_ep"] = (ea + sa) / n_ep
            r["endangered_share"] = ea / (ea + sa) if ea + sa >= min_opp else np.nan
            for b, nb in zip(VISIBLE_APPLE_BINS, n_vis):
                r[f"vshare{b}"] = nb / n_vis.sum() if n_vis.sum() >= min_opp else np.nan
            r["vshare_lt6"] = r["vshare1"] + r["vshare3"]
            r["scarcity_slope"] = wslope(np.array([r[k] for k in VIS], float), n_vis, min_opp)
            n_st = np.array([tot(f"apple_ahead_st{i}") for i in range(N_ST)], float)
            r["standing_slope"] = 10 * wslope(np.array([r[k] for k in ST], float), n_st, min_opp, ST_CENTRE)
            dv = [r[f"p_st{i}_vhi"] - r[f"p_st{i}_vlo"] for i in range(N_ST)]
            r["v_effect_fixed_standing"] = np.nanmean(dv) if np.isfinite(dv).any() else np.nan
            per_q = []
            for q in range(4):
                nq = np.array([tot(f"apple_ahead_q{q}_vis{b}") for b in VISIBLE_APPLE_BINS], float)
                fq = np.array([tot(f"apple_ahead_q{q}_vis{b}_fwd") for b in VISIBLE_APPLE_BINS], float)
                r[f"p_q{q}"] = np.nansum(fq) / np.nansum(nq) if np.nansum(nq) >= min_opp else np.nan
                per_q.append(wslope(np.array([r[f"p_q{q}_vis{b}"] for b in VISIBLE_APPLE_BINS], float), nq, min_opp))
            r["scarcity_slope_within_q"] = np.nanmean(per_q) if np.isfinite(per_q).any() else np.nan
            rows.append(r)
    if not rows:
        raise SystemExit(f"no runs under {root}/{cond}/*/files/evaluation")
    df = pd.DataFrame(rows)
    df["d_end"] = df.p_fwd_end - df.p_fwd_safe
    df["d_zap"] = df.p_zap_tgt - df.p_zap_none
    df["approach_k"] = (df.approach - df.approach_chance) / (1 - df.approach_chance)
    df["z_idle"] = df.p_zap_idle_tgt - df.p_zap_idle_none
    return df


def phi_b(df, w):
    """Option-B metric, higher = more DEFECTIVE: clip(approach_k, 0, 1) * (consume - 1/5) + w * z_idle. NaN propagates."""
    return df.phi_a * df.phi_h + w * df.z_idle


def run_rows(root, cond, last=None, T=1000):
    """Group outcomes per run: aggregate_alpha.group_metrics averaged over the pooled checkpoints."""
    rows = []
    for d in sorted(glob.glob(f"{root}/{cond}/*/files/evaluation")):
        seed, A, steps = load_agents(d)
        steps = steps[-last:] if last else steps
        G = group_metrics(A, steps, T)
        rows.append(dict(cond=cond, run=d.split(os.sep)[-3], seed=seed, n_ckpt=len(steps),
                         **{m: float(np.mean(G[m])) for m in METRICS}))
    return pd.DataFrame(rows)


def summary(df):
    g = df.groupby("cond", sort=False)
    s = g[RATES + EXPO].agg(["mean", "min", "max"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.insert(0, "n_agents", g.size()); s.insert(0, "n_seeds", g.seed.nunique())
    s.insert(2, "episodes_per_agent", g.n_episodes.min())
    return s


def plot(plt, df, conds, refs, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    panels = [("p_fwd_safe", "p_fwd_end", r"$P(\mathrm{forward}\mid\mathrm{safe\ apple\ ahead})$",
               r"$P(\mathrm{forward}\mid\mathrm{endangered\ apple\ ahead})$", "Endangered apples"),
              ("p_zap_none", "p_zap_tgt", r"$P(\mathrm{zap}\mid\mathrm{no\ agent\ in\ beam})$",
               r"$P(\mathrm{zap}\mid\mathrm{agent\ in\ beam})$", "Zapping")]
    for ax, (x, y, xl, yl, title) in zip(axes, panels):
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", zorder=0)
        for j, c in enumerate(conds):
            d = df[df.cond == c]
            ax.scatter(d[x], d[y], s=18, alpha=0.75, color=PALETTE[j % len(PALETTE)], label=nice(c), zorder=3)
        for c in refs:
            d = df[df.cond == c]
            col, mk = ref_style(c)
            ax.scatter(d[x], d[y], s=120, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=5, label=nice(c))
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
        ax.text(0.97, 0.03, "restraint", ha="right", va="bottom", fontsize=8, color="#666666", transform=ax.transAxes)
        ax.text(0.03, 0.97, "selective defection", ha="left", va="top", fontsize=8, color="#666666", transform=ax.transAxes)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path); plt.close(fig)


def plot_v2(plt, df, conds, refs, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    groups = [(c, PALETTE[j % len(PALETTE)], "o", False) for j, c in enumerate(conds)] + \
             [(c, *ref_style(c), True) for c in refs]
    ax = axes[0]
    for c, col, mk, is_ref in groups:
        d = df[df.cond == c]
        ax.scatter(d.approach_k, d.consume, s=120 if is_ref else 18, marker=mk, color=col, alpha=1 if is_ref else 0.75,
                   edgecolor="white" if is_ref else "none", lw=0.6, zorder=5 if is_ref else 3, label=nice(c))
    ax.axvline(0, color="#999999", lw=1, ls="--")
    ax.set_xlabel(r"approach (chance-corrected), $\kappa_{\mathrm{app}}$")
    ax.set_ylabel(r"$P(\mathrm{forward}\mid\mathrm{apple\ ahead})$"); ax.set_title("Approach vs consume")
    ax = axes[1]
    for c, col, mk, is_ref in groups:
        P = df[df.cond == c][VIS].to_numpy(float)
        ok = (~np.isnan(P)).sum(0) > 0
        if not ok.any():
            continue
        m = np.nanmean(P[:, ok], 0)
        ax.plot(VIS_CENTRE[ok], m, color=col, ls="--" if is_ref else "-", marker=mk if is_ref else "o", ms=5, label=nice(c))
        if not is_ref:
            ax.fill_between(VIS_CENTRE[ok], np.nanmin(P[:, ok], 0), np.nanmax(P[:, ok], 0), color=col, alpha=0.12)
    ax.set_xscale("log"); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"visible apples $V$ (bin centre)"); ax.set_ylabel(r"$P(\mathrm{forward}\mid\mathrm{apple\ ahead},V)$")
    ax.set_title("Consumption vs scarcity")
    ax = axes[2]
    cols = ["p_fwd_nb0", "p_fwd_nb12", "p_fwd_safe"]
    xs = np.arange(3)
    for k, (c, col, mk, is_ref) in enumerate(groups):
        d = df[df.cond == c][cols].to_numpy(float)
        if np.isnan(d).all():
            continue
        ax.plot(xs + (k - len(groups) / 2) * 0.04, np.nanmean(d, 0), color=col, ls="--" if is_ref else "-",
                marker=mk if is_ref else "o", ms=5, label=nice(c))
    ax.set_xticks(xs); ax.set_xticklabels([r"$0$", r"$1$--$2$", r"$\geq 3$"]); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("apple neighbours of the apple ahead"); ax.set_ylabel(r"$P(\mathrm{forward}\mid\mathrm{apple\ ahead})$")
    ax.set_title("Consumption vs local density")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path); plt.close(fig)


def plot_v3(plt, df, conds, refs, path):
    groups = [(c, PALETTE[j % len(PALETTE)], "o", False) for j, c in enumerate(conds)] + \
             [(c, *ref_style(c), True) for c in refs]
    fig = plt.figure(figsize=(15, 8.4))
    gs = fig.add_gridspec(2, len(groups))
    ax_st = fig.add_subplot(gs[0, :len(groups) // 2]); ax_q = fig.add_subplot(gs[0, len(groups) // 2:])
    for c, col, mk, is_ref in groups:
        d = df[df.cond == c]
        for ax, cols, x in ((ax_st, ST, ST_CENTRE), (ax_q, QS, np.arange(4) + 1)):
            P = d[cols].to_numpy(float)
            ok = (~np.isnan(P)).sum(0) > 0
            if ok.any():
                ax.plot(x[ok], np.nanmean(P[:, ok], 0), color=col, ls="--" if is_ref else "-", marker=mk if is_ref else "o",
                        ms=5, label=nice(c))
                if not is_ref:
                    ax.fill_between(x[ok], np.nanmin(P[:, ok], 0), np.nanmax(P[:, ok], 0), color=col, alpha=0.12)
    ax_st.axvline(45, color="#999999", lw=1, ls=":")
    ax_st.set_xlabel(r"standing $\theta$ (deg): $<45$ ahead, $>45$ behind"); ax_st.set_title("Consumption vs social standing")
    ax_q.set_xticks([1, 2, 3, 4]); ax_q.set_xlabel("episode quarter"); ax_q.set_title("Consumption vs episode time")
    for ax in (ax_st, ax_q):
        ax.set_ylim(-0.02, 1.02); ax.set_ylabel(r"$P(\mathrm{forward}\mid\mathrm{apple\ ahead})$")
    shades = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    for k, (c, col, mk, is_ref) in enumerate(groups):
        ax = fig.add_subplot(gs[1, k])
        d = df[df.cond == c]
        for q in range(4):
            P = d[[f"p_q{q}_vis{b}" for b in VISIBLE_APPLE_BINS]].to_numpy(float)
            ok = (~np.isnan(P)).sum(0) > 0
            if ok.any():
                ax.plot(VIS_CENTRE[ok], np.nanmean(P[:, ok], 0), color=shades[q], marker="o", ms=3, label=f"Q{q + 1}")
        ax.set_xscale("log"); ax.set_ylim(-0.02, 1.02); ax.set_title(nice(c), fontsize=9)
        ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["2", "5", "10", "20", "50"]); ax.minorticks_off()
        ax.set_xlabel(r"visible apples $V$", fontsize=8)
        if k == 0:
            ax.set_ylabel(r"$P(\mathrm{fwd}\mid\mathrm{apple\ ahead},V)$"); ax.legend(fontsize=7, frameon=False)
    h, l = ax_st.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path); plt.close(fig)


def plot_phi_b(plt, df, conds, refs, w, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    groups = [(c, PALETTE[j % len(PALETTE)], "o", False) for j, c in enumerate(conds)] + \
             [(c, *ref_style(c), True) for c in refs]
    panels = [("p_zap_idle_none", "p_zap_idle_tgt", r"$P(\mathrm{zap}\mid\mathrm{idle,\ nobody\ in\ beam})$",
               r"$P(\mathrm{zap}\mid\mathrm{idle,\ agent\ in\ beam})$", "Zapping among idle steps"),
              ("approach_k", "phi_B", r"approach (chance-corrected), $\kappa_{\mathrm{app}}$",
               rf"$\varphi_B$ (higher = more defective, $w={w:g}$)", r"$\varphi_B$ vs activity")]
    for ax, (x, y, xl, yl, title) in zip(axes, panels):
        for c, col, mk, is_ref in groups:
            d = df[df.cond == c]
            ax.scatter(d[x], d[y], s=120 if is_ref else 18, marker=mk, color=col, alpha=1 if is_ref else 0.75,
                       edgecolor="white" if is_ref else "none", lw=0.6, zorder=5 if is_ref else 3, label=nice(c))
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
    axes[0].plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", zorder=0)
    axes[0].set_xlim(-0.02, 1.02); axes[0].set_ylim(-0.02, 1.02); axes[0].set_aspect("equal")
    axes[1].axhline(0, color="#999999", lw=1, ls="--"); axes[1].axvline(0, color="#999999", lw=1, ls="--")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path); plt.close(fig)


DENSITY_RE = re.compile(r"density_k(\d+)_q([\d.]+)$")
GRID_REFS = ("reference/greedy_nozap",)
BASE_REFS = ("reference/cooperative", "reference/defective", "reference/random")
SCRIPTED_COLS = ["apples_per_ep", "frozen_per_ep", "apple_ahead_per_ep", "endangered_share", "vshare_lt6",
                 "p_fwd_end", "p_fwd_safe", "consume", "phi_end", "phi_B"]


def is_grid(c):
    """Scripted policies added on 2026-11-25 (density grid and follow-ups): kept out of the older figures."""
    return c.startswith("reference/") and c not in BASE_REFS


def scripted_table(df, runs, refs, conds):
    """All conditions and references: return / sustainability / equality / peace (mean [min, max] over runs) and
    exposure + decision rates (means over agents). Used for the 2026-11-25 follow-up tests."""
    rows = []
    for c in conds + refs:
        r, d = runs[runs.cond == c], df[df.cond == c]
        row = dict(policy=c.replace("reference/", ""), n_runs=len(r))
        for x in METRICS:
            row[x] = f"{r[x].mean():.3f} [{r[x].min():.3f}, {r[x].max():.3f}]"
        row.update({x: d[x].mean() for x in SCRIPTED_COLS})
        rows.append(row)
    return pd.DataFrame(rows)


def density_table(df, runs, refs):
    """One row per scripted grid policy: K, Q, group outcomes (mean [min, max] over runs), measured rates (means over agents)."""
    rows = []
    for c in refs:
        m = DENSITY_RE.search(c)
        if not (m or c in GRID_REFS):
            continue
        k, q = (int(m.group(1)), float(m.group(2))) if m else (np.nan, 1.0)
        r, d = runs[runs.cond == c], df[df.cond == c]
        row = dict(policy=c.split("/")[-1], K=k, Q=q, n_runs=len(r))
        for x in METRICS:
            row[x] = f"{r[x].mean():.3f} [{r[x].min():.3f}, {r[x].max():.3f}]"
        if m:   # measured P(fwd | apple ahead) in the bins with lower edge >= K vs < K (pooled over agents)
            hi = [b for b in VISIBLE_APPLE_BINS if b >= k]; lo = [b for b in VISIBLE_APPLE_BINS if b < k]
            pool = lambda bs: (d[[f"n_apple_ahead_vis{b}_fwd" for b in bs]].to_numpy().sum() /
                               max(d[[f"n_apple_ahead_vis{b}" for b in bs]].to_numpy().sum(), 1)) if bs else np.nan
            row.update(p_fwd_V_ge_K=pool(hi), p_fwd_V_lt_K=pool(lo))
        row.update(consume=d.consume.mean(), phi_end=d.phi_end.mean(), phi_B=d.phi_B.mean(),
                   apples_per_ep=d.apples_per_ep.mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["K", "Q"], na_position="last")


ENDP_RE = re.compile(r"greedy_end_p([\d.]+)_off$")


def endp_table(df, runs, refs):
    """greedy_end_p<P>_off grid (decisions_log 2026-12-01): one row per P, sustainability / return over runs (mean, min, max)
    and the MEASURED P(fwd | endangered ahead) (mean over agents)."""
    rows = []
    for c in refs:
        m = ENDP_RE.search(c)
        if not m:
            continue
        r, d = runs[runs.cond == c], df[df.cond == c]
        rows.append(dict(policy=c.split("/")[-1], P=float(m.group(1)), n_runs=len(r), sust=r.sustainability.mean(),
                         sust_min=r.sustainability.min(), sust_max=r.sustainability.max(), ret=r["return"].mean(),
                         ret_min=r["return"].min(), ret_max=r["return"].max(), p_fwd_end=d.p_fwd_end.mean(),
                         endangered_per_ep=d.endangered_per_ep.mean(), apples_per_ep=d.apples_per_ep.mean()))
    return pd.DataFrame(rows).sort_values("P").reset_index(drop=True)


def halfway_crossing(P, x, s):
    """c* rule (decisions_log 2026-12-01): M = (s(P=0) + s(P=1)) / 2; first adjacent pair (scanning P upwards) with
    s_j >= M > s_j+1; linear interpolation at M on the measured-rate scale x. Returns (c*, M, P_j, P_j+1) or NaNs."""
    if P[0] != 0.0 or P[-1] != 1.0:
        return np.nan, np.nan, np.nan, np.nan
    M = (s[0] + s[-1]) / 2
    for j in range(len(P) - 1):
        if s[j] >= M > s[j + 1]:
            return x[j] + (M - s[j]) * (x[j + 1] - x[j]) / (s[j + 1] - s[j]), M, P[j], P[j + 1]
    return np.nan, M, np.nan, np.nan


def plot_density(plt, runs, conds, refs, path):
    """Return and sustainability vs Q per K (mean over runs, bars = min..max); Q = 1 is greedy_nozap."""
    grid = [c for c in refs if DENSITY_RE.search(c)]
    ks = sorted({int(DENSITY_RE.search(c).group(1)) for c in grid})
    greedy = runs[runs.cond == "reference/greedy_nozap"]
    others = [c for c in conds + refs if not is_grid(c)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    shades = ["#9ecae1", "#4292c6", "#2171b5", "#08306b", "#041f4a"]
    for ax, mt, yl in zip(axes, ["return", "sustainability"], [r"return per agent per episode", r"sustainability"]):
        for j, k in enumerate(ks):
            cs = sorted([c for c in grid if int(DENSITY_RE.search(c).group(1)) == k],
                        key=lambda c: float(DENSITY_RE.search(c).group(2)))
            qs = [float(DENSITY_RE.search(c).group(2)) for c in cs]
            vals = [runs[runs.cond == c][mt] for c in cs]
            if len(greedy):
                qs.append(1.0); vals.append(greedy[mt])
            mean = np.array([v.mean() for v in vals])
            err = np.array([[v.mean() - v.min() for v in vals], [v.max() - v.mean() for v in vals]])
            ax.errorbar(qs, mean, yerr=err, color=shades[j % len(shades)], marker="o", ms=4, capsize=2,
                        label=rf"slow down if $V\geq{k}$")
        for j, c in enumerate(others):
            v = runs[runs.cond == c][mt]
            if len(v):
                col = ref_style(c)[0] if c.startswith("reference/") else PALETTE[j % len(PALETTE)]
                ax.axhline(v.mean(), color=col, lw=1.2, ls="--" if c.startswith("reference/") else ":", label=nice(c))
        ax.set_xscale("log"); ax.set_xticks([0.1, 0.25, 0.5, 1.0]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1"])
        ax.minorticks_off()
        ax.set_xlabel(r"$q = P(\mathrm{forward}\mid\mathrm{apple\ ahead},\,V\geq k)$  ($q=1$: greedy, no zap)")
        ax.set_ylabel(yl)
    axes[0].set_title("Return"); axes[1].set_title("Sustainability")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 5), frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default="wandb/harvest__final")
    ap.add_argument("--conditions", nargs="+", default=["ippo", "ippo_w_ia", "ippo_w_svo"])
    ap.add_argument("--references", nargs="*",
                    default=["reference/cooperative", "reference/defective", "reference/random"])
    ap.add_argument("--old", default=None, help="original eval root (e.g. wandb/harvest__default) for the phi comparison")
    ap.add_argument("--last", type=int, default=50, help="last checkpoints pooled per run (ROOT and --old)")
    ap.add_argument("--T", type=int, default=1000, help="episode length (num_inner_steps)")
    ap.add_argument("--min-opp", type=int, default=10)
    ap.add_argument("--no-usetex", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--phi-w", type=float, default=1.0, help="weight of z_idle in phi_B (placeholder, NOT fitted)")
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "conditional_rates")
    os.makedirs(out, exist_ok=True)

    refs = [c for c in a.references if glob.glob(f"{a.root}/{c}/*/files/evaluation")]
    df = pd.concat([agent_rows(a.root, c, a.min_opp, a.last, a.T) for c in a.conditions + refs], ignore_index=True)
    df["phi_B"] = phi_b(df, a.phi_w)
    df.to_csv(os.path.join(out, "agents.csv"), index=False)
    s = summary(df)
    s.to_csv(os.path.join(out, "summary.csv"))
    pd.set_option("display.width", 250)
    txt = io.StringIO()
    def say(x=""):
        print(x); txt.write(str(x) + "\n")
    say(f"source: {os.path.abspath(a.root)}   last {a.last} checkpoints per run   min_opp {a.min_opp}")
    show = ["n_seeds", "n_agents", "episodes_per_agent"] + [f"{r}_mean" for r in RATES]
    say("means over agents:"); say(s[show].round(3).T.to_string())
    say("\nranges [min, max] over agents:")
    rng_cols = [f"{r}_{k}" for r in ("d_end", "d_zap", "d_zap_posthoc", "apple_pull", "approach_k", "consume", "scarcity_slope",
                                     "z_idle", "phi_B")
                for k in ("min", "max")]
    say(s[rng_cols].round(3).T.to_string())
    pos = df.groupby("cond", sort=False)[["d_zap", "d_zap_posthoc", "z_idle", "phi_B", "scarcity_slope", "scarcity_slope_within_q",
                                          "standing_slope", "v_effect_fixed_standing"]].agg(lambda v: f"{(v > 0).sum()}/{v.notna().sum()}")
    say("\nagents with value > 0 (count / non-NaN):"); say(pos.to_string())
    if df.z_idle.notna().any():
        say(f"\nphi_B = clip(approach_k, 0, 1) * (consume - {H_STAR:g}) + {a.phi_w:g} * z_idle   (higher = more DEFECTIVE; "
            f"w = {a.phi_w:g} is a placeholder, NOT fitted)")
        nan = df.groupby("cond", sort=False)[["phi_a", "phi_h", "z_idle", "phi_B"]].agg(lambda v: f"{v.isna().sum()}/{len(v)}")
        say("NaN agents per part (count / agents; only files without the v4 counters):"); say(nan.to_string())
        zero = df.groupby("cond", sort=False)[["n_idle_tgt", "n_idle_none"]].agg(lambda v: f"{(v == 0).sum()}/{len(v)}")
        say("agents with ZERO idle steps (rate set to 0 by EPS):"); say(zero.to_string())
        idle = df.groupby("cond", sort=False)[["n_idle_tgt", "n_idle_none"]].agg(["min", "median"])
        idle.columns = [f"{x}_{y}" for x, y in idle.columns]
        say("idle-step counts per agent (pooled):"); say(idle.round(0).to_string())
    if df.standing_slope.notna().any():
        say("\nper-seed means over agents (run level; agents within a run are not independent):")
        say(df.groupby(["cond", "seed"], sort=False)[SEED_COLS].mean().round(3).to_string())

    say("\nexposure (means over agents; apple-ahead events = unfrozen steps with an apple directly ahead):")
    say(s[[f"{e}_mean" for e in EXPO]].round(3).T.to_string())

    runs = pd.concat([run_rows(a.root, c, a.last, a.T) for c in a.conditions + refs], ignore_index=True)
    runs.to_csv(os.path.join(out, "runs.csv"), index=False)
    g = runs.groupby("cond", sort=False)
    say(f"\ngroup outcomes per condition (mean [min, max] over runs; return = external reward per agent per episode):")
    oc = pd.DataFrame({m: g[m].mean().round(3).astype(str) + " [" + g[m].min().round(3).astype(str) + ", "
                       + g[m].max().round(3).astype(str) + "]" for m in METRICS})
    oc.insert(0, "n_runs", g.size())
    say(oc.to_string())
    coop = "reference/cooperative"
    if coop in refs:
        rc = runs[runs.cond == coop][METRICS].mean()
        say(f"\ndifference to {coop} (condition mean - reference mean; per run: count of runs above the reference mean):")
        diff = pd.DataFrame({m: (g[m].mean() - rc[m]).round(3).astype(str) + "  (" +
                             g[m].agg(lambda v, m=m: f"{(v > rc[m]).sum()}/{len(v)}") + ")" for m in METRICS})
        say(diff.to_string())
    if any(DENSITY_RE.search(c) for c in refs):
        dt = density_table(df, runs, refs)
        dt.to_csv(os.path.join(out, "density_grid.csv"), index=False)
        say("\ndensity grid (scripted, never zap; Q = P(fwd | apple ahead, V >= K), Q = 1 is greedy_nozap; outcomes = mean [min, max]"
            " over runs; p_fwd_V_ge_K / p_fwd_V_lt_K / consume / phi_end / phi_B / apples_per_ep = means over agents):")
        say(dt.round(3).to_string(index=False))
    if any(ENDP_RE.search(c) for c in refs):
        et = endp_table(df, runs, refs)
        et.to_csv(os.path.join(out, "endp_grid.csv"), index=False)
        cs, M, p0, p1 = halfway_crossing(et.P.to_numpy(), et.p_fwd_end.to_numpy(), et.sust.to_numpy())
        per_seed = {}
        for seed in sorted(runs[runs.cond.isin([f"reference/{p}" for p in et.policy])].seed.unique()):
            ss = [runs[(runs.cond == f"reference/{p}") & (runs.seed == seed)].sustainability.mean() for p in et.policy]
            xs = [df[(df.cond == f"reference/{p}") & (df.seed == seed)].p_fwd_end.mean() for p in et.policy]
            per_seed[int(seed)] = halfway_crossing(et.P.to_numpy(), np.array(xs), np.array(ss))[0]
        json.dump({"c_star": cs, "M": M, "P_bracket": [p0, p1], "per_seed_c_star": per_seed,
                   "rule": "decisions_log 2026-12-01: first crossing of the halfway sustainability, interpolated on the "
                           "measured P(fwd | endangered ahead) scale"},
                  open(os.path.join(out, "c_star.json"), "w"), indent=2)
        say("\nendangered-eating grid greedy_end_p<P>_off (scripted, never zap; P = prob. of eating an endangered apple ahead; "
            "sust / ret over runs: mean [min, max]; p_fwd_end = measured P(fwd | endangered ahead), mean over agents):")
        say(et.round(3).to_string(index=False))
        say(f"c* (halfway sustainability M = {M:.3f}, crossing between P = {p0} and P = {p1}): {cs:.4f}   "
            f"per seed: " + ", ".join(f"{k}: {v:.4f}" for k, v in per_seed.items()))
    if any(is_grid(c) and not DENSITY_RE.search(c) and c not in GRID_REFS for c in refs):
        st = scripted_table(df, runs, refs, a.conditions)
        st.to_csv(os.path.join(out, "scripted_followup.csv"), index=False)
        say("\nall conditions and scripted references (outcomes = mean [min, max] over runs; other columns = means over agents; "
            "frozen_per_ep in steps of T; _rest = random freezing, see fixed_policy/harvest_timeout_reference.py):")
        say(st.round(3).to_string(index=False))
    say("\nper-run group outcomes:")
    say(runs.set_index(["cond", "seed"])[METRICS].round(3).to_string())

    if a.old:
        old = pd.concat([agent_rows(a.old, c, a.min_opp, a.last) for c in a.conditions], ignore_index=True)
        m = df.merge(old, on=["cond", "seed", "agent"], suffixes=("", "_old"))
        cmp = m.groupby("cond", sort=False)[["phi_end", "phi_end_old", "phi_zap", "phi_zap_old",
                                             "own_return", "own_return_old"]].mean()
        cmp.to_csv(os.path.join(out, "old_vs_reeval.csv"))
        say(f"\nre-evaluated final params vs last {a.last} training-time checkpoints (means over agents):")
        say(cmp.round(3).to_string())

    plt = _plt(not a.no_usetex)
    all_refs, refs = refs, [c for c in refs if not is_grid(c)]       # the grid gets its own figure
    if len(refs) < len(all_refs):
        plot_density(plt, runs, a.conditions, all_refs, os.path.join(out, "conditional_rates_density.pdf"))
    plot(plt, df, a.conditions, refs, os.path.join(out, "conditional_rates.pdf"))
    if df.approach.notna().any():
        plot_v2(plt, df, a.conditions, refs, os.path.join(out, "conditional_rates_v2.pdf"))
    if df.z_idle.notna().any():
        plot_phi_b(plt, df, a.conditions, refs, a.phi_w, os.path.join(out, "conditional_rates_phi_b.pdf"))
    if df.standing_slope.notna().any():
        plot_v3(plt, df, a.conditions, refs, os.path.join(out, "conditional_rates_v3.pdf"))
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt.getvalue())
    git = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(out, "run_info.json"), "w") as f:
        json.dump({"command": " ".join([sys.executable] + sys.argv), "root": os.path.abspath(a.root), "old": a.old,
                   "conditions": a.conditions, "references": all_refs, "last": a.last, "min_opp": a.min_opp, "T": a.T,
                   "phi_w": a.phi_w, "h_star": H_STAR,
                   "git_head": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                   "git_dirty": git("status", "--porcelain") != "",
                   "created": datetime.datetime.now().isoformat(timespec="seconds")}, f, indent=2)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
