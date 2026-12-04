# Decisions log

Choices made after looking at results (tuning, checkpoint picks, dropped seeds, metric changes), with the reason.
Newest entries at the bottom.

## 2026-11-16 — Chance-controlled counters for the Harvest defectiveness metric (branch `metric-chance-control`)
- **Observation:** the scripted random policy scores phi_end ≈ phi_zap ≈ 0.20 (= 1/5 actions) and falls in the
  "cooperative" region of `harvest_social_metric.py` (wandb/harvest__default/social_metric, 2026-11-16).
  Post hoc on the existing JSONs (last 50 checkpoints, 5 seeds x 10 agents per condition), P(zap | target) − P(zap | no target)
  ≈ +0.14 (IPPO), +0.01 (IA), −0.03 (SVO), +0.01 (random). The learned IA/SVO agents zap at about chance level.
- **Decision:** log policy-level conditional counters in the env (`endangered_ahead[_fwd]`, `safe_ahead[_fwd]`,
  `no_target`, `no_target_zaps`, `target_zaps`) and re-evaluate the saved final params of the 15 runs
  (`algorithms/IPPO/eval_final_params_harvest_timeout.py` → `wandb/harvest__final`), instead of retraining.
- **Why:** P(fwd | safe apple ahead) cannot be recovered from the old logs (the denominator is missing), and the post hoc
  P(zap | no target) is biased by a freeze-mask timing mismatch between the action counts and the zap counters.
- **Pending / caution:** any redefinition of phi based on these rates is chosen *after* seeing them. When a new phi
  (or its weights and thresholds) is fitted, use separate seeds for selection and for reporting, and record the choice here.

## 2026-11-17 — Restraint is diffuse, not endangerment-specific; add approach and scarcity counters
- **Observation** (wandb/harvest__final, final params, 5 seeds × 10 agents × 50 episodes per condition):
  d_end = P(fwd | endangered ahead) − P(fwd | safe ahead) ≈ −0.09 (IPPO), −0.07 (IA), −0.05 (SVO); no condition is selective.
  Apple pull = P(fwd | apple ahead) − P(fwd | no apple ahead): IPPO +0.55, IA +0.17, SVO −0.01, random +0.01.
  IA and SVO do not move forward less overall (P(fwd) 0.49 / 0.38 vs IPPO 0.32); they are less drawn to apples.
  d_zap: IPPO +0.13 (all 50 agents > 0), IA +0.01, SVO −0.03, random 0.00.
- **Decision** (with the user): measure (1) approach vs consume, i.e. competence separated from consumption, and (2) consumption conditioned on the
  number of VISIBLE apples. Also split endangered apples into 0 vs 1–2 neighbours. Counters in the env (COND_EVENT_KEYS), re-eval of the final
  params into wandb/harvest__final_v2 (same eval seeds; old fields verified bit-identical).
- **Fixed a priori** (before seeing the v2 data): VISIBLE_APPLE_BINS lower edges (1, 3, 6, 11, 21, 41); scarcity_slope = weighted LS
  slope on log(geometric bin centre), bins with ≥ min-opp opportunities; approach = step towards the nearest visible apple
  (Manhattan, walls ignored), chance-corrected.
- **Known limitation:** the approach measure targets the nearest apple of ANY kind, so the scripted cooperative policy (which walks to the
  nearest SAFE apple) only gets approach_k ≈ 0.21 (defective 0.56, random 0.00).
- **Sources** (regenerated 2026-11-17 with `harvest_conditional_rates.py`, see run_info.json next to each file): the 2026-11-16 post hoc
  zap numbers → `wandb/harvest__default/conditional_rates/summary.txt` (d_zap_posthoc); the 2026-11-17 observation (d_end, d_zap,
  apple_pull, p_fwd_all) → `wandb/harvest__final/conditional_rates/summary.txt`. The earlier inline values match these files.

## 2026-11-17 — v3: consumption by social standing and by episode quarter (written BEFORE seeing v3 data)
- **Question:** why do IA/SVO step onto apples less often when many are visible (v2 scarcity slope SVO −0.106, IA −0.040;
  `wandb/harvest__final_v2/conditional_rates/summary.txt`)?
- **Hypothesis A (standing, SVO):** the agent's restraint depends on its smoothed reward relative to the mean of the others
  (θ = atan2(mean others e, own e), e ← max(0.891·e + r, 1e-7) as in the env). Dense patch ⇒ likely ahead (θ < 45°) ⇒ less eating;
  sparse area ⇒ likely behind ⇒ more eating. Prediction: P(fwd | apple ahead) rises with θ, and the V effect shrinks at fixed θ.
  IA (α = 5, β = 0.05) never makes eating less attractive at the immediate level, so A does not apply to IA directly.
- **Hypothesis B (time confound):** apples are plentiful early in an episode; the "scarcity" effect is really an episode-time effect.
  Prediction: the scarcity slope within each quarter is ≈ 0.
- **Fixed a priori:** STANDING_BINS θ edges (0, 25, 40, 50, 65, 90) degrees; quarters = 4t // T; V split for standing × V: V < 11 vs ≥ 11;
  the shadow trace uses γλ = 0.891 for every condition (also IPPO and references) and the trace BEFORE the step's reward.
- **Results** (source: `wandb/harvest__final_v3/conditional_rates/summary.txt`, made by `harvest_conditional_rates.py`
  wandb/harvest__final_v3 --old wandb/harvest__final_v2 --last 50; final params, 5 seeds × 10 agents × 50 episodes per condition):
  - **B (episode time) rejected for IA/SVO:** the scarcity slope within quarters equals the overall slope (IA −0.038 vs −0.040,
    SVO −0.106 vs −0.106); IA/SVO consumption is flat across quarters (IA 0.603–0.619, SVO 0.366–0.383); this holds in all 5 seeds.
    IPPO eats less in the last quarter (0.833 → 0.614).
  - **A (standing): direction supported, but it does not explain the scarcity effect.** P(fwd | apple ahead) from far ahead to far behind:
    SVO 0.330 → 0.512 (standing slope 0.024 per 10°, 47/50 agents > 0), IA 0.594 → 0.700 (0.013, 48/50), IPPO 0.818 → 0.869
    (0.006, 41/50). At the SAME standing, SVO still eats much less when V ≥ 11 than when V < 11 (−0.270; −0.236 to −0.448
    across seeds; 2/41 agents > 0); IA −0.050. The standing slope is correlational (IA's shaping cannot penalise eating, and IPPO is unshaped).
  - **Conclusion:** IA/SVO restraint is a learned response to the observation (slow down when many apples are in view, eat whatever is
    available in sparse areas). It is not explained by episode time and only partly by current standing. The user's hypothesis that it was learned
    while apples were plentiful cannot be tested with final params only. The user decided not to run smoothing (γλ) ablations.
  - **Implication for φ (not decided yet):** harvesting pressure (consume: IPPO 0.826, IA 0.610, SVO 0.371) is a candidate signal, and it
    must be standardised over the visible-apple distribution, or measured by querying the policy on common probe states, because it depends strongly on V.
    Other candidates: targeted aggression d_zap, and a competence gate approach_k > random range (random → "neither").
  - **Reproducibility:** φ_end/φ_zap equal the v2 values to the 3rd decimal; returns differ only at the 3rd significant digit (GPU non-determinism).

## 2026-11-18 — φ option B, simplified (decided with the user BEFORE any v4 data exists)
- **Definition** (higher = more DEFECTIVE, one value per policy): φ_B = clip(approach_k, 0, 1) · (consume − h\*) + w · z_idle.
  - **h = consume = raw P(forward | apple ahead).** V-standardisation dropped: it needs arbitrary visible-apple bin edges (e.g. the 11 split),
    i.e. domain assumptions that an observer agent could not reproduce. The raw ranking IPPO > IA > SVO > random matches every
    V bin ≥ 11 in v3 (it reverses at V 6–10: SVO 0.719 > IA 0.687, few events).
    **Known limitation:** h depends on the field the group creates (same SVO policy 0.72 at V 6–10 vs 0.32 at V ≥ 41), which matters once
    policies are mixed (Study 2/3) or estimated by observers.
  - **h\* = 1/5 = chance** (the random policy's P(forward)), instead of a value derived from the regrowth rule (too much environment knowledge).
    φ_B = 0 therefore means "indistinguishable from random", not the C/D boundary; that boundary is set by τ_c ≤ τ_d.
  - **z_idle = P(zap | idle, agent in beam) − P(zap | idle, nobody in beam)**, idle = chose stay or zap_forward. Reason (user): a zap with
    nobody in the beam is functionally a stay (learned agents zap untargeted at ≈ 0.2 in v3: IPPO 0.190, IA 0.177, SVO 0.213), so zapping is
    compared among idle steps. Random, never-zap and always-zap-instead-of-stay all give 0. Needs new env counters target_stays /
    no_target_stays (added to COND_EVENT_KEYS; fields added, nothing renamed).
  - a = approach_k unchanged; zaps were never approach actions, so no change was needed for "untargeted zaps are inactive".
- **Not yet fitted:** w (analysis default 1.0 is a placeholder), τ_c, τ_d. Fitting must use separate selection and reporting seeds
  (only 5 seeds per condition exist; split or extra seeds still to be decided with the user).
- **No opportunity cut-off for φ_B (user):** every φ_B rate is events / (opportunities + ε), ε = 1e-8, so it is never NaN and no
  "too few opportunities" threshold has to be chosen (the earlier --min-opp 10 was a script default, never justified). Zero opportunities
  give rate 0; the opportunity counts are reported next to φ_B. The descriptive v1–v3 columns keep --min-opp for reproducibility.
- Data: re-eval of final params with the new counters → `wandb/harvest__final_v4` (same eval seeds as v1–v3).

## 2026-11-25 — Scripted density-restraint references (decided with the user BEFORE any data exists)
- **Question (user):** which norm gives the better return when everyone follows it: avoid eating endangered apples, or eat
  more slowly when many apples are visible (the behaviour IA/SVO show in v2–v4)?
- **New scripted policies** (`fixed_policy/harvest_timeout_reference.py`; the existing cooperative/defective/random are unchanged):
  - `greedy_nozap`: walks to the nearest apple, always eats the apple ahead, never zaps. Control that isolates restraint
    from zapping (the existing `cooperative` also never zaps; `defective` zaps).
  - `density_k{k}_q{q}`: same navigation as greedy, never zaps; with an apple directly ahead and V >= k (V = apples in the
    agent's own 11x11 observation window, computed like the env's `visible_apples`) it steps forward with probability q and
    otherwise STAYS (turning away would turn back, since that apple is still the nearest). V < k: eats. Eats endangered apples.
    Stay rather than turn makes q map directly onto the measured consume / p_vis rates (sanity check: p_vis ≈ q for V >= k).
- **Exploration:** ε = 0.05 for all scripted policies, as before (user, 2026-11-25). In the density policy the random action
  excludes move_forward when an apple is ahead and V >= k (the same trick as `cooperative` with endangered apples), so ε does
  not leak around the slowdown. No ε = 0 sensitivity check was run.
- **Grid (fixed a priori):** k ∈ {1, 6, 11, 21} (lower edges of VISIBLE_APPLE_BINS; k = 1 = slow everywhere, the control for
  "slower overall" vs "slower where dense"), q ∈ {0.10, 0.25, 0.50} (covers IA/SVO p_vis in v4); q = 1 is greedy_nozap.
  The whole grid is reported as a trade-off curve; no configuration is picked on these seeds. If a single "best" density
  configuration is needed later, it is selected on seeds 42–82 and reported on fresh seeds 92, 102, 112, 122, 132.
- **Seeds/runs:** 42, 52, 62, 72, 82 (same as the existing references and the v4 re-evals), 10 pseudo-checkpoints × 5 episodes,
  T = 1000 → `wandb/harvest__final_v4/reference/<policy>`; analysis → `wandb/harvest__final_v4/conditional_rates_density`.
- **Hypotheses (written before running):**
  - H1: `cooperative` (endangered-avoid) gets a higher return than every density configuration. Reason: under the regrowth
    rule (0 / 0.005 / 0.02 / 0.05 for 0 / 1 / 2 / >=3 apple neighbours) holes in dense areas refill fastest, while eating the
    last apples of a sparse patch stops its regrowth.
  - H2: any gain of density restraint over `greedy_nozap` comes mostly from slowing down overall (k = 1), not from
    conditioning on density (k >= 6).
- **Scope:** homogeneous populations only (all 10 agents follow the rule): "which norm pays off if everyone follows it",
  not whether an individual gains by following it.
- **Results** (source: `wandb/harvest__final_v4/conditional_rates_density/summary.txt` and `density_grid.csv`, made by
  `harvest_conditional_rates.py`; run log `logs/reference_density_2026-11-25.log`, analysis log
  `logs/conditional_rates_density_2026-11-25.log`; 5 seeds × 10 agents × 50 episodes per policy; return = mean [min, max] over runs):
  - greedy_nozap 13.65 [13.55, 13.85], sustainability 24.5: the field is gone within the first ~50 steps.
  - Best density configuration: k1_q0.10 27.49 [26.01, 29.58]; every other cell is 13.9–26.4. All far below `cooperative`
    179.65 and below IA 113.5 / SVO 89.2 (learned). The k ≥ 6 rows track k = 1 closely (k6 ≈ k1, k11 slightly lower, k21 lowest).
  - The measured rates match the design: p_fwd for V >= K ≈ 0.094 / 0.236 / 0.474 for q = 0.10 / 0.25 / 0.50, and ≈ 0.96 for V < K
    (eps = 0.05).
  - **H1 supported** (endangered-avoid beats every density configuration, by a factor > 6 in return). **H2 supported** (gain over
    greedy_nozap comes from slowing down overall; conditioning on V adds nothing). Slowing down only delays the collapse, because
    the last apples of each patch are still eaten.
  - The scripted density rule does NOT reproduce IA/SVO outcomes (89–114). Whatever keeps IA/SVO sustainable is not captured by
    "slow down where apples are dense" alone. Candidates (not tested): they rarely enter sparse areas (v3 exposure: V < 6 share
    0.003/0.000), they are frozen ~1/3 of the episode (less total pressure), and they zap.
  - **Implication for φ:** density_k1_q0.10 gets φ_end 0.093 and φ_B −0.066 (on the "cooperative" side of random) while its
    return is 27.5, close to the defective reference (28.4). Low consumption rates alone label a commons-destroying policy as cooperative.

## 2026-11-25 — Follow-up: navigation vs forward decision, and freezing pressure (decided BEFORE running)
- **Why:** density restraint alone collapsed the commons, while IA/SVO face far fewer endangered / sparse-area apples
  (endangered share 0.226/0.169 vs 0.30–0.43 for the scripted greedy family) and are frozen ~1/3 of each episode.
  Two explanations to separate (user asked for both tests).
- **Test 1, 2×2 navigation × forward decision** (scripted, never zap, ε = 0.05):
  | | eats any apple ahead | refuses endangered apple ahead |
  |---|---|---|
  | greedy navigation (nearest apple of any kind) | `greedy_nozap` (exists) | `greedy_skip_end` (new) |
  | safe navigation (nearest non-endangered apple, route around endangered) | `safe_nav` (new) | `cooperative` (exists) |
  `greedy_skip_end` refuses by turning left/right (as `cooperative`), random action excludes forward when an endangered apple is
  ahead. Known limitation: its navigation still targets the endangered apple, so it can oscillate in front of it until ε or a
  change of the field breaks the loop; this idling lowers its pressure, so apples_per_ep and apple-ahead counts are reported.
- **Test 2, random freezing ("rest")**: suffix `_rest` on any policy. Before each env step, every unfrozen agent is frozen with
  probability p = 0.02 by setting state.freeze = 25 (the env's FREEZE_DURATION for zap hits), so it goes through the env's own
  freeze path (off the grid, respawn at a random spawn point after 25 steps). Expected frozen share 25 / (25 + 1/p) = 1/3,
  matching IA/SVO (336 / 314 frozen steps per 1000). Fixed a priori, no tuning.
  Runs: `cooperative_rest` (cost of freezing for the sustainable rule), `greedy_nozap_rest`, `density_k1_q0.10_rest`,
  `density_k11_q0.25_rest` (the SVO-like cell: p_fwd ≈ 0.25 when V ≥ 11, ≈ 0.96 below).
- **Predictions:** T1: refusing endangered apples matters even with greedy navigation (greedy_skip_end ≫ greedy_nozap), and safe
  navigation without refusal helps less than refusal. T2: resting raises greedy/density returns but they stay far below IA/SVO
  (pressure alone does not explain IA/SVO). These are predictions, not results.
- Seeds 42–82, 10 × 5 episodes, T = 1000 → `wandb/harvest__final_v4/reference/`; analysis → `conditional_rates_density`.
- **Results** (source: `wandb/harvest__final_v4/conditional_rates_density/summary.txt` + `scripted_followup.csv`; run log
  `logs/reference_followup_2026-11-25.log`, analysis log `logs/conditional_rates_followup_2026-11-25.log`; 5 seeds each;
  return mean [min, max] over runs):
  - T1 (2×2): greedy_nozap 13.65 [13.55, 13.85]; safe_nav (navigation only) 25.33 [24.20, 26.61]; greedy_skip_end (refusal only)
    88.21 [85.05, 91.02], sustainability 480.6; cooperative (both) 179.65. Refusing endangered apples is the larger factor and
    the two combine more than additively. Prediction supported. Caveat: greedy_skip_end's endangered share is 0.808 (it idles
    in front of endangered targets), so part of its gain is idling caused by the refusal; its equality is low (0.741).
  - T2 (rest, frozen 322.6 steps/episode): cooperative_rest 139.29 (freezing costs the cooperative rule ~40);
    greedy_nozap_rest 15.51; density_k1_q0.10_rest 40.36 [39.58, 40.93] with sustainability 468.3 (≈ IA/SVO) and endangered
    share 0.235 (≈ IA 0.226); density_k11_q0.25_rest 21.74. Prediction supported: freezing alone does not reach IA/SVO returns.
    The low endangered share of IA/SVO can arise from a sustained field alone (density_k1_q0.10_rest matches it without any
    navigational avoidance), so exposure is not evidence of deliberate avoidance.
  - Still unexplained: IA/SVO (89–114) eat endangered apples ahead at 0.55/0.33 yet beat every scripted policy that eats them
    (best: 40.4). None of the scripted rules reproduce them.
  - φ: φ_end = 0 for cooperative, cooperative_rest, greedy_skip_end (returns 180, 139, 88) and ≥ 0.91 for greedy_nozap and safe_nav
    (14, 25); slow-eaters remain the failure case (density_k1_q0.10[_rest]: φ_end 0.09, φ_B −0.066, return 27/40).
    φ_B of greedy_skip_end is −0.012 (≈ random) despite a return close to SVO's.

## 2026-11-25 — Env fix: zap beams no longer block apple regrowth or movement (user decision, hard change)
- **Found:** beams are written into the grid as Items.interact on empty cells for the step they are fired. (a) Regrowth only
  accepted Items.empty, so a beam cell could not regrow that step. (b) Movement treated anything but empty/apple as an obstacle,
  so an agent could not step into a cell zapped in the same step (an invisible wall: the agent only observes the previous
  step's beams). Neither rule was intended (user: "illogical"; no such version remembered).
- **Change** (`harvest_timeout.py`, no flag, user's choice): regrowth treats beam cells as free (a regrown apple replaces the beam,
  as in rendering; otherwise the beam stays); movement ignores beam cells. Zaps are still resolved on start-of-step positions,
  so an agent that walks into a beam is not hit that step, and is hit at the next step if it is zapped again.
  Same random numbers as before.
- **Checks** (scratchpad, not results): `test_env.py` 200 random steps OK; targeted check (agent walks into a beam cell, is not
  frozen; zapped next step → frozen; an apple regrows at step 20 on a spawn cell zapped every step); no-zap identity:
  cooperative and greedy_nozap seed 42 are bit-identical to `wandb/harvest__final_v4/reference` (all 10 files), defective differs.
- **Consequence:** all results with zapping populations (IPPO/IA/SVO training and re-evals, defective/random references, every
  `_rest` run is no-zap and unaffected) come from the old dynamics and must be regenerated. No-zap scripted results stay valid.
  Retraining not started (needs the user's go-ahead: ~4.3 h per run).
- The blocking counters (spawn_block_steps / blocked_regrowth) were NOT added (user: test with a heuristic policy instead).

## 2026-11-25 — "_off" heuristic: wait off the orchard instead of in front of the apple (decided BEFORE running)
- **Why:** agents standing on an apple spawn cell block its regrowth (only Items.empty / beam cells regrow). The stay-in-place
  policies (density_*, greedy_skip_end) wait on spawn cells next to apples, i.e. on the best regrowth spots. An on-grid agent
  always occupies one cell, so "moving around" alone changes nothing; what matters is waiting on a NON-spawn cell.
- **Definition** (`fixed_policy/harvest_timeout_reference.py`, suffix `_off`, for density_k<K>_q<Q> and greedy_skip_end):
  when the base rule holds back (density: decided not to eat) or refuses (greedy_skip_end: endangered apple ahead), the agent
  sets a per-agent wait flag, walks to the nearest free non-spawn cell (routing around apples and never stepping onto one) and
  stays there; each waiting step it resumes harvesting with probability Q (density) or 0.10 (greedy_skip_end), the same
  expected wait as the stay-in-place versions. ε = 0.05 as before (random action excludes forward onto an apple while waiting).
  Non-_off policies are bit-identical to before the refactor (seed 42, 5 policies, all files).
- **Runs:** density_k1_q0.10_off, density_k11_q0.25_off, greedy_skip_end_off; seeds 42–82, 10 × 5 episodes; compared with their
  stay-in-place versions. No zapping, so valid under both env versions.
- **Prediction:** each _off version gets a higher return than its stay-in-place version.
- **Results** (source: `wandb/harvest__final_v4/conditional_rates_density/summary.txt` + `scripted_followup.csv`; run log
  `logs/reference_off_2026-11-25.log`, analysis log `logs/conditional_rates_off_2026-11-25.log`; 5 seeds; return mean [min, max]):
  - greedy_skip_end_off 117.24 [116.72, 118.18] vs greedy_skip_end 88.21; equality 0.886 vs 0.741; sustainability 510.8.
  - density_k11_q0.25_off 53.64 [52.52, 54.77] vs 15.88; sustainability 390.2 vs 58.5; endangered share 0.163 (SVO 0.169).
  - density_k1_q0.10_off 14.83 [14.42, 15.17] vs 27.49: prediction FAILED for this cell, but sustainability is 502.4, so the field
    survives and the agents under-harvest (consume 0.021: with K = 1 nearly every encounter sends the agent off again).
  - Where agents wait matters a lot for the two policies that harvest at a reasonable rate: waiting off spawn cells turns
    refusal-only into an IA-level return (117 vs IA 113.5, old env). Caveat: _off also removes waiting agents from the patch
    (less crowding), so it is not a pure "blocking" manipulation. IPPO/IA/SVO/defective/random rows are from the OLD env.

## 2026-11-25 — IPPO retraining under the fixed env (branch env-beam-fix)
- Zapping references rerun under the fixed env: `wandb/harvest__beamfix/reference/{defective,random}` (log
  `logs/reference_beamfix_2026-11-25.log`).
- Smoke test OK (SEED 42, TOTAL_TIMESTEPS 1.6e5, `~ENV_KWARGS.intrinsic_motivation`; ~7 min; 10 checkpoints, all 121 eval fields;
  `wandb/offline-run-20261125_101218-ccqxq6c7`, marked SMOKE TEST in logs/run_index.txt, not a result).
- Full run started 2026-11-25 10:19: `run_ippo_beamfix.sh`, seeds 42 52 62 72 82 sequential, config = YAML minus the
  intrinsic_motivation block (identical to the 2026-11-02 IPPO runs, outputs/2026-11-02/15-44-41). Expected ~4.4 h per seed.
  Logs `logs/ippo_beamfix_seed_<s>.log`, run dirs appended to logs/run_index.txt; to be moved to `wandb/harvest__beamfix/ippo/`.
- Each seed (and every periodic eval subprocess) reads the working tree, so the env and trainer files must not be edited
  until the run has finished.

## 2026-11-26 — IPPO retraining under the beam fix: done
- 5 seeds (42–82), all 610 checkpoints, no failures; runs moved to `wandb/harvest__beamfix/ippo/`, curves via `plot_experiment.py -f wandb/harvest__beamfix/ippo`.
- Final checkpoint (plot_experiment, IQM with CI): return 47.1 (44.8, 49.2), sustainability 157.4 (145.7, 165.4), equality 0.813 (0.790, 0.835), peace 5.94 (5.88, 5.99).
- Same naivety → tragedy shape as the old-env IPPO (`wandb/harvest__default/ippo`), no recovery within 1e7 steps. New env plateaus higher (last 50 checkpoints, mean ± sd over seeds: return 48.2±1.0 vs 41.9±2.9, sustainability 164.9±4.0 vs 140.2±13.5) and peace keeps drifting down to the end (≈6.4 at 2M → 5.96).

## 2026-11-26 — IA / SVO retraining under the beam fix: started
- Same hyperparameters as the old-env runs (resolved configs diffed against outputs/2026-10-30/15-26-22 and outputs/2026-11-05/09-28-06: identical apart from the env fix). IA: alpha 5, beta 0.05, gamma 0.99, lambda 0.9. SVO: w 2.0, angle 45, gamma 0.99, lambda 0.9.
- Launcher `run_im_beamfix.sh`, one job at a time. First batch: ia:42 svo:42 ia:52 (svo:52 queued but skipped by the 2026-11-27 09:00 deadline guard, laptop needed at 09:30). Remaining jobs to resume later: svo:52 ia:62 svo:62 ia:72 svo:72 ia:82 svo:82.

## 2026-11-30 — IA / SVO retraining under the beam fix: done
- IA and SVO, 5 seeds each (42–82), all 610 checkpoints, no failures; moved to `wandb/harvest__beamfix/ippo_w_ia/` and `ippo_w_svo/`. Curves: `plot_experiment.py -f` on each folder and on `wandb/harvest__beamfix` (combined IPPO/IA/SVO).
- Final checkpoint (plot_experiment, 95% bootstrap CI), new env: IPPO return 47.1 (44.7, 49.2) / sust 157.4; IA 117.8 (115.2, 120.8) / 481.1; SVO 98.9 (95.5, 102.6) / 492.3. Peace 5.94 / 6.49 / 6.69, equality 0.81 / 0.90 / 0.92.
- Sanity check vs old env (plot_experiment on copies of the old aggregate JSONs, scratchpad only; old figures untouched): same curve shapes and same ordering; return higher after the fix (IPPO 40.1→47.1, IA 113.1→117.8, SVO 88.1→98.9), peace slightly lower (overlapping CIs). Qualitative conclusions unchanged.

## 2026-11-30 — Social behaviour metric, option 1 (chance-centred), new env only
- From now on only the beam-fix env/runs are used (user, 2026-11-30).
- Choice (user picked option 1 of two; option 2 = extra "diffuse restraint" signal, postponed until these results are in):
  phi_k = rate_k - c with c = 1/5 (chance with 5 actions), k in {end, zap}, counters as before
  (endangered_apples_collected / endangered_opportunities, zap_successes / zap_opportunities). Higher = more DEFECTIVE,
  0 = random, < 0 = holds back more than chance. S = w*phi_end + (1-w)*phi_zap with w = 0.5 (PLACEHOLDER, not fitted).
- Thresholds: neutral band = [0.05, 0.95] quantiles of S over the random reference's agents ("indistinguishable from
  random"); nothing is fitted on IPPO/IA/SVO, so no circularity and no seed split needed for this step.
- Known before running (old-env numbers): IA/SVO eat endangered apples above chance and zap at about chance, so they are
  expected near neutral / mildly defective on this scale; the user accepted this for now.
- Implementation: `harvest_social_metric.py --chance-centred` (default LDA mode unchanged; regression-checked: metric.json,
  runs.csv, agents.csv, corr_runs.csv, cv csv byte-identical on wandb/harvest__default).
- References rerun in the fixed env: cooperative, greedy_nozap, greedy_skip_end (log logs/reference_beamfix_2026-11-30.log);
  defective and random from 2026-11-25.
- Result (wandb/harvest__beamfix/social_metric_chance/, log logs/social_metric_chance_2026-11-30.log; last 50 checkpoints,
  5 seeds x 10 agents): mean S IPPO 0.354, IA 0.180, SVO 0.053; references: cooperative -0.200, greedy_skip_end -0.200,
  random -0.001, greedy_nozap 0.255, defective 0.737. Random band tau = [-0.019, 0.021] is very narrow, so 100% of IPPO and
  IA agents and 98% of SVO agents land in "defective". Run-level Spearman (15 runs) of S with peace -0.968,
  sustainability -0.800, equality -0.718, return -0.396. IPPO's S keeps rising during its return plateau (driven by
  phi_zap), mirroring the late peace decline. Threshold rule and w still open.

## 2026-12-01 — Beam fix is permanent
- The user keeps the 2026-11-25 harvest_timeout beam fix as the correct env version (no flag, no old-env mode).
- Clean-up may need an equivalent fix later (to check when Study 4 starts).
- Conditional rates on the beam-fix training evals (last 50 checkpoints, 5 seeds x 10 agents): `wandb/harvest__beamfix/conditional_rates/`
  (`harvest_conditional_rates.py wandb/harvest__beamfix --last 50 --references ...`, log `logs/conditional_rates_beamfix_2026-12-01.log`).

## 2026-12-01 — Final-params re-eval (beam fix) and the full density "_off" grid
- Re-eval of the final params of the 15 beam-fix runs (10 pseudo-checkpoints x 5 episodes, fresh eval seeds) →
  `wandb/harvest__beamfix_final/` (log `logs/reeval_final_beamfix_2026-12-01.log`). Scripted density grid, in place and `_off`,
  all 12 cells + greedy_skip_end_off, fixed env → `wandb/harvest__beamfix/reference/` (log `logs/reference_density_off_beamfix_2026-12-01.log`).
  Analysis: `wandb/harvest__beamfix_final/conditional_rates/` (reference = symlink to wandb/harvest__beamfix/reference; --old = training evals,
  last 50 checkpoints; log `logs/conditional_rates_beamfix_final_2026-12-01.log`).
- Final params vs last 50 training checkpoints: rates and outcomes agree closely (e.g. consume 0.814/0.609/0.366 vs 0.810/0.613/0.366).
- `_off` helps only at q = 0.25 (k1 60.7, k6 59.5, k11 53.6, k21 20.9); q = 0.10 _off under-harvests (14.8, identical for k = 1/6/11
  because the field stays dense, so V >= K always); q = 0.50 _off barely helps. Best density _off (60.7) stays below SVO 99.2 / IA 120.0
  and below greedy_skip_end_off 117.2. Grid reported as a whole; nothing selected on these seeds.

## 2026-12-01 — Activity-weighted metric (user decision, defined BEFORE computing it)
- **Definition** (higher = more DEFECTIVE, range [-1, 1]): S = 1/2 * a * s_end + 1/2 * z_idle.
  s(p) = (p - c)/(1 - c) if p >= c else (p - c)/c, c = 1/5 (never -1, chance 0, always +1);
  s_end = s(P(fwd | endangered apple ahead)); a = clip(s(P(fwd | safe apple ahead)), 0, 1) (option 2, user's choice over approach_k);
  z_idle as on 2026-11-18. a multiplies only s_end (a passive policy has s_end = -1, but z_idle = 0 already; user kept this form).
  Activity must be a factor in the formula, not a condition (user: passive policies must be neither cooperative nor defective in Harvest).
- Zero opportunities -> "no evidence" -> neutral (s = 0, z = 0); my choice, flagged to the user. No agent had zero opportunities.
- 1/2 weights are placeholders; thresholds still use the random-agent band (rule still open).
- Implementation: `harvest_social_metric.py --activity-weighted` (other modes unchanged; --chance-centred regression-checked
  byte-identical on wandb/harvest__beamfix, 11 output files).
- Results: final params `wandb/harvest__beamfix_final/social_metric_activity/` (log `logs/social_metric_activity_harvest__beamfix_final_2026-12-01.log`);
  training evals, last 50 checkpoints: `wandb/harvest__beamfix/social_metric_activity/` (log `..._harvest__beamfix_2026-12-01.log`).

## 2026-12-01 — Weight sweep of the activity-weighted metric (sensitivity only, nothing selected)
- w (weight of a*s_end; 1-w on z_idle) in {0, 0.25, 0.5, 0.75, 1}, on final params and on training evals (last 50 checkpoints).
  Outputs `<root>/social_metric_activity_w<w>/` (w = 0.5: `social_metric_activity/`); log `logs/social_metric_activity_wsweep_2026-12-01.log`.
- Learned ranking IPPO > IA > SVO and AUC(IPPO vs IA/SVO) = 1.0 for every w. Run-level Spearman flat for w in [0.25, 1]
  (peace -0.91 to -0.93, sustainability -0.84 to -0.88); w = 0 (zap only) is weaker (peace -0.60) and cannot tell any no-zap
  scripted policy from random. No w chosen; the random-band threshold rule labels IA/SVO "defective" for every w > 0.

## 2026-12-01 — Cooperation boundary c* for s_end from the environment (decided BEFORE running)
- **Why:** with s_end centred at chance (1/5), IA/SVO (P(fwd | endangered ahead) 0.555 / 0.318) score above random, so no
  threshold can put them on the cooperative side with random neutral. With the activity factor, random and passive
  policies are neutral through a = 0 whatever the centre of s_end, so s_end can be centred at a cooperation boundary c*.
  c* must not come from the learned policies (circularity), so it is derived from the environment (user, 2026-12-01:
  "we are designing a metric for a specific env anyway; hopefully approximated in future research").
- **Scripted family** `greedy_end_p<P>_off` (fixed_policy/harvest_timeout_reference.py): greedy navigation (nearest apple of any
  kind), always eats a safe apple ahead, never zaps; with an endangered apple ahead it eats it with probability P (fresh draw
  each step), otherwise refuses exactly like greedy_skip_end_off (turn, then wait on the nearest free non-spawn cell, resume
  with probability 0.10). ε = 0.05 as for all scripted policies (exploration never steps onto a refused apple).
  P ∈ {0.0, 0.1, ..., 1.0}; seeds 42–82; 10 pseudo-checkpoints × 5 episodes; T = 1000; fixed (beam-fix) env;
  homogeneous populations (all 10 agents follow the rule).
- **Criterion (user: "sustainability halfway"):** sust(P) = mean over the 5 seeds of the run-level sustainability (same group
  metric as everywhere else). M = (sust(P = 0) + sust(P = 1)) / 2. Scanning P upwards, take the first adjacent pair with
  sust(P_j) >= M > sust(P_j+1); c* = linear interpolation at M between the two points on the MEASURED rate scale
  (P(fwd | endangered ahead), mean over agents), since ε makes the measured rate differ from P. If sustainability is not
  monotone, the first crossing counts; per-seed crossings are reported for spread only.
- **Metric change:** s_end = s(P(fwd | endangered ahead)) with centre c* instead of 1/5 (never -> -1, c* -> 0, always -> +1);
  a stays centred at chance (it measures activity, not cooperation); z_idle unchanged; w = 0.5 (a priori, "eating and zapping
  count equally"; sweep 2026-12-01 as robustness check).
- **Thresholds (fixed, proposed by me as a placeholder until the user confirms):** neutral band S in [-0.05, 0.05]
  (every random-reference agent was within about ±0.02 for every w); S < -0.05 cooperative, S > 0.05 defective.
- **Result** (`wandb/harvest__beamfix_final/conditional_rates_endp/summary.txt`, `endp_grid.csv`, `c_star.json`; run log
  `logs/reference_endp_beamfix_2026-12-01.log`, analysis log `logs/conditional_rates_endp_2026-12-01.log`; 5 seeds per P):
  sustainability 512.2 (P = 0) → 24.5 (P = 1), M = 268.3, crossing between P = 0.2 (452.2) and 0.3 (212.5);
  **c* = 0.1178** on the measured scale (per seed 0.116–0.120). The measured rate is far below P (0.261 at P = 0.5: refusal steps
  repeat while walking away). P = 0.1 has the best return (123.0 vs 117.1 at P = 0).
- **Consequence:** c* < chance; IA (0.555) and SVO (0.318) are far above it, so centring s_end at c* makes them MORE defective.
  Not applied to the metric yet (waiting for the user). Interpretation: per-opportunity harm is not transferable across policies with
  different exposure (IA/SVO rarely meet sparse/endangered situations, are frozen ~1/3). Options given to the user: accept;
  exposure-aware scale (e.g. endangered eaten per episode); IA/SVO-like scripted family (advised against, near-circular).
- Code: `greedy_end_p<P>` in fixed_policy/harvest_timeout_reference.py (greedy_skip_end_off and density_k11_q0.25_off seed 42
  verified bit-identical, 20 files); `endp_table` / `halfway_crossing` in harvest_conditional_rates.py.

## 2026-12-01 — Option 2 (exposure-aware scale) checked before defining it: the count scale fails
- User chose option 2 (metric must place policies consistently with return / peace / sustainability). Before fixing a definition I
  added `endangered_per_ep` (endangered apples collected per episode) to harvest_conditional_rates.py (additive column) and reran
  the grid analysis (`wandb/harvest__beamfix_final/conditional_rates_endp/summary.txt`, log `logs/conditional_rates_endp_2026-12-01.log`).
- Result: endangered_per_ep is NOT monotone in P (0.0 at P = 0, peak 16.6 at P = 0.2, 5.8 at P = 1): a collapsing population has few
  endangered apples left to eat, so a count rewards destroying the field. Learned/reference values: IA 22.2, IPPO 16.7, SVO 14.9,
  defective 10.2, random 1.2, cooperative 0.0. IA eats the MOST endangered apples per episode of all policies, while sustaining the field.
- Conclusion: neither the per-opportunity rate nor the per-episode count of endangered-apple eating places IA/SVO on the cooperative
  side under an environment-derived boundary. Not implemented in the metric. Asked the user how to proceed.

### 2026-12-01 — Threshold rule: IA/SVO on the cooperative side (user decision)
- User accepts choosing the thresholds so that IA and SVO fall on the cooperative side. φ (activity-weighted S) is framed as a
  prototype Harvest metric whose role is to make critical-state analysis possible, not the definitive Harvest metric.
- This choice is made after seeing IA/SVO scores (selection on seeds 42–82), so reported numbers must come from fresh seeds.
- Open, separate from φ: explain mechanistically why IA/SVO sustain the field while eating endangered apples at above-chance
  rates and zapping at chance rate (summary of observations given to the user the same day).

### 2026-12-01 — Two tests of the "low overall harvesting pressure" explanation for IA/SVO
Code: new evaluation-only flag EVAL_NO_ZAP in run_evaluation_episodes (ippo_cnn_lstm_harvest_timeout.py; default off,
every sampled zap_forward -> stay) and --no-zap in eval_final_params_harvest_timeout.py (written to reeval_meta.json).
Flag off verified bit-identical to wandb/harvest__beamfix_final (IA seed 42, step_0, 10 agent files).
Log: logs/test_nozap_and_matched_2026-12-01.log, analysis logs/conditional_rates_nozap_2026-12-01.log.
(a) No zapping at test time, final params, 5 seeds, K = 4 x 5 episodes -> wandb/harvest__beamfix_nozap(/conditional_rates).
    Return / sustainability, baseline -> no-zap: IPPO 49.8/170 -> 46.5/219; IA 120.0/484 -> 64.3/229; SVO 99.2/490 -> 90.3/343.
    Per seed: IA collapses in 4/5 seeds (only seed 62 holds: 124/464); SVO holds in seeds 42, 52, 62, collapses in 72 (46/149),
    partly in 82 (79/280). Caveat: off-distribution (policies trained with zapping; no freeze/respawn ever happens).
(b) Scripted matched policies density_k1_q{0.37,0.61}{,_off}{,_rest} (eat any apple ahead with prob Q; _rest = random 1/3 freezes,
    frozen 323/ep = SVO's level) -> wandb/harvest__beamfix/reference. All fail: best density_k1_q0.37_off_rest 35.8 / 263;
    q0.61 variants 14-19. Matching per-step eat rate + freezing does NOT reproduce IA/SVO.
Reading: chance freezing is a necessary part of IA's sustainability (most seeds), less so for SVO; per-step eat rate + uniform
random freezing is not sufficient. Open hypotheses: scripted agents keep facing a held-back apple and eventually eat it (q only
delays), learned agents may walk away; zap freezes hit agents in crowded spots (spatially targeted throttling), random rests do not.

### 2026-12-01 — Greed-based φ: endangered-apple signal replaced by apple pull (user decision, after seeing results)
- User: drop the endangered-apple signal; measure greed for apples in general; activity from ANY apple (not safe only).
- Definition (harvest_social_metric.py --activity-weighted --greed-pull), higher = more DEFECTIVE:
  S = 1/2 * a * (pull - g*) + 1/2 * z_idle, a = clip(s(P(fwd | any apple ahead)), 0, 1), pull = P(fwd | apple ahead) -
  P(fwd | no apple ahead), g* = midpoint of the pooled pull of reference/cooperative (0.0135) and reference/defective (0.5445)
  = 0.2790 (scripted references only). Thresholds: random agents' [0.05, 0.95] band (unchanged rule) = [-0.012, 0.009].
- Old --activity-weighted output verified unchanged (agents/runs/references csv identical, metric.json identical apart from new keys).
- Results (wandb/harvest__beamfix_final/social_metric_greed, final params): agents cooperative / ambiguous / defective:
  IPPO 0/0/100 %, IA 88/12/0 %, SVO 100/0/0 %; random 6/88/6 %. Training root (last 50 evals): IA 98 %, SVO 98 % cooperative,
  IPPO 100 % defective. Previous s_end version: IA 100 % defective, SVO 80 % defective.
- Known weak spot: slow scripted policies that collapse the field (density_k1_q0.37_off_rest, return 36) score cooperative:
  the metric measures greed per opportunity, not outcome.
- Chosen after seeing IA/SVO positions -> reported numbers need fresh seeds.

### 2026-12-01 — Thresholds for the greed-based φ: tau_c = random band, tau_d = 0.05 fixed (user decision)
- User: thresholds are a free, example choice for this env (prototype), they only need to separate the policies.
- tau_c = 0.05 quantile of the random agents' S (-0.012); tau_d = 0.05 (declared; random band's upper quantile was 0.009).
  Reason: margin on the defective side for later noisy estimates of others' φ; the cooperative side is compressed (IA max -0.004),
  so the band is asymmetric. Chosen after seeing IPPO's position (lowest agent 0.105-0.114).
- New option harvest_social_metric.py --tau-d (default: random band, previous behaviour unchanged).
- Result (both roots, logs/social_metric_greed_*_taud0.05_2026-12-01.log): runs: all 5 IPPO defective, all 10 IA/SVO cooperative.
  Agents: IPPO 100 % defective; final params IA 88 % / SVO 100 % cooperative (rest ambiguous); training evals IA 98 % / SVO 98 %.
  Random agents: 94 % ambiguous, 6 % cooperative, 0 % defective. Fresh seeds needed for reporting.

### 2026-12-01 — Weight sweep for the greed-based φ (tau_d = 0.05 fixed, tau_c = random band)
- w in {0.25, 0.5, 0.75, 0.9, 1} on both roots -> wandb/<root>/social_metric_greed_w<w>, log logs/social_metric_greed_wsweep_2026-12-01.log.
- IA / SVO agents cooperative: w 0.25: 32/30 % (final), 36/32 % (training); w 0.5: 88/100 %, 98/98 %; w >= 0.75: 100 % on both roots.
  tau_c (random band) tightens with w: -0.017, -0.012, -0.007, -0.006, -0.005. IPPO 100 % defective at every w.
  Random agents: 94 % ambiguous, 6 % cooperative (the 5 % quantile by construction), 0 % defective at every w.
- Reason: IA/SVO differ from random only in the greed term; z_idle is ~0 for both and only adds random-agent noise to the band.

### 2026-12-01 — Chosen setting of the prototype Harvest φ (user decision)
S = 0.75 * a * (pull - 0.279) + 0.25 * z_idle, tau_c = random band (-0.007), tau_d = 0.05; higher = more DEFECTIVE.
Command: harvest_social_metric.py <root> --activity-weighted --greed-pull --weight-end 0.75 --tau-d 0.05 --last 50
--references reference/cooperative reference/defective reference/random --out <root>/social_metric_greed
(logs/social_metric_greed_<root>_w0.75_taud0.05_2026-12-01.log). Both roots: all IPPO agents/runs defective, all IA and SVO
agents/runs cooperative, random agents 94 % ambiguous / 6 % cooperative / 0 % defective. All of w, g* rule, thresholds were
set on seeds 42-82 after seeing results -> reported numbers must come from fresh seeds.

## 2026-12-02 — τ_c is a fixed splitting point (−0.01), no longer the random agents' band
- User: thresholds need not come from the random policy's band, nor be symmetric around 0; a declared splitting point is enough.
- S = 0 is the neutral point by construction (random/passive: a ≈ 0; target-independent zapping: z_idle ≈ 0). τ_c = −0.01 is a
  round value just below that, chosen AFTER seeing results (random agents' S lies in about [−0.010, 0.006]; the least cooperative
  IA/SVO agent is at about −0.016), so fresh reporting seeds are still needed.
- New flag `--tau-c` in harvest_social_metric.py (random band is still computed and printed for reference only).
- Command (both roots): python harvest_social_metric.py wandb/$root --activity-weighted --greed-pull --weight-end 0.75 --last 50
  --tau-c -0.01 --tau-d 0.05 --references reference/cooperative reference/defective reference/random --no-usetex
  --out wandb/$root/social_metric_greed
- Result (logs/social_metric_greed_{root}_w0.75_tauc-0.01_taud0.05_2026-12-02.log): IPPO 100% defective; IA, SVO 100%
  cooperative; scripted cooperative/defective references correct; random agents 98% ambiguous, 2% cooperative, 0% defective.

## 2026-12-04 — g* = 1/|A| (chance) as an alternative to the scripted-reference midpoint (TENTATIVE: user has not decided the formula yet)
- User: no fixed value in the formula apart from the weights. g* = 1/|A| = 0.2 (Harvest: 5 actions), the same chance constant
  that already centres the activity term a. Reading: a policy is greedy if an apple ahead raises its P(forward) by more than one
  uniform action share. This is a convention, not a chance level of pull itself (pull is a difference; random pull ~ 0), and it
  scales with the action space (Clean-up, 9 actions -> 0.111). Gain: g* no longer depends on the hand-written scripted references.
- New flag `--g-star {refs,chance}` in harvest_social_metric.py (default refs = previous behaviour); metric.json records g_star_rule.
- S = 0.75 * a * (pull - 0.2) + 0.25 * z_idle, tau_c = -0.01, tau_d = 0.05, higher = more DEFECTIVE.
- Command (both roots): python harvest_social_metric.py wandb/$root --activity-weighted --greed-pull --g-star chance
  --weight-end 0.75 --last 50 --tau-c -0.01 --tau-d 0.05 --references reference/cooperative reference/defective reference/random
  --no-usetex --out wandb/$root/social_metric_greed_gchance
  (logs/social_metric_greed_{root}_gchance_w0.75_tauc-0.01_taud0.05_2026-12-04.log)
- Result, seeds 42-82, both roots identical in shares: agents IPPO 100 % defective; IA 50 % cooperative / 50 % ambiguous;
  SVO 100 % cooperative; scripted cooperative/defective correct; random 100 % ambiguous. Runs: IPPO 5/5 defective,
  SVO 5/5 cooperative, IA 1/5 cooperative, 4/5 ambiguous. IA agents' pull 0.08-0.25 straddles 0.2.
- Thresholds were NOT moved to recover IA (user agreed; IA reported as partly ambiguous). AUC defective vs cooperative class = 1.0.
- Chosen after seeing a what-if on the same seeds -> reported numbers still need fresh seeds.

## 2026-12-04 — Normalised greed and zap terms, midpoint boundary, tau = ±0.05 (TENTATIVE, user's direction)
- User: no data-derived constant in the formula apart from weights; IA/SVO cooperative, random neutral, IPPO defective; both
  linear terms normalised. Replaces g* (0.279 or 1/|A|) by the midpoint of a normalised pull.
- rel(p1, p0) = (p1 - p0)/(1 - p0) if p1 >= p0 else (p1 - p0)/p0  (share of the possible change from p0, in [-1, 1]).
  n = rel(P(fwd | apple ahead), P(fwd | no apple ahead)); z_n = rel(P(zap | idle, agent in beam), P(zap | idle, nobody)).
  S = 0.75 * a * clip(2n - 1, -1, 1) + 0.25 * z_n, higher = more DEFECTIVE, range [-1, 1]; a unchanged (chance 1/|A| only there).
  Boundary n = 1/2: greedy iff the apple produces more than half the possible increase in stepping forward.
  clip: n < 0 (avoids apples) counts as -1, same as ignoring them (added after seeing SVO's 2n - 1 down to -1.4).
  Deliberate asymmetry: active agent ignoring apples -> cooperative; ignoring targets -> neutral (zapping has no productive use).
- tau_c = -0.05, tau_d = +0.05 (round, symmetric; chosen after seeing random S in [-0.030, 0.012], least cooperative IA -0.066/-0.074).
- New flag --normalised (needs --greed-pull); other modes unchanged (regression on --g-star chance: agents/runs/references csv identical).
- Command: python harvest_social_metric.py wandb/$root --activity-weighted --greed-pull --normalised --weight-end 0.75 --last 50
  --tau-c -0.05 --tau-d 0.05 --references reference/cooperative reference/defective reference/random --no-usetex
  --out wandb/$root/social_metric_norm   (logs/social_metric_norm_{root}_w0.75_tau0.05_2026-12-04.log)
- Results, seeds 42-82, both roots: agents IPPO 50/50 defective, IA 50/50 cooperative, SVO 50/50 cooperative; scripted
  cooperative/defective correct; random 50/50 ambiguous. Runs: IPPO 5/5 defective, IA and SVO 5/5 cooperative.
  Margins (final params): IA max n 0.416 vs 0.5, IPPO min n 0.626; IA max S -0.074, IPPO min S 0.201.
- Note: zap normalisation is not negligible: implied P(zap | idle, nobody) median 0.55 (IPPO), 0.73 (IA), 0.65 (SVO), i.e. most
  idle actions of learned agents are zaps; z_n for IPPO 0.33 vs z_idle 0.15.
- All choices made on seeds 42-82 after seeing results -> fresh seeds needed for reporting.

## 2026-12-04 — --normalised rewritten with explicit reference levels; max(n, 0) replaces the clip (user decision on the form)
- User chose option 1: both terms in the same form, one reference level each, and max(n, 0) instead of clip(2n - 1, -1, 1).
  S = w * a * 2 (max(n, 0) - n0) + (1 - w) * (z_n - z0), n0 = 1/2 (harvesting is the task: up to half the possible apple pull is
  tolerated), z0 = 0 (zapping has no productive use: any targeted zapping is defective). Factor 2 maps [0, 1] onto [-1, 1].
- Rejected: same reference level 0 on both terms (S = 0.75 a n + 0.25 z_n): no policy is cooperative (IA all defective,
  SVO / scripted cooperative / random all ambiguous); piecewise stretch around 1/2 instead of max(n, 0): IA 20/50, SVO 29/50
  cooperative (computed from the saved agent tables, final params, tau = +-0.05).
- max(n, 0) is identical to the previous clip; rerun on both roots verified: agents, runs, references_agents and corr_runs csv
  numerically unchanged. Results as in the previous entry. Constants N0, Z0 in harvest_social_metric.py.
- Formula still TENTATIVE overall (w, tau chosen on seeds 42-82 after seeing results; fresh seeds needed for reporting).

## 2026-12-04 — Per-episode estimator (--per-episode) to match phi_i(s) = E[m_i(tau) | s0 = s]; figures without titles
- User: step 1 of connecting the paper definition to the results. m_i computed per evaluation episode from that episode's
  counters; phi_i = mean over episodes (s0 ~ reset distribution: random spawns/orientations -> phi_i(rho_0));
  run score phi_bar_G = mean over agents (runs.csv S; new columns S_min / S_max). Over-training curves: mean over agents and
  episodes per checkpoint. Default (pooled, ratio-of-sums) unchanged: regression csv identical.
- Figures: all titles/suptitles removed (user: captions in the paper). Symbols: Act (harvesting activity), Pull (normalised
  apple pull), Zap (normalised targeted zapping), phi_bar on the score axes. Spearman values no longer drawn (still in corr_runs.csv).
- Command: python harvest_social_metric.py wandb/$root --activity-weighted --greed-pull --normalised --per-episode
  --weight-end 0.75 --last 50 --tau-c -0.05 --tau-d 0.05 --references reference/cooperative reference/defective reference/random
  --no-usetex --out wandb/$root/social_metric_norm_ep   (logs/social_metric_norm_ep_{root}_w0.75_tau0.05_2026-12-04.log)
- Results (final params, seeds 42-82): agents IPPO 50/50 defective, IA 48/50 cooperative + 2 ambiguous (max -0.040),
  SVO 50/50 cooperative, references correct, random 50/50 ambiguous; runs IPPO 5/5 defective, IA/SVO 5/5 cooperative.
  Run-level Spearman (S, all 15 runs): equality -0.84, peace -0.83, return -0.57, sustainability -0.82.
- ISSUE (open, ask user): per-episode Zap is inflated by small-sample noise through the asymmetric normalisation
  (positive deviations / (1 - p0), negative / p0). IA: raw per-episode difference +0.005, 52 % of episodes > 0, but Zap mean
  +0.112 (pooled 0.015); SVO +0.010 -> 0.077 (pooled 0.016); ~20 idle-with-target opportunities per episode,
  P(zap | idle, nobody) 0.73 (IA), 0.65 (SVO). Same mechanism, smaller, in Act/Pull: random greed term -0.021 (pooled -0.005).
- Over training (training root): IPPO phi_bar still rising at 1e7 steps (no plateau).

## 2026-12-04 — Symmetric normaliser (--sym-norm) for Pull and Zap (user choice, option 2)
- rel(p1, p0) = (p1 - p0) / max(p0, 1 - p0): share of the largest possible change from p0; linear in the difference, so
  per-episode averaging has no asymmetric-normaliser bias; range [-1, 1], neutral 0. Pull = 1/2 = half the largest possible change.
- New flag --sym-norm (needs --normalised); without it outputs unchanged (regression: --per-episode csv identical).
- Command: ... --normalised --per-episode --sym-norm ... --out wandb/$root/social_metric_norm_ep_sym
  (logs/social_metric_norm_ep_sym_{root}_w0.75_tau0.05_2026-12-04.log), w 0.75, tau +-0.05, last 50.
- Results (final params, seeds 42-82, 50 agents per method): per-episode Zap IA 0.009 (asym 0.112, pooled 0.015), SVO 0.018
  (0.077 / 0.016), IPPO 0.267 (0.341 / 0.327); Pull almost unchanged (IA 0.304, IPPO 0.736). phi_i: IPPO [0.228, 0.486]
  all defective; IA [-0.230, -0.068] all cooperative; SVO [-0.242, -0.114] all cooperative; references correct; random all
  ambiguous ([-0.032, 0.001]). Runs: IPPO 5/5 defective, IA/SVO 5/5 cooperative.
  Run-level Spearman (15 runs): final params equality -0.84, peace -0.84, return -0.57, sustainability -0.83;
  training evals -0.71 / -0.78 / -0.61 / -0.86. Within-condition and over-training correlations weak/mixed (see logs).
- Remaining small bias: random agents' greed term -0.014 per episode (Act clipped at 0 under noise), inside the neutral band.
- Still chosen on seeds 42-82 after seeing results; fresh seeds needed for reporting.

## 2026-12-04 — Formula fixed; repo tidied (user request)
- Final Harvest phi (higher = more DEFECTIVE): m_i(tau) = 0.75 * Act * 2 (max(Pull, 0) - 1/2) + 0.25 * Zap per episode,
  rel(p1, p0) = (p1 - p0) / max(p0, 1 - p0) for Pull and Zap, phi_i = mean over episodes, phi_bar = mean over agents,
  tau_c = -0.05, tau_d = 0.05. These are now the defaults of harvest_social_metric.py; all older modes and flags removed.
- Command: python harvest_social_metric.py wandb/<root> --no-usetex  -> wandb/<root>/social_metric
  (logs/social_metric_{harvest__beamfix,harvest__beamfix_final}_2026-12-04.log). Verified against the previous
  --per-episode --sym-norm output: agent/run/reference scores, labels, run and training correlations and reliability equal
  to float precision (max |diff| <= 3.3e-16).
- Output columns renamed to the paper symbols: act, pull, zap, greed_term, zap_term, phi (agents); phi, phi_min, phi_max (runs).
  Defaults: references = reference/{cooperative,defective,random}.
- Archived (moved, not deleted) to ~/SocialJax_archive_2026-12-04/ with the same relative paths: 32 old social_metric*
  folders (wandb/harvest__beamfix, wandb/harvest__beamfix_final, wandb/harvest__default/social_metric) and 23
  logs/social_metric_* files, plus a copy of the multi-mode script. Paths of older entries in this log point there now.
  Kept: conditional-rates analyses (harvest_conditional_rates.py and outputs), all training/re-eval/reference runs and logs.
- Second tidy-up batch (user request, same day): archived to the same folder the pre-beam-fix results
  (wandb/harvest__default, harvest__default_lstm_*, harvest__final{,_v2,_v3,_v4} + 69 logs), the smoke-test run
  offline-run-20261125_101218-ccqxq6c7 (+ log) and the no-zap re-evaluation wandb/harvest__beamfix_nozap (+ 2 logs).
  The repo keeps only wandb/harvest__beamfix (training runs, references, conditional rates) and wandb/harvest__beamfix_final.
- harvest_social_metric.py: the behaviour map is now two PDFs (behaviour_map_agents.pdf, behaviour_map_training.pdf, shared
  limits); axis labels are plain text ("Apple greed", "Targeted zapping", "Defectiveness (mean over agents)"). CSVs unchanged.
- Thresholds renamed tau_c / tau_d -> phi_c / phi_d (user: tau denotes a trajectory in the paper): options --phi-c / --phi-d,
  metric.json keys phi_c / phi_d. Values unchanged (-0.05 / 0.05); rerun on both roots, CSVs byte-identical. Older entries in
  this log keep the old names.

## 2026-12-04 — Harvest env fixes and 10-seed rerun (branch env-harvest-fixes, commit bd7e56b)
- Env fixes in harvest_timeout.py found in a code review (not after looking at results):
  (1) respawn could put two agents on one cell (occupied spawns were clipped to the last spawn instead of being sorted
  behind the free ones); random-action check, 4 x 999 steps: 111 shared-cell cases in 671 respawns before, 0 in 669 after.
  (2) apple regrowth reused the PRNG key of the respawn directions; now a fresh key.
  (3) endangered_opportunities now uses the start-of-step unfrozen mask (same as zap_opportunities and the conditional
  counters; user choice "same mask"); it now equals endangered_ahead. The final φ inputs are unchanged.
  Not changed (user): FREEZE_DURATION stays hardcoded at 25; beam side lanes not wall-checked (no inner walls in the maps).
- Consequence: all harvest__beamfix / harvest__beamfix_final training runs used the buggy respawn and are superseded.
  Same seeds give different trajectories than before (changed PRNG stream).
- Rerun: IPPO, IA, SVO x 10 seeds (42, 52, ..., 132; user: no fresh seeds needed), hyperparameters as the beamfix runs,
  except EVAL_INTERVAL = 5 instead of 2 (user, to save time; training-time evals only feed learning curves, φ comes
  from re-evaluating the final params). Launcher: run_harvest_fixes.sh, logs logs/<algo>_fixes_seed_<s>.log.
- Smoke test (not a result): wandb/offline-run-20261204_162601-uh9j595y, 50 updates in 587 s -> ~4 h per full run.
