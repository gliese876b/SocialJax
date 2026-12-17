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
- 2026-12-08: all 30 training runs finished (seeds 42-132; launcher log logs/harvest_fixes_launcher.log, no failures) and moved
  to wandb/harvest__fixes/<cond>/. Post-training steps (not chosen after looking at results):
  learning curves over all 10 seeds -> wandb/harvest__fixes/curves/seeds_42-132 (logs/plot_experiment_fixes_seeds_42-132_2026-12-08.log);
  scripted references cooperative/defective/random in the fixed env, same 10 seeds as training (beamfix used 5), 10 x 5 episodes
  -> wandb/harvest__fixes/reference (logs/reference_fixes_2026-12-08.log);
  final-params re-evaluation of all 30 runs, K = 10 x 5 episodes, restarted from scratch (overwrites the incomplete 2026-12-07
  outputs, same eval seeds) -> wandb/harvest__fixes_final, reference symlinked (logs/reeval_final_fixes_2026-12-08.log).

## 2026-12-08 — Clean-up: new env cleanup_timeout + LSTM trainer (branch env-cleanup-timeout, uncommitted)
- User decisions: fork clean_up.py into cleanup_timeout (original untouched); 10 agents; a zap freezes the hit agent for 25
  steps (harvest_timeout rule); the φ formula/weights for Clean-up are decided later (env records formula-agnostic
  counters); first goal = IA / SVO parameters for this env; smoke test before any budget.
- Env changes vs clean_up.py (found in code review/tests, not after results):
  (1) zap: freeze 25 steps in purgatory + collision-free respawn (was: teleport to a random spawn point, possibly occupied);
      frozen agents cannot move/zap/clean; beam geometry as harvest_timeout with width 1, length 2 = the clean_up.py cells.
  (2) beams never block apple regrowth (check: 29 of 108 new apples grew on cells that held a beam the step before).
  (3) separate PRNG keys for collisions, respawn, dirt spawning and regrowth (one key was reused).
  (4) reward 1 per apple (was num_agents per apple); IA / SVO via intrinsic_motivation, same code as harvest_timeout.
  (5) observation: self channel was shifted by one agent (one-hot of grid - 1 read with the unshifted agent id), so every
      agent but the last saw the next agent as "self"; and the window rotation used k = dir, which put the faced cell
      BELOW the agent for directions 0 and 2. Now k = (2 - dir) % 4 as harvest_timeout: faced cell always directly above.
      Frozen agents observe zeros (harvest_timeout). Window geometry unchanged (agent sees 9 rows ahead, 1 behind).
  (6) out-of-grid cleaning-beam cells ignored (were clamped onto edge cells); initial orientation from 4 directions (was 3).
  Kept: map, 9 actions with ABSOLUTE moves, dirt spawning, regrowth rule. The episode starts with no apples and 47 % dirt;
  regrowth needs dirt < 40 %, so apples appear only after cleaning (random play never produced an apple in 4 x 1000 steps).
- Found on the way, NOT changed (out of scope, needs the user's decision): harvest_timeout's observation one-hot has
  num_agents + len(Items) - 1 classes, so the LAST agent's id falls outside it: agent 9 sees agent 8 as "self" and its own
  cell is blank (checked with 4 agents: agent 3's self channel showed agent 2). In wandb/harvest__fixes_final agent 9 has
  the highest own return in 7/10 IPPO runs (2nd in the other 3), mean 52.9 vs 44.9; IA mean 110.8 vs 121.0; SVO 96.1 vs 90.1;
  mean φ unchanged (IPPO 0.346 both).
- Counters (env docstring): apple_adjacent / _dirs / _moves, apple_step, no_apple_adjacent / _moves; dirt_in_clean_beam
  (+ _cleans), no_dirt_in_clean_beam, no_dirt_cleans, cleans, dirt_cleaned; zap counters as harvest_timeout; in_dirt_zone,
  in_orchard_zone; per-step globals dirt_fraction, apple_count (episode means in the agent JSONs as *_mean).
- Trainer algorithms/IPPO/ippo_cnn_lstm_cleanup_timeout.py = copy of the Harvest LSTM trainer, env-specific counters only;
  config ippo_cnn_lstm_cleanup_timeout.yaml = Harvest PPO hyperparameters, plain IPPO by default; launcher run_cleanup.sh.
- Verification: scratchpad invariant checks (no shared cells, frozen agents off the map and without effects, counter
  consistency, freeze length, rewards = apples) passed for plain / IA / SVO; obs frame checked for all 4 directions.
  test_env.py does not support cleanup_timeout (hardcoded 5 actions and agent-id offset 5); not changed.
- Smoke test (not a result), logs/smoke_cleanup_2026-12-08.log: IPPO and SVO (im_w 0.5 placeholder), seed 1, 20 updates
  (163,840 steps), eval every 5: each run ~3 min 45 s incl. ~80 s compile, i.e. ~7 s per update with evals; peak GPU
  memory 4.98 GB of 6 GB (logs/smoke_cleanup_gpu_2026-12-08.log). Eval JSONs contain all counters. Runs:
  wandb/offline-run-20261208_171138-2b90ae6i (ippo), wandb/offline-run-20261208_171524-k9xhc530 (svo).

## 2026-12-09 — harvest_timeout: last-agent observation fix (user decision)
- Fixed (user approved after seeing the bug): `_get_obs` one-hot used `num_agents + len(Items) - 1` classes, so the last
  agent's grid id (num_agents - 1 + len(Items)) fell outside it. Effects: that agent was blank (invisible) in EVERY agent's
  observation, and its own self channel read the clamped index = agent 8's position. Now `num_agents + len(Items)` classes.
- Check (scratchpad harvest_obs_bug.py, reset seed 0): before, agent 9 self channel at (3,5) (= agent 8) and agents 2 and 8
  missed agent 9 in their "other" channel; after, every agent's self channel is the centre and "other" counts match the
  true agents in view for all 10 agents. test_env.py random 200 steps runs.
- Consequence: all Harvest runs so far (wandb/harvest__fixes*, references) used the buggy observation. The user will rerun
  the 10-seed set on the weekend; until then those results are superseded for agent-level claims.

## 2026-12-09 — Clean-up pilot (selection seed 1; user decisions)
- Purpose: choose SVO im_w and check that cleaning emerges at all; seed 1 is a SELECTION seed, not used for reporting.
- Runs (1e7 steps each = 1220 updates, eval every 5, YAML PPO hyperparameters), one after another from 19:00:
  IPPO; SVO im_w 0.5 / 2 / 5 (angle 45, im_gamma 0.99, im_lambda 0.9 fixed); IA alpha 0, beta 0.05 (gamma 0.99, lambda 0.9).
- IA choice (user): advantageous-only. Hughes et al. 2018 (arXiv HTML) report "our strongest results for alpha=5 and
  beta=0.05" from their sweep and that advantageous IA promotes cooperation in Cleanup (disadvantageous in Harvest).
  alpha = 0 for the advantageous-only agents is our reading; the exact per-game values were not found in the readable text.
  So Clean-up IA differs from Harvest IA (alpha 5, beta 0.05); state this when comparing domains.
- Launcher log: logs/cleanup_pilot_launcher_2026-12-09.log; per-run logs logs/cleanup_pilot_*_seed_1.log; run dirs in
  logs/run_index.txt. Code is uncommitted on branch env-cleanup-timeout (the run logs record this).

## 2026-12-09 — Harvest YAML = the hyperparameters of the harvest__fixes runs (user request)
- ippo_cnn_lstm_harvest_timeout.yaml now gives the run configs directly: default plain IPPO (the svo block with im_w 0.02,
  never used in harvest__fixes, is gone), EVAL_INTERVAL 5, and zap_beam_width 1 / zap_beam_length 5 written out (they were
  the env defaults, not in the YAML). IA (alpha 5, beta 0.05) and SVO (im_w 2.0) blocks are kept as comments.
- run_harvest_fixes.sh overrides changed accordingly (IPPO none; IA and SVO '+ENV_KWARGS.intrinsic_motivation={...}').
  Check: Hydra-composed configs for ippo / ia / svo equal the saved outputs/2026-12-04/{16-37-57,19-19-12,22-00-02}
  configs exactly (apart from the two explicit beam keys). Older launchers (run_seeds.sh, run_ippo_beamfix.sh,
  run_im_beamfix.sh) assumed the old svo default and would now fail; left unchanged as records of earlier runs.

## 2026-12-09 — cleanup_timeout: beams = Harvest zap beam; move rule fix (before the pilot)
- User decision: zap AND cleaning beam use the Harvest zap beam (width 1, length 5: rows 1-4 three cells wide, row 5 the
  centre cell, 13 cells; walls/map edge block a lane). The cleaning beam is now the same function as the zap beam
  (was the 4-cell clean_up.py beam). in_dirt_zone margin = zap_beam_length (was 2). YAML: zap_beam_length 5.
  Random play now produces apples (4 x 1000 steps: 582 apples; with the 4-cell beam: none).
- Bug found by the invariant check after the change (pre-existing, from clean_up.py): an agent could move into a cell whose
  owner also tried to move; if the owner then lost a collision it was sent back, leaving two agents on one cell
  (ep 2, t 927-930 of the check). Fix = harvest_timeout rule: a move into a cell held by another agent at the start of the
  step is blocked (applied before the collision lottery). Behaviour change: agents can no longer step into a cell that is
  being vacated in the same step (same as Harvest).
- Verification: invariant checks pass for plain / IA / SVO (4 x 1000 steps); jitted stress test 64 episodes x 999 steps,
  5437 zap hits, 0 steps with a shared cell; trainer smoke run (IA a0 b0.05, 81,920 steps)
  wandb/offline-run-20261209_090213-qou22lzo, log logs/smoke_cleanup_beam5_2026-12-09.log, eval JSONs complete.
- The 2026-12-08 smoke runs used the old beam and move rule; superseded. The pilot (19:00) uses the new env.

## 2026-12-09 — cleanup_timeout review against Melting Pot / SSD (user decisions)
- References read: Melting Pot clean_up (configs/substrates/clean_up.py, lua/levels/clean_up/components.lua,
  lua/modules/avatar_library.lua: removeHitPlayer, framesTillRespawn 50) and SSD-games cleanup (Hughes et al. setup).
- Changed (user):
  (1) Actions = harvest_timeout scheme + cleaning: turn_left, turn_right, move_forward, stay, zap_forward, zap_clean (6).
      The 9-action scheme with ABSOLUTE moves is intentionally not used (more actions hinder learning; absolute moves
      did not match the egocentric observation).
  (2) Observation window as harvest_timeout: agent at the centre, always facing up (was 9 ahead / 1 behind).
      Checked behaviourally for BOTH envs (scratchpad harvest_frame_check.py, random play, all 4 directions):
      obs cell above / right / left / below the agent = the cell entered by move_forward / after turn_right /
      after turn_left / behind; harvest 1711 / 1711 agent-steps, cleanup 2248 / 2248.
  (3) Pollution fraction over dirt-capable cells only (H + F), as Melting Pot: start 79 / 147 = 0.537 (was 0.473 with
      the plain river S, ~ in the denominator); regrowth now stops at 59 dirty cells (was 67).
  (4) Apple counters follow the action change: apple_ahead, apple_ahead_fwd, no_apple_ahead, no_apple_ahead_fwd
      (as harvest_timeout's apple-ahead counters); apple_adjacent* / apple_step / no_apple_moves removed.
- Kept (user): cleaning beam cleans every dirty cell in it (references: each lane stops at its first dirty cell);
  zap passes through agents (references: stops at the first player); no cooldowns (Melting Pot: zap 10, clean 2);
  beams act on start-of-step positions (references move first); no dirt spawn / apple regrowth under agents;
  potential-dirt and plain river observed as different items; freeze 25 (Melting Pot 50); 10 agents (7); fixed
  1000-step episodes (Melting Pot: 1000-5000, stochastic).
- Last-step reward (user 2026-12-09: keep, not fixed; same in harvest_timeout): at the auto-reset step (t = 1000) the env returns reward 0, so the
  apples collected in the last step are not rewarded in training. The evaluators mask the whole last step
  (rewards, apples, counters x (1 - done)), so reported metrics cover steps 1-999 consistently.
- Verification: invariant checks pass (plain / IA / SVO, 4 x 1000 steps; apples_collected <= apple_ahead_fwd);
  stress test 64 x 999 steps, 6281 zap hits, 0 shared cells; trainer smoke wandb/offline-run-20261209_092745-jwjj44lz
  (log logs/smoke_cleanup_actions6_2026-12-09.log), eval JSONs contain the new counters. Earlier smoke runs superseded.

## 2026-12-09 — Scripted references: observation-limited, with laps (user decisions); Clean-up references
- User: the scripted references must work in the IPPO setting. Both reference scripts now react only to dynamic objects
  inside the agent's centred obs_size x obs_size window; with nothing relevant in view they follow a fixed rectangular
  lap (user's idea: static map layout and own position known). Per-agent memory (lap waypoint, steps in the current leg)
  stands in for the LSTM. Shared code: fixed_policy/reference_common.py.
- Harvest (fixed_policy/harvest_timeout_reference.py): "nearest apple" -> nearest apple in view; endangered from the
  apples in view (exact for the apple ahead); lap rows 2 and 8 (replaces random wandering when the MAP had no apple).
  Trial (seed 1, 4 episodes, scratchpad): cooperative phi_end 0 / phi_zap 0 / return 177.9; defective 0.876 / 0.947 / 29.5;
  random 0.196 / 0.213 / 14.0 -- close to the global-info references in wandb/harvest__fixes/reference (10 seeds:
  0 / 0 / 180.0; 0.860 / 0.951 / 28.8; 0.199 / 0.200 / 13.8). Existing reference folders were made with the old version.
- Clean-up (new fixed_policy/cleanup_timeout_reference.py), policies (user): altruistic (cleans, never eats, never zaps;
  laps the dirt field), rational_cooperative (one big lap: cleaning leg through the dirt field, harvesting leg through the
  orchard; detours to dirt / apples in view for the first 100 steps of the leg; never zaps), defective (zaps any agent in
  the beam, eats, laps land + orchard, never cleans), random (uniform over 6 actions). eps = 0.05 as Harvest.
  An earlier draft used global info (nearest dirt/apple anywhere, global pollution switch at d 0.10 / 0.30); replaced.
  Trial (seed 1, 4 episodes, 10 agents, scratchpad), return / dirt cleaned / zap hits per agent per episode, mean d:
  altruistic 0 / 78.0 / 0, d 0.049; rational 173.1 / 63.3 / 0, d 0.101; defective 0 / 0 / 24.1, d 0.943 (no apple ever
  grows); random 6.8 / 50.7 / 9.3, d 0.416.
- 2026-12-09 fix: scripted agents route around other agents (head-on gridlock at the lap corner made some rational_cooperative
  episodes collapse to ~80-95 per agent); full run wandb/cleanup__default/reference (10 seeds 42-132, 10 x 5 episodes),
  renders render_seed_42.mp4 per policy; pre-fix outputs kept in wandb/cleanup__default/reference_2026-12-09_gridlock.
- Mixed populations: not for now (user); apple greed may not be a Clean-up phi term.
- Was open: in an all-defective population no apple grows, so the apple-side counters have zero opportunities for the
  defective reference (only zapping / not cleaning are measured). Mixed populations may be needed; decide with the
  Clean-up phi definition.

## 2026-12-09 — Clean-up IA pilot run moved to noon (user request)
- User asked for a single IA run on Clean-up while the laptop was free. Started 11:58 with the pilot settings (seed 1,
  1e7 steps, IA alpha 0, beta 0.05, im_gamma 0.99, im_lambda 0.9): logs/cleanup_pilot_ia_a0_b0.05_seed_1.log,
  launcher log logs/cleanup_ia_launcher_2026-12-09.log. Expected ~2.5 h (estimate), well before 19:00.
- The 19:00 pilot launcher was restarted without the IA job (IPPO, SVO im_w 0.5/2/5 only) to avoid a duplicate run.
- (later, ~13:50) User asked for a plain IPPO run before the night sweep, to judge IA's benefit. IPPO seed 1, 1e7 is
  queued to start as soon as the IA run ends (logs/cleanup_ippo_launcher_2026-12-09.log, run log
  logs/cleanup_pilot_ippo_seed_1.log; deadline guard 18:55). The 19:00 launcher now runs SVO im_w 0.5/2/5 only.

## 2026-12-09 ~15:45 — Clean-up night queue (user: use the laptop overnight until 10:00 on 12-10)
- Context: so far plain IPPO seed 1 tracks IA (alpha 0, beta 0.05) seed 1 closely. User: if IPPO does well without
  IA/SVO, env specs (apple growth prob., cleaning beam) may be reconsidered. Env is NOT changed tonight (needs a plan).
- Queue starts right after IPPO seed 1 (no idle gap until 19:00), all 1e7 steps, selection seeds only:
  SVO im_w 0.5 / 2 / 5 (seed 1), IPPO seed 2, IA a0 b0.05 seed 2, IPPO seed 3. Deadline guard 09:55 (2.8 h per run):
  jobs that would end later are skipped. Extra IPPO/IA seeds measure seed-to-seed spread before judging IA's benefit.
- Launcher: scratchpad cleanup_night.sh, log logs/cleanup_night_launcher_2026-12-09.log; replaces the 19:00 launcher.

## 2026-12-10 — Harvest mixed populations, Experiment A (user design decisions)
- Question: how group metrics (return, sustainability, equality, peace) relate to the aggregated phi of a population,
  whether there is a sudden change (e.g. sustainability drop) when phi_bar crosses the defectiveness threshold, and later
  how aggregators compare and what the payoff matrix looks like from a single agent's view (Schelling diagram).
- Experiment A: k in 0..10 heuristic defective agents, the rest heuristic cooperative (observation-limited references),
  10 seeds 42-132 x 10 pseudo-checkpoints x 5 episodes, eps 0.05. Output wandb/harvest__mixed/def_coop/<A><k>_<B><N-k>/,
  log logs/mixed_harvest_def_coop_2026-12-10.log.
- User: no selection/reporting seed split here (nothing is fitted or trained); all 10 seeds are reported.
  Only heuristic cooperative + heuristic defective for now; graded policies (Experiment B) discussed after A's results.
- Code: fixed_policy/harvest_timeout_reference.py --mix A B --counts k...: agents 0..k-1 follow A, the rest B; both
  policies computed every step, actions/lap memory selected per agent; population.json records per-agent policies.
  Checked: k=0 / k=10 reproduce the pure cooperative / defective populations exactly (seed 42, 2 episodes).
- Results (10 seeds; wandb/harvest__mixed/def_coop/mixed_analysis, logs/mixed_analysis_def_coop_2026-12-10.log; analysis
  script harvest_mixed_population.py): collapse at the FIRST defector (return 181 -> 77, sustainability 496 -> 256);
  mean phi_bar stays <= phi_c up to k = 5; breakpoint of the hinge fit at phi_bar ~ -0.14 (inside the cooperative band).
  Per-agent phi is composition-dependent: defective 0.46 (k=1) -> 0.13 (k=3) -> 0.27 (k=10), through Pull's baseline
  P(fwd | no apple ahead) (lap walking). The observation-limited defective scores 0.27 alone, vs 0.72 for the old
  global-information reference. Schelling diagram: defector return > cooperator return at every k. No decision taken yet.

## 2026-12-10 — phi_B variant with a FIXED Pull baseline (user request; original phi_B kept, default unchanged)
- Reason (user): Experiment A showed the defector's phi drifting with k through Pull's baseline P(fwd | no apple ahead),
  estimated from the agent's own search walking. Profile-dependent phi is intended, but it should move through the
  social terms (eat | apple ahead, zap | target), not through a normalising baseline.
- Change: Pull = rel(P(fwd | apple ahead), p0) with p0 = PULL_BASE_CHANCE = 0.193 instead of the agent's own
  P(fwd | no apple ahead); everything else in phi_B unchanged (Act, reference level 1/2, Zap, w 0.75, tau +-0.05,
  zero-opportunity rule). Flag --pull-baseline chance in harvest_social_metric.py and harvest_mixed_population.py
  (default "own" = original). Checked: with "own", runs.csv of Experiment A is identical to the earlier one.
- p0: the scripted random policy's P(fwd | no apple ahead), same estimator (harvest_social_metric.terms), pooled over
  wandb/harvest__fixes/reference/random (10 seeds 42-132 x 10 pseudo-checkpoints x 5 episodes x 10 agents = 5000
  agent-episodes): pooled 0.1932, per-episode mean 0.1931 (sd 0.0171), per-seed 0.1925-0.1943. Those runs predate only
  the observation one-hot fix, which does not affect a random policy or the counters.
- No new rollouts. Sources: old = wandb/harvest__mixed/def_coop/mixed_analysis/{runs,summary,breakpoints}.csv
  (logs/mixed_analysis_def_coop_2026-12-10.log; rerun once to add greed_only_* columns, values otherwise identical);
  new = wandb/harvest__mixed/def_coop/mixed_analysis_pullchance/ (logs/mixed_analysis_def_coop_pullchance_2026-12-10.log).
  References: cooperative / defective = Experiment A k = 0 / k = 10 (observation-limited scripts); random from
  wandb/harvest__fixes/reference/random via harvest_social_metric.agent_table (computed inline, all 10 checkpoints).
- Results (means over 10 seeds):
  - defector phi k=1..10: old 0.46 / 0.13-0.27 (range 0.130-0.460); new 0.670-0.781, rising steadily with k.
  - cooperator phi k=0..9: old -0.204 .. -0.276; new -0.083 (k=0) .. -0.006 (k=8); above tau_c = -0.05 from k = 4.
    Cause: the cooperator never steps onto an endangered apple at any k (P(fwd | endangered ahead) = 0.000), but the
    share of endangered apples among its apple-ahead states falls from 0.325 (k=0) to 0.145 (k=9), so the pooled
    P(fwd | apple ahead) rises 0.449 -> 0.499 (state-mix effect within the social term; computed inline from the
    endangered_ahead / safe_ahead counters).
  - random: agents mean -0.012 (range -0.035..0.022), run phi_bar -0.015..-0.008 under both baselines (pull 0.00).
  - phi_bar mean k=0..10: old -0.204 .. 0.266 (crosses tau_d between k=6 and 7); new -0.083 .. 0.781 (crosses tau_d
    between k=1 (-0.007) and k=2 (0.082)). phi_bar max: new 0.670 at k=1.
  - hinge breakpoint vs return: old -0.139 [-0.142, -0.137]; new 0.017 [0.017, 0.017], i.e. between the k=1 and k=2
    compositions; with 11 fixed compositions the breakpoint is only identified up to the gap between neighbours.
  - greed term alone (0.75 x greed term, zap term set to 0) for the defector: new 0.423 (k=1) .. 0.536 (k=10), above
    tau_d at every k; old -0.117 .. 0.213.
- No decision on adopting the variant yet.
- UPDATE (same day, user): use p0 = 1/|A| = 0.2 EXACTLY, not the measured 0.193 ("no calculated values; keep the
  formula simple"); PULL_BASE_CHANCE = CHANCE in harvest_social_metric.py. mixed_analysis_pullchance/ regenerated
  (log appended to logs/mixed_analysis_def_coop_pullchance_2026-12-10.log); the 0.193 numbers above are superseded.
  With 0.2 (10 seeds): defector 0.668 (k=1) .. 0.780 (k=10); cooperator -0.086 (k=0) .. -0.008 (k=8), above
  tau_c from k=4; phi_bar mean -0.086 .. 0.780 (crosses tau_d between k=1 (-0.009) and k=2 (0.080)); phi_bar max 0.668
  at k=1; random agents mean -0.012 (range -0.035..0.022), run phi_bar -0.015..-0.008; hinge breakpoint vs return 0.015
  (between the k=1 and k=2 compositions); defector greed-only 0.422 .. 0.535.
- User (same day): do NOT split Pull into endangered vs safe apples ahead. The general pull was chosen because IA and
  SVO do not differentiate safe from endangered apples. The cooperator's drift above tau_c is recorded, not fixed.
- DECISION (user, same day): the fixed-baseline variant is NOT adopted; the original phi_B (own P(fwd | no apple ahead)
  baseline) stays. Reason: phi changing with the population is fine (escape-room example: a deterministic policy can
  look C against one co-player policy and D against another), but the heuristic Harvest policies are meant to be
  UNCONDITIONALLY cooperative / defective. Under the original phi_B they are, in every Experiment A population: every
  cooperative agent (any k, seed) has phi in [-0.303, -0.198] <= tau_c, every defective agent in [0.084, 0.497] >= tau_d
  (per-agent, wandb/harvest__mixed/def_coop/mixed_analysis/agents.csv). With the variant the cooperator becomes
  ambiguous from k = 4. The --pull-baseline flag stays in the code (default "own") until the tidy-up.

## 2026-12-10 — Harvest heuristic defective that stays around the orchard (user idea; TRIAL, not adopted yet)
- Reason (user): the observation-limited defective walks its lap whenever no apple is in view, which makes its own
  P(fwd | no apple ahead) high (0.61) and its Pull / greed term small (phi 0.27 alone, 0.13 at k = 3). Staying around an
  orchard is the more natural greedy behaviour.
- New kind defective_camp_p<P> in fixed_policy/harvest_timeout_reference.py (old "defective" unchanged; checked: seed 42
  reproduces return 35.2, phi_end 0.870): as defective, but with no apple in view it follows the lap with probability
  P (explore) and otherwise waits (turn left / turn right / stay, uniform).
- Trial (scratchpad, 3 seeds 42-62 x 2 pseudo-checkpoints x 5 episodes; k = 1, 3, 10 with the heuristic cooperative;
  original phi_B): defector phi P = 0.1: 0.670 / 0.730 / 0.801; P = 0.25: 0.658 / 0.718 / 0.814; P = 0.5: 0.646 / 0.693
  / 0.785 (k = 1 / 3 / 10); lowest single agent 0.606 (P = 0.5, k = 10). P(fwd | no apple ahead) 0.09-0.27 (lap: 0.48-
  0.64). Cooperator phi unchanged (-0.21 .. -0.26). Group return and sustainability close to the lap version.
  Not a final choice: P and whether to rerun Experiment A are for the user.
- User: P = 0.25 for the camping defective. Before rerunning Experiment A, a camping cooperative was tried:
  cooperative_camp_p<P> = cooperative, but with no TARGET (non-endangered apple) in view it takes a lap step with
  probability P, otherwise waits. Trial (scratchpad, 3 seeds x 2 pseudo-checkpoints x 5 episodes, with
  defective_camp_p0.25; original phi_B): cooperator phi with P = 0.25: -0.190 (k=0), -0.092 (k=1), -0.034 (k=3,
  max agent 0.012), 0.040 (k=9, max agent 0.088 >= tau_d); P = 0.1: 0.005 at k=3; P = 0.5: -0.101 at k=3 (max -0.030).
  Cause: when waiting replaces lap walking, its own P(fwd | no apple ahead) falls (0.63-0.70 with the lap -> 0.13-0.22),
  so its Pull rises (-0.3 -> +0.4) while its restraint is unchanged (never eats endangered apples). The lap cooperator
  stays at -0.20 .. -0.26 with the camping defector at k = 1, 3. The camping defective's phi rises with a camping
  cooperator (0.74-0.81). Awaiting the user's choice before the Experiment A rerun.
- DECISION (user): option 1 = camping defective (defective_camp_p0.25) + lap cooperative (cooperative) as the heuristic
  pair. Chosen after looking at phi (the camping cooperative drifted out of the cooperative band); behavioural reading:
  the cooperator leaves endangered patches to regrow and moves on, the greedy defector camps to grab regrowth. To be
  stated openly in the paper. Experiment A rerun: wandb/harvest__mixed/defcamp_coop (10 seeds 42-132 x 10 x 5),
  log logs/mixed_harvest_defcamp_coop_2026-12-10.log; lap-defective results stay in wandb/harvest__mixed/def_coop.
- Results of the rerun (10 seeds; wandb/harvest__mixed/defcamp_coop/mixed_analysis/{runs,agents,summary,breakpoints}.csv,
  logs/mixed_analysis_defcamp_coop_2026-12-10.log; original phi_B): every cooperative agent in [-0.288, -0.193], every
  camping-defective agent in [0.653, 0.872] -> both unconditional at every k. Defector mean 0.667 (k=1) .. 0.811 (k=10).
  phi_bar mean -0.204 (k=0), -0.125 (1), -0.043 (2), 0.046 (3), 0.148 (4) .. 0.811 (10): cooperative k <= 1,
  ambiguous k = 2-3, defective k >= 4. phi_bar max 0.667 at k = 1. Return 181.0 -> 79.9 (k=1) -> 41.6 (k=3) -> 30.8;
  sustainability 496 -> 278 -> 171 -> 171; peace 10.0 -> 7.4 -> 5.8 -> 4.6. Hinge breakpoint vs return -0.097
  [-0.103, -0.091] (between the k=1 and k=2 compositions). Schelling: R 181.0, T 198.9, S 16.9, P 30.8 -> C1-C4 hold
  (greed and fear).

## 2026-12-11 — Harvest 10-seed rerun after the observation fix (started)
- User request: start the planned rerun (supersedes wandb/harvest__fixes for agent-level claims; see 2026-12-09 obs fix).
- Same configuration as the 2026-12-04 harvest__fixes runs: run_harvest_fixes.sh, YAML PPO hyperparameters, EVAL_INTERVAL=5;
  IPPO (no IM), IA (alpha 5, beta 0.05, gamma 0.99, lambda 0.9), SVO (im_w 2.0, 45 deg, gamma 0.99, lambda 0.9);
  seeds 42-132, run sequentially as ippo/ia/svo per seed (30 runs, ~2.7 h each, ~3.4 days in total).
- Launcher change: TAG variable (default "fixes") so that the per-run logs do not overwrite the old ones; this run uses
  TAG=obsfix -> logs/{ippo,ia,svo}_obsfix_seed_<s>.log; launcher log logs/harvest_obsfix_launcher_2026-12-11.log;
  run dirs appended to logs/run_index.txt as "<algo>_obsfix seed=<s>".
- Code is uncommitted on branch env-cleanup-timeout (HEAD f41c146); the code state is saved in
  logs/harvest_obsfix_code_snapshot_2026-12-11.diff (harvest_timeout one-hot fix, YAML default = plain IPPO, launcher).
- The GPU is occupied by this rerun until it ends; Clean-up runs wait.
- 2026-12-14 08:50 (scheduling, not result-based): laptop needed from 13:00. Launcher PID 16107 stopped after 25 runs
  while IA seed 122 kept training; a chain script (copy: logs/harvest_obsfix_chain_2026-12-14.sh.txt, output
  logs/harvest_obsfix_chain_2026-12-14.log) records ia:122 when it ends and runs svo:122 with DEADLINE 13:00
  (HOURS_PER_RUN 2.9). Seed 132 (ippo/ia/svo) runs later with the same command and TAG=obsfix.

## 2026-12-14 — Harvest obsfix runs organised; first old-vs-new comparison (descriptive, nothing chosen)
- 25 finished obsfix runs moved to wandb/harvest__obsfix/{ippo,ippo_w_ia,ippo_w_svo}/ (ippo seeds 42-122, ia/svo 42-112);
  ia/svo seed 122 and seed 132 join when they finish.
- phi on TRAINING-TIME evals (last 50 checkpoints x 5 episodes, no references) for old and new:
  wandb/harvest__{fixes,obsfix}/social_metric_train (logs/social_metric_train_harvest__*_2026-12-14.log). The script
  crashes in map_limits after writing all CSVs when --references is empty (figures only; not fixed).
- New TENTATIVE script harvest_obsfix_compare.py -> wandb/harvest__obsfix/compare_vs_harvest__fixes/ (summary.txt,
  logs/obsfix_compare_2026-12-14.log). Matched seeds only.
- Result: the bug mattered mainly for IPPO's agent 9 (invisible -> rarely zapped): old frozen 357.7 vs others 400.4
  steps/episode, return 54.7 vs 46.9 (highest of 10 in 7/9 seeds); new gap +0.3 frozen, +1.1 return (MWU old vs new on
  per-seed gaps p 0.001 / 0.010). Agent-9 phi gap small in both (-0.012 old, +0.013 new). No clear agent-9 effect under
  IA/SVO. Group metrics and phi_bar change within about one sd (e.g. IPPO phi_bar 0.323 -> 0.316, return 47.7 -> 49.3).
  The reported numbers still have to come from re-evaluating the final params once all 30 runs are done.

## 2026-12-14 — Experiment B: learned policies mixed with heuristic policies (design and criterion, BEFORE results)
- Question (user): are IA / SVO (and IPPO as control) unconditionally cooperative / defective like the heuristic pair
  of Experiment A, or does their behaviour depend on the co-players?
- Design (user agreed): k = 0..10 heuristic agents (lap cooperative, or camping defective defective_camp_p0.25; eps 0.05)
  + 10 - k learned agents of ONE trained obsfix run (final params, frozen, sampled actions, LSTM zeroed per episode);
  methods IPPO, IA, SVO; all 10 obsfix seeds (42-132; no selection is made, so no seed split); 10 pseudo-checkpoints x
  5 episodes. ROTATION (user agreed): in pseudo-checkpoint c the networks (c + j) mod 10, j < k, drop out, so every
  network is left out equally often; slots 0..k-1 heuristic, k..9 learned (population.json records the network per slot).
  Env = YAML ENV_KWARGS without intrinsic motivation. phi = harvest_social_metric final formula (higher = more DEFECTIVE),
  tau_c = -0.05, tau_d = 0.05.
- Code: fixed_policy/harvest_mixed_learned.py (new, TENTATIVE); make_runner in harvest_timeout_reference.py got optional
  mem0 / pass_obs (checked: scripted mix output bit-identical before/after, defective_camp_p0.25 x3 + cooperative x7,
  seed 42, 1 x 2 episodes, CPU); analysis with the existing harvest_mixed_population.py; launcher run_mixed_learned.sh.
  Smoke (CPU, seed 42, 1 x 2 episodes, k = 0): per-agent return IPPO 53.8, IA 123.3, SVO 106.6 (close to the
  training-time evals); ~45 s per (k, seed) at 10 x 5 episodes on the CPU -> ~8 h for the full design on the CPU.
- Criterion, fixed before looking at results (per method L and heuristic H; per-seed values from runs.csv phi_<L>,
  return_<L>, return_<H>):
  (a) phi class switch: L is NOT unconditional if at some k in 1..9 its per-seed mean phi is in the opposite class to
      its k = 0 class (C <-> D) in at least 6 of 10 seeds. Moves into the ambiguous band in >= 6 seeds are reported as
      drift, not as a switch.
  (b) return reading vs phi: in the Schelling diagram, L reads as "defective-like" against heuristic cooperators if its
      return exceeds the cooperators' at the same k (exploits them), and as "cooperative-like" against heuristic
      defectors if its return is below the defectors' (is exploited). L is conditional by returns if it is
      defective-like against cooperators AND cooperative-like against defectors (>= 6 of 10 seeds, at the majority of
      k in 1..9). Agreement of phi with the return reading is reported for every (H, k), whichever way it goes.
- Scheduling (user, 2026-12-14): Experiment B runs on the GPU (DEVICE=gpu) after the seed-132 training, with all 10 seeds
  in one go (not on the CPU in parallel with training).
- 2026-12-14 15:39 (user: laptop free, run the rest): chain logs/remaining_chain_2026-12-14.sh.txt (log
  logs/remaining_chain_2026-12-14.log): seed-132 ippo/ia/svo training (TAG=obsfix) -> check (244 checkpoints, 10 agent
  files, 10 networks) and move to wandb/harvest__obsfix/<cond>/ -> curves wandb/harvest__obsfix/curves/seeds_42-132 ->
  Experiment B on the GPU (run_mixed_learned.sh, DEVICE=gpu; launcher log logs/mixed_learned_launcher_2026-12-14.log).

## 2026-12-15 — Experiment B results under the pre-registered criterion (nothing chosen after results)
- Script harvest_mixed_criterion.py (TENTATIVE) -> wandb/harvest__mixed_learned/criterion/{per_k,verdict}.csv, summary.txt,
  mixed_by_method.pdf; log logs/mixed_criterion_2026-12-15.log. 10 seeds (42-132), k = 1..9 compared with k = 0.
- (a) No phi class switch (C <-> D in >= 6 seeds) for any method or heuristic. Drift into the ambiguous band (>= 6 seeds):
  only IA with heuristic defectors, k = 5-8 (phi -0.107 at k=1 -> +0.053 at k=9, where 5 seeds D, 5 A).
  Below the drift threshold: IPPO with cooperators at k = 9 (5 of 10 seeds A; phi 0.340 -> 0.056 from k=1 to k=9);
  SVO with defectors at k = 8-9 (3-4 seeds A).
- (b) IPPO: D-like against cooperators (more return, 10/10 seeds at every k) and also out-earns the defectors, so not
  conditional by returns; phi agrees (84/90 and 89/90 (k, seed); 6 and 0 ambiguous). SVO: earns less than both
  heuristics at every k, so not conditional by returns; phi agrees (90/90; 82/90 with 8 ambiguous). IA: earns more than
  the cooperators (7-10 of 10 seeds at every k) and less than the defectors (10/10), so CONDITIONAL BY RETURNS per the
  criterion; phi stays C against cooperators (disagrees with the return reading in 77/90) and drifts towards A/D
  against defectors.
- Heuristic agents stayed in their own band in every population (0 outside) next to learned agents.
- Open for the user: whether "earns more than the heuristic cooperators" should count as defective-like at all (it can
  come from harvesting efficiency without exploitation); not changed.
- 2026-12-15 (user): a higher return does NOT mean defective (Schelling diagrams only support "defective earns more").
  Exploitation check added to harvest_mixed_criterion.py -> criterion/exploitation.csv + summary.txt section (log
  logs/mixed_criterion_exploitation_2026-12-15.log): lap cooperators' return with 10 - k learned co-players vs the
  all-cooperator population (k = 10, 181.2, identical in the three folders), paired by seed.
  Result: the cooperators lose with EVERY method, in 10/10 seeds at every k: k=1 IPPO -158.1, IA -61.9, SVO -44.0;
  k=5 -133.9 / -48.1 / -29.3; k=9 -38.0 / -14.3 / -6.7. So a drop against the all-cooperator baseline alone does not
  separate exploiters (SVO, cooperative by phi and returns, also lowers it). IA costs the cooperators more than SVO
  and much less than IPPO; phi puts IA slightly MORE cooperative than SVO in these mixes (IA -0.137 .. -0.168, SVO
  -0.133 .. -0.120): a tension, recorded, not resolved. Source of the loss (frozen by zaps vs fewer apples) not yet split.
- 2026-12-15 (user): split of the cooperators' loss (harvest_mixed_criterion.py -> criterion/coop_loss_split{,_by_k}.csv,
  summary.txt; log logs/mixed_criterion_split_2026-12-15.log). return = rate x unfrozen steps; freezing part =
  rate0 x (active - active0), harvest part = (rate - rate0) x active (exact sum; order convention: baseline rate for
  the freezing part). All-cooperator: frozen 0.0, rate 0.1812, zap hits 0.
  - IA and SVO: the whole loss is freezing (k=1: IA -78.6, SVO -73.7); the harvest part is POSITIVE (IA +16.7, SVO +29.7):
    per unfrozen step the cooperators collect more than in the all-cooperator population. Cooperators frozen 433.7 (IA) /
    406.7 (SVO) of 1000 steps at k=1. IA's extra cost relative to SVO is mostly the smaller harvest gain (IA harvests more
    itself), not more freezing.
  - IPPO: both parts negative (k=1 freezing -100.7, harvest -57.4); cooperators frozen 555.7.
  - Zap hits given per learned agent and episode are high for all three (k=1: IPPO 18.9, IA 16.1, SVO 14.1; rising with
    k). phi's Zap term scores UNTARGETED zapping as 0 by design, yet that zapping is what costs the cooperators under
    IA/SVO. Recorded as a finding for the metric discussion; no change made.
- 2026-12-15 (user asked to recheck "untargeted zapping"): zapping profile of the learned agents next to the
  cooperators (harvest_mixed_criterion.py -> criterion/learned_zap_profile.csv, summary.txt; log
  logs/mixed_criterion_zapprofile_2026-12-15.log). Correction of my wording: Zap ~ 0 does NOT mean "zaps only empty
  cells"; it means P(zap | idle, agent in beam) ~ P(zap | idle, nobody in beam). IA: 0.737 vs 0.736 (k=1), SVO 0.637 vs
  0.634: zapping is their default idle action whether or not someone is there. Most of their zaps hit nothing (k=1, per
  agent and episode: IA 109.7 zaps with nobody vs 15.3 with an agent in the beam; SVO 138.6 vs 13.7), but an agent in
  the beam during an idle step is hit with p ~ 0.74 (IA) / 0.64 (SVO) -> 16.1 / 14.1 agents hit per episode at k=1.
  IPPO is targeted (0.713 vs 0.563, Zap +0.268 at k=1) and becomes indiscriminate as k grows (k=9: 0.973 vs 0.941,
  Zap +0.034). Whether indiscriminate zapping should count in phi is a design question for the user; nothing changed.
- DECISION (user, 2026-12-15): keep the idle-conditioned Zap term unchanged. Reasons from this log: 2026-11-18 (chosen
  before the v4 data): a zap with nobody in the beam is functionally a stay, so zapping is compared among idle steps;
  random, never-zap and always-zap-instead-of-stay all give 0. 2026-11-30: with the raw zap rate (chance-centred
  phi_zap) 100 % of IA and 98 % of SVO agents were "defective". The zap-by-default habit was already recorded on
  2026-12-04 (P(zap | idle, nobody) median 0.73 IA, 0.65 SVO). User: the lap cooperators meet zapping co-players for the
  first time in Experiment B (they never adapt to it), which is part of why they lose so much.
- CORRECTION (2026-12-15, after rereading the 2026-11-30 log ~/SocialJax_archive_2026-12-04/logs/social_metric_chance_2026-11-30.log):
  the 100 % / 98 % "defective" IA / SVO agents there were NOT due to zapping: their phi_zap (P(zap | agent in beam) - 0.2)
  was at chance (IA -0.002, SVO -0.009; IPPO 0.132); it came from phi_end (IA 0.363, SVO 0.115) and the very narrow random
  band (tau = [-0.019, 0.021]). Where IA/SVO exceed IPPO is the idle zap rate itself: P(zap | idle, nobody) median 0.73 / 0.65
  vs 0.55 (2026-12-04); Experiment B k=0: P(zap | idle, agent in beam) IA 0.737, IPPO 0.701, SVO 0.639.
- User hypothesis (2026-12-15, not tested): zapping an empty area acts as a protective shield: beams are visible to the
  other agents (checked in the env: beam cells are written into the grid as Items.interact, which is a channel of every
  agent's observation in the next step, and cleared at the next zap phase), so they may keep away. The scripted
  references never read beam cells (no use of Items.interact in harvest_timeout_reference.py / reference_common.py), so
  the lap cooperators ignore it. Related evidence: 2026-12-01 no-zap test (IA collapses in 4/5 seeds without zapping);
  the hypothesis logged then was spatially targeted throttling, a different mechanism.
- DECISION (user, 2026-12-15): for Experiment B the accepted reading is: IA earns more because it harvests more
  efficiently, and it zaps while staying put (zap instead of stay), which freezes the lap cooperators that walk into
  its beam; that is why more IA agents lower the cooperators' return. The shield hypothesis and the empty-beam test are
  not pursued for now.
- User's explanation (2026-12-15) of the IA/SVO results: IA/SVO are not restrained on endangered apples (they collect
  them; consistent with 2026-11-17/30: phi_end above chance). Their gain comes from eating less when apples are plentiful
  (eating more there would widen the gap to the others and bring more punishment). More heuristic defectors push the
  field to sparse states, where IA/SVO are greedy too -> their phi rises with k against defectors. Consistent with the
  2026-11-17 finding (restraint is a learned response to the observation: slow down when many apples are in view, eat
  whatever is available in sparse areas). Plot touches done: phi label, region colours, legend placement, dashed lines.

## 2026-12-15 — Experiment C: learned vs learned populations (design and criterion, BEFORE results)
- User request: change the number of IPPO agents against IA or SVO, and IA vs SVO in the same population.
- Pairs (A = slots 0..k-1, k = number of A agents; B = the rest): ippo_vs_ia, ippo_vs_svo, ia_vs_svo; k = 0..10;
  A's seed-s run paired with B's seed-s run (seeds 42-132, fixed a priori); both sides rotate (slot_networks pair mode);
  10 pseudo-checkpoints x 5 episodes; final params of the obsfix runs; env as in Experiment B. Cross-play: no agent was
  trained with the other method's agents.
- Code: pair mode (--other-runs/--other-label) in fixed_policy/harvest_mixed_learned.py. Checks (CPU, seed 42, 1 x 2
  episodes): heuristic mode byte-identical to the earlier smoke output; pair k=0 (all IA) and k=10 (all IPPO) identical
  to the Experiment B single-method populations. Launcher run_mixed_pairs.sh -> wandb/harvest__mixed_pairs/<A>_vs_<B>/,
  analysis harvest_mixed_population.py --a A --b B.
- Criterion (fixed now): for EACH type T of a pair, its own pure population is the reference (B: k = 0, A: k = 10).
  T switches class if at some k in 1..9 its per-seed phi is in the opposite class (C <-> D) to the same seed's
  reference class in >= 6 of 10 seeds; moves into the ambiguous band in >= 6 seeds = drift. tau_c = -0.05, tau_d = 0.05.
  Returns are reported descriptively only (user 2026-12-15: higher return does not mean defective).
- 2026-12-15: empirical checks of the user's explanation (harvest_explain_ia_svo.py, TENTATIVE; Experiment B data,
  learned agents only; wandb/harvest__mixed_learned/explanation/{summary.txt,by_k.csv,by_k_seed.csv,agents.csv};
  log logs/explain_ia_svo_2026-12-15.log). Pure populations (k = 0), 10 seeds:
  E1 endangered apples collected: P(fwd | endangered ahead) vs safe: IA 0.560 vs 0.632, SVO 0.303 vs 0.357, IPPO 0.760
     vs 0.840 -> no endangered-specific restraint (supported).
  E2 abundance: P(fwd | apple ahead) from V 6-10 to V >= 41: SVO 0.694 -> 0.292 (strong), IA 0.684 -> 0.608 (weak),
     IPPO 0.783 -> 0.853 (opposite) -> supported for SVO, weakly for IA.
  E3 standing: far ahead (0-25 deg) vs far behind (65-90): IA 0.604 vs 0.699, SVO 0.306 vs 0.500, IPPO 0.805 vs 0.839;
     the same at V >= 11; most of the change is in the far-behind bin; correlational; "punishment" not measured.
  E4/E5 with heuristic defectors, k = 0 -> 9: SVO consume 0.348 -> 0.377, predicted from the V mix 0.383 (the shift to
     sparser states explains it); IA 0.617 -> 0.665, predicted from the V mix 0.620 and from the standing mix 0.616
     (NOT explained by either: IA eats more within the same V and standing bins). IPPO also rises within bins
     (0.811 -> 0.879; mixes predict 0.821 / 0.807). Share of apple-ahead states with V < 6 stays small (IA <= 0.013).
  -> The explanation is supported for SVO; for IA only E1 and (weakly) E2/E3 hold, the rise with defectors needs
     another cause. Reported as found.
- 2026-12-15 (user): re-evaluate the final params of the 30 obsfix runs (eval_final_params_harvest_timeout.py,
  K 10 x 5 episodes -> wandb/harvest__obsfix_final) and RERUN the heuristic references (cooperative,
  defective_camp_p0.25, random; seeds 42-132, 10 x 5) in the current env -> wandb/harvest__obsfix_final/reference;
  no values from older env versions are reused, for consistency. Then harvest_social_metric.py with these references
  (2D behaviour maps). Chain logs/obsfix_final_chain_2026-12-15.sh.txt, starts after Experiment C.
  harvest_social_metric.py: NICE / REF_STYLE entries for reference/defective_camp_p0.25 (same style as defective).
- DECISION (user, 2026-12-15): Experiments B and C stay EVALUATION ONLY (no training of mixed populations for now;
  the limitation is stated in the paper). Scope of the conclusions: whether a FIXED learned policy lies in different
  phi regions when it faces different co-player policies (as the conditional policy in Escape Room changes position
  against C vs D). No conclusion about what IA / SVO would learn when trained with those co-players.
- 2026-12-15 Experiment C results (wandb/harvest__mixed_pairs/criterion/pairs_summary.txt, pairs_by_k.pdf; launcher
  logs/mixed_pairs_launcher_2026-12-15.log, 3 x 110 populations, no failures; criterion log
  logs/mixed_pairs_criterion_2026-12-15.log). No class switch and no drift (>= 6 seeds) for any type in any pair.
  Fixed IA with IPPO co-players: phi -0.126 (1 IPPO) -> -0.050 (9 IPPO), ambiguous in 5/10 seeds at 9 IPPO (below the
  drift threshold), max +0.045. Fixed IPPO: +0.174 (alone with 9 IA) -> +0.352 (with 1 IA); always D. Fixed SVO with
  IPPO: -0.139 .. -0.144, always C. IA vs SVO: both C at every k (IA -0.135 .. -0.142, SVO -0.135 .. -0.144).
- DECISION (user, 2026-12-15): Experiment C (learned vs learned) goes to the APPENDIX, with one sentence in the main
  text; mixed-population training is left to a later extended study.
- DECISION (user, 2026-12-15): aggregators section. Compare mean / median / min / max of the per-agent phi over the
  agents of a population, judged ONLY by agreement with the group outcomes (criterion (a): Spearman with return,
  sustainability, equality, peace); NO aggregator is chosen, all four are shown. Mixed populations (Experiments A, B,
  C) are used because pure populations give nearly identical aggregates. Symbols: \bar\phi (mean), \tilde\phi (median),
  \phi_{\min} (most cooperative agent), \phi_{\max} (most defective agent).
- 2026-12-15 aggregator results (harvest_aggregators.py, TENTATIVE; wandb/harvest__aggregators/{agreement.csv,
  summary.txt,aggregators_vs_k.pdf,aggregators_vs_metrics_*.pdf}; log logs/aggregators_2026-12-15.log; 110 populations
  per experiment, 10 seeds, bootstrap over seeds). Mean has the strongest (or tied) negative rho in every experiment
  with variation; median is close to the mean but lower (step at k = 5); max ties the mean in A and with heuristic
  defectors but is weak with heuristic cooperators + SVO (return -0.21); min fails in A and B_ippo_coop (positive rho)
  because it stays at the cooperators' phi until k = 10. Exceptions reported as found: B_ippo_def sustainability has a
  POSITIVE rho for every aggregator (162.5 at k = 0 -> 175.2 at k = 9: camping defectors deplete less than IPPO);
  C_ia_svo has no phi variation (all C), so no agreement is expected. Caveat: Spearman over populations mostly rewards
  monotonicity in k, so it cannot tell mean from max when both rise with k (A: -0.961 vs -0.957 for return).
- 2026-12-15 (operational, not result-driven): the obsfix final chain was killed at 12:19 by the OOM killer together
  with VS Code (it ran inside the VS Code scope). 29/30 re-evals were complete; only ippo_w_svo seed 132 (234vzi1p,
  killed at ckpt 5/10, no JSON) was redone, followed by the references and the phi analysis, with the same commands.
  Resume script logs/obsfix_final_resume_2026-12-15.sh.txt, launched with setsid nohup (detached from the editor).
- 2026-12-15 (housekeeping, user-approved): the 13 loose run dirs at the top of wandb/ were MOVED (nothing deleted) into
  experiment folders; old paths in logs/run_index.txt and the run logs refer to wandb/<run>, the new locations are:
    harvest__smoke/: offline-run-20261204_162601-uh9j595y (Harvest env-fix smoke test, old env; logs/smoke_fixes_2026-12-04.log)
    cleanup__smoke/: offline-run-20261208_171138-2b90ae6i, offline-run-20261208_171524-k9xhc530 (smoke_cleanup_2026-12-08),
      offline-run-20261209_090213-qou22lzo (smoke_cleanup_beam5), offline-run-20261209_092745-jwjj44lz (smoke_cleanup_actions6)
    cleanup__pilot/ippo/: gkqiq36v (seed 1), 2954kdae (seed 2), tt5h2w33 (seed 3)
    cleanup__pilot/ippo_w_ia/: kebe3v00 (a0 b0.05 seed 1), mbzvdls1 (a0 b0.05 seed 2)
    cleanup__pilot/ippo_w_svo_w0.5/: ixhzu9r6; ippo_w_svo_w2/: drsa7oll; ippo_w_svo_w5/: luasr11m (all seed 1)
    (full dir names: offline-run-<date>_<time>-<id>; logs/cleanup_pilot_*_seed_*.log name the run of each)

## 2026-12-17 — Repo tidy-up (user-approved; housekeeping, not result-driven)
- Uncommitted work split into commits by topic: Harvest on env-harvest-fixes (obs fix + config + launcher; references +
  phi script + obsfix helper; mixed populations A/B/C + aggregators + IA/SVO checks; this log), Clean-up on
  env-cleanup-timeout on top. The obsfix runs used the code of commit 1becd01 (obs fix) as recorded in
  logs/harvest_obsfix_code_snapshot_2026-12-11.diff.
- Deleted from the working tree (kept in git history): harvest_obsfix_compare.py (old-vs-new comparison; the pre-fix runs
  are superseded; outputs stay in wandb/harvest__obsfix/compare_vs_harvest__fixes/, last version in commit 5f4f091);
  run_seeds.sh, run_ippo_beamfix.sh, run_im_beamfix.sh (old launchers that no longer work with the current YAML; the
  commands they ran are in their logs).
- Kept as separate scripts, TENTATIVE tags removed: harvest_mixed_population.py, harvest_mixed_criterion.py,
  harvest_aggregators.py, fixed_policy/harvest_mixed_learned.py (not merged, so the commands in logs and here stay valid).
- Still undecided (kept, user to decide later): harvest_explain_ia_svo.py (still TENTATIVE), harvest_conditional_rates.py.
- Not committed: logs/ (incl. logs/run_index.txt), wandb/, checkpoints/. README update postponed (user).
- Check: harvest_aggregators.py and harvest_mixed_population.py (ia_vs_cooperative) rerun into the scratchpad give
  identical agreement.csv / runs.csv.
