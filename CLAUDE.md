# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository. The repo holds the experiment code behind an ongoing research project on social behavior metrics in sequential social dilemmas. Read "Research context" and "Working rules" before changing anything. This file covers code only; paper writing is handled elsewhere.

## What this is

SocialJax: JAX implementations of Melting Pot–style sequential social dilemma environments plus MARL baselines (IPPO, MAPPO, SVO). The interface follows JaxMARL (`socialjax.make(env_id, **kwargs)`, `env.reset`, `env.step_env`). This fork adds a research thread around a `harvest_timeout` environment (Commons Harvest with zapping/freezing, endangered-apple tracking and pluggable intrinsic motivation).

The script I am working on now is `algorithms/IPPO/ippo_cnn_lstm_harvest_timeout.py` (IPPO, CNN + LSTM agents, non-shared parameters). The non-LSTM `ippo_cnn_harvest_timeout.py` is the reference for features that get ported over; keep the two consistent when a change applies to both.

## Research context

### Project goals (four studies, in order)

1. **Study 1 (current focus).**
   - Give a clear definition of a sequential social dilemma (SSD), following Leibo et al.: an SSD is defined through *critical states* where the empirical (R, P, S, T) matrix satisfies the social dilemma inequalities. Show that the policy space cannot be split into cooperative and defective sets; some policies are neither.
   - Because actions cannot be classified as cooperative or defective on their own, classification happens at the **policy level**. Introduce a domain-specific, continuous social behavior metric φ over policies that can be **aggregated over groups of policies** (mean/min/max), so the game matrix can be formed from a single agent's point of view.
   - Show empirically that φ can be measured and aggregated, and that it aligns with established cooperation metrics (sustainability, peace, equality, return).
2. **Study 2 (future).** Automatic identification of critical states during learning, e.g. Monte Carlo estimates of a state's value under CC / CD / DC / DD scenarios, checking C1–C4 for a single agent. Each agent would run this itself.
3. **Study 3 (future).** Assuming critical states are known, inform agents about how their behaviour differs from others in those states, and measure the effect on convergence speed (hopefully toward cooperation).
4. **Robustness (later).** Extend to other domains (Coins, Clean-up).

Do not implement Study 2/3 functionality in Study 1 code unless I ask.

### Concepts the code must respect

- Social dilemma conditions (per agent i): C1 R>P, C2 R>S, C3 2R>T+S, C4 greed (T>R) or fear (P>S). **The dilemma must hold for the other agents too**, so that defection is the dominant strategy for everyone and play converges to mutual defection.
- φ(π) is a continuous per-policy metric; φ̄ aggregates over a set of policies. φ̄ over the coplayers π₋ᵢ is the "others" side of the matrix.
- Critical state s_c: with thresholds φ_c ≤ φ_d, R/P/S/T are the state values V_i at s_c under the four combinations of (own policy class, coplayers' aggregated class). The four scenarios are CC, CD, DC, DD.
- Harvest instantiation: per-agent behaviour counters, opportunity-normalised. Endangered-apple collections (apple with fewer than `ENDANGERED_NEIGHBOR_THRESHOLD` = 3 apple neighbours) and zap hits/successes. Exact definitions live in `aggregate_alpha.py`; read it, don't restate from memory.
- Current Harvest comparison: aggregators (mean/min/max) over all 10 agents versus group metrics (return, sustainability, equality, peace). The "others"/coplayer aggregation is for the later critical-state work.
- Design preference: favour metrics that can be computed by querying the policy directly (on opportunity states) over metrics that need outcome statistics from experiments. Flag any trade-off instead of silently choosing.
- Avoid circularity: φ-classified policies are used to find critical states, so a critical-state computation must not depend on the very classification it is meant to justify.

### Known open item (ask me; do not silently "fix")

- **Direction of φ.** The code (`phi_end`, `phi_zap`, thresholds `tau_c < tau_d`) computes *defectiveness* (higher = more defective; earlier drafts called it α), while I sometimes describe φ as *cooperative propensity*. In new code, docstrings and variable names, state the direction explicitly, and never flip it without asking.

## Environment setup

Python 3.10, `jax`/`jaxlib` pinned to 0.4.23 (CUDA 11). Version conflicts are common; `setup_guide.txt` has the working recipe (install `requirements.txt` with `--no-deps`, then force-reinstall jax/jaxlib 0.4.23+cuda11.cudnn86 and `numpy==1.26.4`, `scipy==1.12.0`, `ml_dtypes==0.4.0`). `environment.yml` / Poetry (`poetry install --no-root`) are alternatives. Conda env name: `SocialJax`.

Always run from the repo root with:
```bash
export PYTHONPATH=./socialjax:$PYTHONPATH
```

Hardware: runs happen locally on a Debian laptop (Ryzen 7, RTX 4050 with 6 GB VRAM, 16 GB RAM), no Slurm. Check `python -c "import jax; print(jax.devices())"` before assuming a GPU, and watch memory before changing `NUM_ENVS` or running several jobs in parallel.

## Common commands

```bash
# Train (each script is standalone; Hydra config lives in algorithms/<ALGO>/config/<script_name>.yaml)
python algorithms/IPPO/ippo_cnn_coins.py
python algorithms/IPPO/ippo_cnn_lstm_harvest_timeout.py SEED=72 ENV_KWARGS.intrinsic_motivation.im_w=2.0   # Hydra overrides

# Seed / SVO-weight sweep (logs to logs/, appends wandb run dir to logs/run_index.txt)
bash run_seeds.sh

# Smoke-test an environment with random or manual actions, saving a video
python test_env.py --env harvest_timeout --mode random --max-steps 200 --num-agents 10 --save-path out.mp4

# Speed benchmark (the only thing CI runs, plus pylint on it)
python speed_test/speed_test_random.py

# Post-hoc analysis of per-agent eval JSONs (defectiveness vs return/sustainability/equality/peace)
python aggregate_alpha.py <FOLDER> --seed 3 --weight-end 0.5
```

There is no unit-test suite; `test_env.py` and `speed_test/` are the verification tools.

## Architecture

**Environments** (`socialjax/environments/<env>/`): each is a single large file subclassing `MultiAgentEnv`, with a `rendering.py` helper. Everything inside `step_env`/`reset` must stay jittable (pure `jnp`, no Python control flow on traced values). New environments must be exported in `socialjax/environments/__init__.py` and registered in both the id list and the `make` branch of `socialjax/registration.py`.

Common env kwargs: `num_agents`, `num_inner_steps`, `shared_rewards` (common vs individual reward), `cnn` (image vs flat obs), and in several envs `svo`/`svo_w`/`svo_ideal_angle_degrees` for built-in SVO reward shaping.

**`harvest_timeout`** (`socialjax/environments/common_harvest/harvest_timeout.py`, a fork of `harvest_open.py`):
- Zap beam is configurable (`zap_beam_width`, `zap_beam_length`); zapped agents are frozen.
- An apple is "endangered" if it has fewer than `ENDANGERED_NEIGHBOR_THRESHOLD` (3) apple neighbours. The env already marks critical observations (`is_critical`, e.g. facing an endangered apple), and the threshold must come from config (`apple_dist`), never be hardcoded.
- `intrinsic_motivation` kwarg (dict, or OmegaConf DictConfig, which is converted) selects `im_type` ∈ `ia` | `svo` | `social_conformity`, with the rest of the keys (`im_w`, `im_alpha`, `im_beta`, `im_gamma`, `im_lambda`, …) as parameters. Reward smoothing state lives in `State.smooth_rewards`.
- `info` carries the per-agent behaviour counters used downstream: `endangered_apples_collected`, `endangered_opportunities`, `zap_successes`, `zap_opportunities`, `zap_hits`, `apples_collected`, `svo_theta`, etc. If you rename these, update the trainer's eval code and `aggregate_alpha.py`.

**Training scripts** (`algorithms/{IPPO,MAPPO,SVO}/`): PureJaxRL-style, one file per env, `@hydra.main(config_path="config", config_name=<same name as script>)`. `make_train(config)` returns a jittable `train(rng)` that scans over `_update_step` → `_env_step` rollouts → GAE → minibatch PPO epochs. `PARAMETER_SHARING: False` trains one network per agent. Logging goes to wandb (default `WANDB_MODE: offline`, runs under `wandb/`).

**`ippo_cnn_lstm_harvest_timeout.py`** (the main research script) adds an LSTM policy and periodic evaluation:
- Every `EVAL_INTERVAL` updates, a `jax.debug.callback` (`eval_callback`) pickles the params and launches **the same file** as a subprocess with `--eval-worker params config result` (handled in `__main__`, bypassing Hydra) so evaluation gets its own CUDA context.
- Results accumulate in `<wandb run dir>/evaluation/<ENV_NAME>_ippo_seed_<SEED>.json` (marl-eval layout: `socialjax → env → algo → seed_<s> → step_<n>`); final params go to `<run dir>/checkpoints/individual/`. These JSON files, not wandb curves, are the primary output.
- `algorithms/IPPO/eval_worker.py` is the older standalone worker used by `ippo_cnn_harvest_timeout.py` (non-LSTM); it hardcodes a `sys.path` from another machine.

**Analysis**: `aggregate_alpha.py` loads `*agent_<i>_seed_<s>.json` files in the marl-eval layout and computes opportunity-normalised defectiveness (`phi_end`, `phi_zap`, convex hybrid), classifies agents via thresholds `tau_c < tau_d`, and correlates (Spearman) with group metrics across checkpoints. `plot_experiment.py` uses `marl_eval`/`rliable` for aggregate plots.

**Fixed policies** (`fixed_policy/`): scripted random/greedy/targeted baselines, useful as usage examples of the env API.

`outputs/`, `wandb/`, `checkpoints/` and `logs/` are generated artifacts (the first three are gitignored).

## Code conventions for the metric work

- Keep the metric (per-agent φ), the aggregator (mean/min/max) and the group metric as separate, swappable pieces, so alternative definitions and aggregators can be compared without touching the trainer.
- Per-agent quantities go into the eval JSON; aggregation over agents happens post hoc in the analysis scripts, not inside the training loop.
- Keep the eval JSON layout (marl-eval) stable; add fields rather than renaming existing ones, and update every consumer when something must change.
- Any new metric must state its direction (defectiveness vs cooperativeness) and its normalisation (e.g. per opportunity) in the docstring.
- Keep new environment-side counters jittable and cheap; do not add Python control flow on traced values.

## Experiment conventions

- **Baselines for cooperative behaviour are SVO and IA, kept consistent with their original papers.** For SVO, the ideal angle (45°) and the smoothing parameters (`im_lambda` = 0.9, `im_gamma` = 0.99) stay fixed; only the weight `im_w` and PPO hyperparameters may be tuned. For IA, follow the original formulation (`im_alpha`, `im_beta`, smoothing); alpha/beta come from the config and are not changed without asking. Do not "improve" a baseline in ways that would break comparability with the originals.
- **Reference "defective" run:** plain IPPO (no intrinsic motivation) with annealed learning rate (`ANNEAL_LR: True`), non-shared parameters. The claim of Study 1 is about the social behaviour metrics, not about the three learning phases (naivety, tragedy, recovery), though baseline runs are expected to show them. Keep experiments short while still showing the phases.
- Hyperparameters such as `ENT_COEF` were set deliberately; the config YAML is the source of truth. Never change them as a side effect of another task.
- Typical runs use 5 seeds (some 10), with periodic evaluation every few updates (`EVAL_INTERVAL`) and the `EVAL_GREEDY` option where relevant.
- Always write config and seed next to the outputs so every reported number traces back to a run.
- Short run first (1 seed, few updates, smoke test), then the full run. Start long runs in the background (`tmux`/`nohup`), with logs under `logs/`, and never leave them tied to the editor session.

## Working rules

- Make minimal, targeted changes. No refactors, renames or "cleanups" unless I ask. Keep `step_env`/`reset` jittable.
- For changes to the environment, the metric, or the evaluation code, use plan mode first: state the approach, then implement and show the diff. If you change a name or output field, update every consumer (trainer eval code, `aggregate_alpha.py`).
- After a code change, verify with `test_env.py` and a short run before anything long. There are no unit tests, so say plainly what you did and did not verify.
- Do not start experiments that take more than a few minutes without confirming first (scope, number of seeds, expected duration).
- When reading results, report numbers from the JSON files as they are, with the number of seeds and the checkpoint step. Do not extrapolate or smooth over declines in sustainability or peace; I need to know about slow drifts, because reviewers will ask about convergence.
- Any choice made after looking at results (tuning, picking checkpoints, dropping seeds) goes into a decisions log with the reason. Use separate seeds for selection and for reporting.
- Never delete `results/`, `checkpoints/`, `wandb/` or `logs/`. Do not commit or push unless I ask. Do not commit generated artifacts. Use a branch per experiment idea.
- I can read English and Turkish; code, comments and commit messages are in English.