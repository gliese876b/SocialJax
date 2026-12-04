"""
Re-evaluate the saved FINAL params of finished ippo_cnn_lstm_harvest_timeout runs, without retraining, with the
trainer's own run_evaluation_episodes, so that the per-agent eval JSONs gain the policy-level conditional counters
(COND_EVENT_KEYS: endangered_ahead[_fwd], safe_ahead[_fwd], no_target, no_target_zaps, target_zaps,
target_stays, no_target_stays, approach and visible-apple counters; see the env module).

For every run dir SRC/<condition>/<wandb run>/ this
  - loads files/checkpoints/individual/harvest_timeout_seed<S>_<i>.pkl (one per agent),
  - takes the run's Hydra config from outputs/<date>/<time>/.hydra/config.yaml (matched to the wandb run timestamp,
    nearest within --max-skew seconds; the config SEED must equal the pkl seed),
  - runs --K pseudo-checkpoints of --episodes episodes each (stochastic or greedy as EVAL_GREEDY in that config),
    with eval seeds disjoint from the training-time ones (10_000_000 + 1000 * SEED + k),
  - writes OUT/<condition>/<wandb run>/files/evaluation/harvest_timeout_ippo_agent_<i>_seed_<S>.json in the same
    marl-eval layout as the trainer (step_k with step_count = k), plus config.yaml and reeval_meta.json next to it.

usage: python algorithms/IPPO/eval_final_params_harvest_timeout.py [--src wandb/harvest__default]
           [--out wandb/harvest__final] [--conditions ippo ippo_w_ia ippo_w_svo] [--runs RUN_ID ...] [--K 10] [--episodes 5]
"""
import argparse, datetime, glob, importlib.util, json, os, re, shutil, subprocess, sys, time

import jax, jax.numpy as jnp, numpy as np
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("ippo_lstm", os.path.join(HERE, "ippo_cnn_lstm_harvest_timeout.py"))
trainer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trainer)


def find_config(run_name, outputs, max_skew):
    """Hydra config.yaml whose output dir timestamp is closest to the wandb run timestamp."""
    t = datetime.datetime.strptime(re.search(r"run-(\d{8}_\d{6})", run_name)[1], "%Y%m%d_%H%M%S")
    best = None
    for p in glob.glob(os.path.join(outputs, "*", "*", ".hydra", "config.yaml")):
        d = p.split(os.sep)
        try:
            tp = datetime.datetime.strptime(f"{d[-4]} {d[-3]}", "%Y-%m-%d %H-%M-%S")
        except ValueError:
            continue
        dt = abs((tp - t).total_seconds())
        if best is None or dt < best[0]:
            best = (dt, p)
    if best is None or best[0] > max_skew:
        raise SystemExit(f"{run_name}: no Hydra config within {max_skew}s (closest: {best})")
    return best[1], best[0]


def agent_metrics(raw, i):
    """Same fields as eval_callback PART B in the trainer (plus COND_EVENT_KEYS)."""
    m = {"return": raw["returns"][:, i], "apples_collected": raw["apples"][:, i],
         "endangered_apples_collected": raw["endangered_apples_collected"][:, i], "zap_hits": raw["zap_hits"][:, i],
         "endangered_opportunities": raw["endangered_opportunities"][:, i],
         "zap_opportunities": raw["zap_opportunities"][:, i], "zap_successes": raw["zap_successes"][:, i],
         "frozen_steps": raw["freeze_steps"][:, i], "sustainability": raw["pos_reward_timesteps"][:, i],
         "original_rewards": raw["original_rewards"][:, i], "shaped_rewards": raw["shaped_rewards"][:, i]}
    m.update({k: raw[k][:, i] for k in trainer.ALL_COND_KEYS})
    m.update({f"action_{a}_count": raw["actions"][:, i, a] for a in range(raw["actions"].shape[-1])})
    return {k: np.asarray(v, float).tolist() for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="wandb/harvest__default")
    ap.add_argument("--out", default="wandb/harvest__final")
    ap.add_argument("--outputs", default="outputs", help="Hydra outputs folder")
    ap.add_argument("--conditions", nargs="+", default=["ippo", "ippo_w_ia", "ippo_w_svo"])
    ap.add_argument("--runs", nargs="*", default=None, help="only these wandb run ids (e.g. pmla2wv3)")
    ap.add_argument("--K", type=int, default=10, help="pseudo-checkpoints per run")
    ap.add_argument("--episodes", type=int, default=None, help="episodes per pseudo-checkpoint (default EVAL_EPISODES)")
    ap.add_argument("--max-skew", type=float, default=10.0)
    ap.add_argument("--no-zap", action="store_true",
                    help="ablation: replace every sampled zap by stay at evaluation time (config EVAL_NO_ZAP)")
    a = ap.parse_args()

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip() != ""
    for cond in a.conditions:
        for run_dir in sorted(glob.glob(os.path.join(a.src, cond, "offline-run-*"))):
            run = os.path.basename(run_dir)
            if a.runs and not any(r in run for r in a.runs):
                continue
            pkls = glob.glob(os.path.join(run_dir, "files", "checkpoints", "individual", "*_seed*_*.pkl"))
            by_agent = {int(re.search(r"_(\d+)\.pkl$", p)[1]): p for p in pkls}
            seeds = {int(re.search(r"seed(\d+)_", os.path.basename(p))[1]) for p in pkls}
            cfg_path, skew = find_config(run, a.outputs, a.max_skew)
            config = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
            n = config["ENV_KWARGS"]["num_agents"]
            assert seeds == {config["SEED"]}, f"{run}: pkl seeds {seeds} != config SEED {config['SEED']}"
            assert sorted(by_agent) == list(range(n)), f"{run}: agents {sorted(by_agent)}"
            assert not config["PARAMETER_SHARING"]
            config["EVAL_NO_ZAP"] = a.no_zap
            seed, episodes = config["SEED"], a.episodes or config["EVAL_EPISODES"]
            params = [trainer.load_params(by_agent[i]) for i in range(n)]

            out_dir = os.path.join(a.out, cond, run, "files", "evaluation")
            os.makedirs(out_dir, exist_ok=True)
            per_agent, eval_seeds, t0 = [{} for _ in range(n)], [], time.time()
            for k in range(a.K):
                es = 10_000_000 + 1000 * seed + k
                eval_seeds.append(es)
                raw = jax.device_get(trainer.run_evaluation_episodes(params, config, es, num_episodes=episodes)["raw"])
                raw = {key: np.asarray(v) for key, v in raw.items()}
                for i in range(n):
                    per_agent[i][f"step_{k}"] = {"step_count": k, **agent_metrics(raw, i)}
                print(f"  {cond} {run} ckpt {k + 1}/{a.K}  ({time.time() - t0:.0f}s)", flush=True)
            for i in range(n):
                data = {"socialjax": {config["ENV_NAME"]: {f"ippo (agent {i})": {f"seed_{seed}": per_agent[i]}}}}
                with open(os.path.join(out_dir, f"{config['ENV_NAME']}_ippo_agent_{i}_seed_{seed}.json"), "w") as f:
                    json.dump(data, f)
            shutil.copy(cfg_path, os.path.join(out_dir, "config.yaml"))
            with open(os.path.join(out_dir, "reeval_meta.json"), "w") as f:
                json.dump({"source_params": [by_agent[i] for i in range(n)], "hydra_config": cfg_path,
                           "config_time_skew_s": skew, "eval_seeds": eval_seeds, "K": a.K, "episodes": episodes,
                           "greedy": config.get("EVAL_GREEDY", False), "no_zap": a.no_zap, "visible_apple_bins": list(trainer.VISIBLE_APPLE_BINS),
                           "cond_event_keys": list(trainer.ALL_COND_KEYS), "standing_bins": list(trainer.STANDING_BINS), "git_head": head, "git_dirty": dirty,
                           "created": datetime.datetime.now().isoformat(timespec="seconds"),
                           "command": " ".join(sys.argv)}, f, indent=2)
            print(f"{cond:12s} {run} seed {seed}: {a.K}x{episodes} episodes in {time.time() - t0:.0f}s -> {out_dir}",
                  flush=True)


if __name__ == "__main__":
    main()
