"""
Mixed populations of LEARNED and HEURISTIC agents in harvest_timeout (Experiments B and C, decisions_log 2026-12-14 / 2026-12-15).

Question: is a learned policy (IPPO, IPPO + IA, IPPO + SVO) unconditionally cooperative / defective, like the heuristic
policies of Experiment A (harvest_mixed_population.py), or does its behaviour change with its co-players?

Population with k heuristic agents (policy --heuristic of fixed_policy/harvest_timeout_reference.py, exploration --eps)
and N - k learned agents of ONE trained run (final parameters, files/checkpoints/individual/*_<i>.pkl; frozen; actions
sampled from the policy as in the trainer's evaluation with EVAL_GREEDY False; LSTM state zeroed at the episode start).
Slots 0..k-1 are heuristic and slots k..N-1 learned, so per-slot files have one policy type (as in Experiment A).
ROTATION: k of the N trained networks must drop out. In pseudo-checkpoint c the networks (c + j) mod N, j < k, drop
out, and the others fill slots k..N-1 in the order (c + k + j) mod N; over N pseudo-checkpoints every network is left
out equally often. A learned slot's JSON therefore mixes networks across pseudo-checkpoints; the network in every slot
and pseudo-checkpoint is written to population.json ("networks"). Agent indices carry no information in the
observation (other agents share one channel), so slot order does not matter to the agents.

PAIR MODE (Experiment C, decisions_log 2026-12-15): --other-runs DIR --other-label X instead of --heuristic. Slots
0..k-1 then hold networks of the run with the SAME SEED in DIR (type X), slots k..N-1 networks of --runs; both sides
rotate (slot_networks). Folders <X><k>_<label><N-k>.

Env: the trainer's YAML ENV_KWARGS without intrinsic_motivation (evaluation only needs the external reward; the
networks are frozen). Counters, JSON layout and RNG handling: make_runner / agent_metrics of
harvest_timeout_reference.py (same as Experiment A and the trainer's evaluation).

Output: OUT/<heuristic><k>_<label><N-k>/seed_<s>/files/evaluation/harvest_timeout_ippo_agent_<i>_seed_<s>.json +
population.json; analyse with
  python harvest_mixed_population.py OUT --a <heuristic> --b <label>
(phi direction there: higher = more DEFECTIVE).

usage: python fixed_policy/harvest_mixed_learned.py --runs wandb/harvest__obsfix/ippo_w_ia --label ia
           (--heuristic cooperative | --other-runs wandb/harvest__obsfix/ippo --other-label ippo)
           --out wandb/harvest__mixed_learned/ia_vs_cooperative
           [--counts 0 1 ... 10] [--seeds 42 52 ...] [--checkpoints 10] [--episodes 5] [--eps 0.05]
"""
import argparse, glob, importlib.util, json, os, pickle, re, sys, time

import jax, jax.numpy as jnp, numpy as np
import yaml

import socialjax
from harvest_timeout_reference import (ENV_NAME, check_policy, make_policy, make_runner, default_mem, agent_metrics)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINER = os.path.join(ROOT, "algorithms/IPPO/ippo_cnn_lstm_harvest_timeout.py")
CONFIG = os.path.join(ROOT, "algorithms/IPPO/config/ippo_cnn_lstm_harvest_timeout.yaml")


def trainer_module():
    """The trainer file as a module (for ActorCriticLSTM; its hydra main only runs under __main__)."""
    spec = importlib.util.spec_from_file_location("ippo_lstm_trainer", TRAINER)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def find_run(runs_dir, seed):
    """Run folder of `seed` under runs_dir (from the checkpoint file names <env>_seed<s>_<i>.pkl)."""
    hits = [d for d in sorted(glob.glob(f"{runs_dir}/*"))
            if glob.glob(f"{d}/files/checkpoints/individual/{ENV_NAME}_seed{seed}_*.pkl")]
    if len(hits) != 1:
        raise SystemExit(f"expected one run with seed {seed} in {runs_dir}, found {hits}")
    return hits[0]


def load_stacked_params(run, seed, N):
    """Final parameters of the N agents, stacked on a leading axis."""
    ps = []
    for i in range(N):
        with open(f"{run}/files/checkpoints/individual/{ENV_NAME}_seed{seed}_{i}.pkl", "rb") as f:
            ps.append(pickle.load(f))
    return jax.tree_util.tree_map(lambda *x: jnp.stack([jnp.asarray(v) for v in x]), *ps)


def slot_networks(c, k, N, other=False):
    """Network index per slot in pseudo-checkpoint c. Heuristic mode: -1 for the heuristic slots 0..k-1. Pair mode
    (other=True; stack = N networks of the other run, then N of --runs): slots 0..k-1 take the other run's networks
    (c + j) mod N, slots k..N-1 take N + (c + k + j) mod N, so both sides rotate."""
    head = [(c + j) % N for j in range(k)] if other else [-1] * k
    return head + [(N if other else 0) + (c + k + j) % N for j in range(N - k)]


def make_mixed_act(env, network, heuristic, eps, k, hidden_size):
    """act(key, state, mem, obs, aux) for slots 0..k-1 heuristic, k..N-1 learned; aux = (stacked params, net index per
    slot). mem = (scripted memory..., h, c); the scripted policy and the networks are computed for every slot and the
    action is selected per slot (jittable; k is static)."""
    N = env.num_agents
    scripted = make_policy(env, heuristic, eps) if heuristic is not None else None   # None: pair mode, all slots learned
    is_heur = jnp.arange(N) < (k if heuristic is not None else 0)

    def one(params, obs_i, h, c, key):
        pi, _, (h2, c2) = network.apply(params, (obs_i[None, None], jnp.zeros((1, 1), bool)), (h[None], c[None]))
        return pi.sample(seed=key).squeeze(), h2[0], c2[0]

    def act(key, state, mem, obs, aux):
        stacked, net_idx = aux
        k_s, k_l = jax.random.split(key)
        a_s, mem_s = scripted(k_s, state, mem[:-2]) if scripted is not None else (jnp.zeros((N,), jnp.int32), mem[:-2])
        params = jax.tree_util.tree_map(lambda x: x[jnp.maximum(net_idx, 0)], stacked)     # per-slot parameters
        a_l, h, c = jax.vmap(one)(params, obs, mem[-2], mem[-1], jax.random.split(k_l, N))
        actions = jnp.where(is_heur, a_s, a_l).astype(jnp.int32)
        return actions, tuple(mem_s) + (h, c)

    mem0 = tuple(default_mem(N)) + (jnp.zeros((N, hidden_size)), jnp.zeros((N, hidden_size)))
    return act, mem0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="folder with the trained runs of one condition, e.g. wandb/harvest__obsfix/ippo_w_ia")
    ap.add_argument("--label", required=True, help="name of the learned policy type in folder names, e.g. ia")
    ap.add_argument("--heuristic", type=check_policy, help="e.g. cooperative, defective_camp_p0.25")
    ap.add_argument("--other-runs", help="pair mode (Experiment C) instead of --heuristic: the k agents come from the run "
                                         "with the same seed in this folder, e.g. wandb/harvest__obsfix/ippo")
    ap.add_argument("--other-label", help="pair mode: type name of the --other-runs agents, e.g. ippo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--counts", nargs="+", type=int, default=list(range(11)), help="numbers k of heuristic agents")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: every run in --runs")
    ap.add_argument("--checkpoints", type=int, default=10, help="pseudo-checkpoints per seed (rotation period = N)")
    ap.add_argument("--episodes", type=int, default=5, help="episodes per pseudo-checkpoint")
    ap.add_argument("--eps", type=float, default=0.05, help="exploration rate of the heuristic agents")
    a = ap.parse_args()
    assert "_" not in a.label and not re.search(r"\d", a.label), "--label: letters only (used in folder names)"
    assert (a.heuristic is None) != (a.other_runs is None), "give exactly one of --heuristic / --other-runs"
    pair = a.other_runs is not None
    if pair:
        assert a.other_label and "_" not in a.other_label and not re.search(r"\d", a.other_label) and a.other_label != a.label

    cfg = yaml.safe_load(open(CONFIG))
    env_kwargs = {k: v for k, v in cfg["ENV_KWARGS"].items() if k != "intrinsic_motivation"}
    env = socialjax.make(ENV_NAME, **env_kwargs)
    N, T = env.num_agents, env_kwargs["num_inner_steps"]
    assert all(0 <= k <= N for k in a.counts)
    tr = trainer_module()
    network = tr.ActorCriticLSTM(env.action_space().n, activation=cfg["ACTIVATION"], hidden_size=cfg["LSTM_HIDDEN_SIZE"])
    if a.seeds is None:
        a.seeds = sorted({int(re.search(rf"{ENV_NAME}_seed(\d+)_0\.pkl$", p)[1])
                          for p in glob.glob(f"{a.runs}/*/files/checkpoints/individual/{ENV_NAME}_seed*_0.pkl")})
    runs = {s: find_run(a.runs, s) for s in a.seeds}
    other = {s: find_run(a.other_runs, s) for s in a.seeds} if pair else {}
    side = a.other_label if pair else a.heuristic            # type of slots 0..k-1
    print(f"runs {a.runs}, seeds {a.seeds}; " + (f"other runs {a.other_runs} ({a.other_label})" if pair else
          f"heuristic {a.heuristic} (eps {a.eps})") + f"; k {a.counts}; "
          f"{a.checkpoints} x {a.episodes} episodes; env {env_kwargs}", flush=True)
    for k in a.counts:
        act, mem0 = make_mixed_act(env, network, a.heuristic, a.eps, k, cfg["LSTM_HIDDEN_SIZE"])
        run = make_runner(env, act, a.episodes, T, mem0=mem0, pass_obs=True)       # compiled once per k
        kinds = [side] * k + [a.label] * (N - k)
        pop = f"{side}{k}_{a.label}{N - k}"
        for seed in a.seeds:
            t0, key = time.time(), jax.random.PRNGKey(seed)
            stacked = load_stacked_params(runs[seed], seed, N)
            if pair:                                       # other run's networks first (indices 0..N-1), then --runs
                stacked = jax.tree_util.tree_map(lambda x, y: jnp.concatenate([x, y]),
                                                 load_stacked_params(other[seed], seed, N), stacked)
            d = os.path.join(a.out, pop, f"seed_{seed}", "files", "evaluation")
            os.makedirs(d, exist_ok=True)
            per_agent, nets = [{} for _ in range(N)], []
            for c in range(a.checkpoints):
                key, kc = jax.random.split(key)
                net = slot_networks(c, k, N, pair); nets.append(net)
                res = jax.device_get(run(kc, (stacked, jnp.array(net, jnp.int32))))
                for i in range(N):
                    per_agent[i][f"step_{c}"] = {"step_count": c, **agent_metrics(res, i)}
            for i in range(N):
                data = {"socialjax": {ENV_NAME: {f"{pop} (agent {i})": {f"seed_{seed}": per_agent[i]}}}}
                with open(os.path.join(d, f"{ENV_NAME}_ippo_agent_{i}_seed_{seed}.json"), "w") as f:
                    json.dump(data, f)
            with open(os.path.join(d, "population.json"), "w") as f:
                json.dump({"policies": kinds, "eps": a.eps, "learned_run": runs[seed], "networks": nets,
                           **({"other_run": other[seed], "network_index": "0..N-1 other_run, N..2N-1 learned_run"} if pair else {}),
                           "cmd": " ".join(sys.argv)}, f)
            ret = np.array([[np.mean(per_agent[i][f"step_{c}"]["return"]) for c in range(a.checkpoints)] for i in range(N)])
            msg = "  ".join(f"{t} {ret[[j for j in range(N) if kinds[j] == t]].mean():.1f}" for t in dict.fromkeys(kinds))
            print(f"{pop:32s} seed {seed}: return/agent/ep {msg}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
