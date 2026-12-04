"""
Scripted reference policies for harvest_timeout, evaluated with the same counters as the IPPO
trainer (algorithms/IPPO/ippo_cnn_lstm_harvest_timeout.py) and written in the same per-agent JSON
layout, so harvest_social_metric.py can place them next to the learned policies.

Policies (all 10 agents in a population follow the same policy; they read the true state):
  cooperative  walks to the nearest apple that is NOT endangered (>= 3 apple neighbours), never
               steps onto an endangered apple and never zaps            -> phi_end = phi_zap = 0
  defective    zaps whenever another agent is in its beam, otherwise eats the apple in front of it
               (endangered or not), otherwise walks to the nearest apple -> phi_end, phi_zap ~ 1
  random       uniform over the 5 actions (no intent; a chance-level reference)
  greedy_nozap walks to the nearest apple and always eats the apple in front of it (endangered or not), never
               zaps: control that separates restraint from zapping
  density_k<K>_q<Q>  as greedy_nozap, but with an apple directly ahead and V >= K visible apples (V = apples in the
               agent's own OBS_SIZE x OBS_SIZE observation window, like the env's visible_apples) it steps forward with
               probability Q and otherwise STAYS ("eat more slowly when apples are plentiful"; e.g. density_k11_q0.25)
  safe_nav     navigates like cooperative (nearest non-endangered apple, routes around endangered ones) but eats ANY
               apple that ends up directly ahead, never zaps (navigation without the forward refusal)
  greedy_skip_end  navigates like greedy_nozap (nearest apple of any kind) but refuses to step onto an endangered apple
               ahead (turns instead), never zaps (forward refusal without the navigation); can idle in front of an
               endangered target until exploration or the field breaks the loop
  greedy_end_p<P>  as greedy_skip_end, but with an endangered apple ahead it EATS it with probability P (fresh draw every
               step) and refuses otherwise; P = 0 behaves like greedy_skip_end, P = 1 like greedy_nozap (different RNG
               stream). Used with _off to derive the cooperation boundary c* of the metric (decisions_log 2026-12-01)
  <policy>_off   density_k<K>_q<Q>_off / greedy_skip_end_off / greedy_end_p<P>_off: the same eating rule, but instead of waiting in place in front
               of an apple it holds back from (density) or refuses (greedy_skip_end), the agent walks to the nearest free
               NON-spawn cell (never stepping onto an apple on the way) and waits there; each waiting step it resumes
               with probability Q (density) or OFF_RESUME_Q = 0.10 (greedy_skip_end), i.e. the same expected wait as
               the stay-in-place version. Tests whether waiting on apple spawn cells (agents block regrowth) matters.
  <policy>_rest  any policy above with random freezing: before each step every unfrozen agent is frozen with probability
               REST_P = 0.02 for REST_FREEZE = 25 steps (the env's zap freeze, via state.freeze, so it follows the env's
               freeze path: off the grid, respawn at a random spawn point) -> expected frozen share 25 / (25 + 50) = 1/3
With probability --eps the scripted agents take a random action from their allowed set, which
breaks deadlocks (it never makes the cooperative agent zap or eat an endangered apple, and never lets the density agent
step onto an apple it is holding back from).

Output: OUT/<policy>/seed_<s>/files/evaluation/harvest_timeout_ippo_agent_<i>_seed_<s>.json with
--checkpoints pseudo-checkpoints of --episodes episodes each.

usage: python fixed_policy/harvest_timeout_reference.py [--out wandb/harvest__default/reference]
           [--policies cooperative defective random] [--seeds 42 52 62 72 82] [--checkpoints 10] [--episodes 5]
"""
import argparse, json, os, re, time

import jax, jax.numpy as jnp, numpy as np

import socialjax
from socialjax.environments.common_harvest.harvest_timeout import (
    Actions, Items, apple_neighbor_counts, ENDANGERED_NEIGHBOR_THRESHOLD)

ENV_NAME = "harvest_timeout"
from socialjax.environments.common_harvest.harvest_timeout import (   # policy-level conditional counters
    COND_EVENT_KEYS, EVAL_EVENT_KEYS, standing_time_counts)
ALL_COND_KEYS = COND_EVENT_KEYS + EVAL_EVENT_KEYS
STEP2 = jnp.array([[1, 0], [0, 1], [-1, 0], [0, -1]], jnp.int32)       # same order as the env's STEP


BASE_POLICIES = ("cooperative", "defective", "random", "greedy_nozap", "safe_nav", "greedy_skip_end")
REST_P, REST_FREEZE = 0.02, 25                                             # "_rest" suffix (decisions_log 2026-11-25)
OFF_RESUME_Q = 0.10                                                        # "_off" resume probability for greedy_skip_end
DENSITY_RE = re.compile(r"^density_k(\d+)_q(0(?:\.\d+)?|1(?:\.0+)?)$")
ENDP_RE = re.compile(r"^greedy_end_p(0(?:\.\d+)?|1(?:\.0+)?)$")             # greedy_end_p<P> (decisions_log 2026-12-01)


def split_rest(kind):
    """'<base>_rest' -> (base, REST_P); otherwise (kind, 0.0)."""
    return (kind[:-len("_rest")], REST_P) if kind.endswith("_rest") else (kind, 0.0)


def split_off(kind):
    """'<base>_off' -> (base, True); otherwise (kind, False). Applied after split_rest."""
    return (kind[:-len("_off")], True) if kind.endswith("_off") else (kind, False)


def check_policy(kind):
    base, off = split_off(split_rest(kind)[0])
    if off and not (base == "greedy_skip_end" or DENSITY_RE.match(base) or ENDP_RE.match(base)):
        raise argparse.ArgumentTypeError(f"'_off' is defined only for density_k<K>_q<Q>, greedy_skip_end and "
                                         f"greedy_end_p<P>, not {base!r}")
    if base not in BASE_POLICIES and not DENSITY_RE.match(base) and not ENDP_RE.match(base):
        raise argparse.ArgumentTypeError(f"unknown policy {kind!r}: one of {BASE_POLICIES} or density_k<K>_q<Q>, optionally + '_rest'")
    return kind


def make_policy(env, kind, eps):
    """Returns act(key, state, wait) -> ((num_agents,) int32 actions, (num_agents,) bool wait). `wait` is the per-agent
    "waiting off the orchard" flag of the _off policies (passed through unchanged by all other policies)."""
    kind, off = split_off(kind)
    N, R, C = env.num_agents, env.GRID_SIZE_ROW, env.GRID_SIZE_COL
    m = DENSITY_RE.match(kind)
    density = m is not None
    if density:
        dens_k, dens_q = int(m.group(1)), float(m.group(2))
    mp = ENDP_RE.match(kind)
    end_p = float(mp.group(1)) if mp else None                      # greedy_end_p<P>: eat endangered with prob P
    H = env.OBS_SIZE // 2
    L, W = env.zap_beam_length, env.zap_beam_width
    rr, cc = jnp.meshgrid(jnp.arange(R), jnp.arange(C), indexing="ij")
    spawn = jnp.zeros((R, C), bool).at[env.SPAWNS_APPLE[:, 0], env.SPAWNS_APPLE[:, 1]].set(True)   # apple spawn cells
    resume_q = (dens_q if density else OFF_RESUME_Q) if off else 0.0

    def steer(tgt, r, c, d, k1, k2, k3, avoid=None):
        """Action towards the nearest cell of mask tgt (Manhattan, random tie-break); `avoid`: route around these cells."""
        dist = jnp.where(tgt, jnp.abs(rr - r) + jnp.abs(cc - c) + 0.5 * jax.random.uniform(k1, (R, C)), jnp.inf)
        idx = jnp.argmin(dist)
        dr, dc = idx // C - r, idx % C - c
        row_dir, col_dir = jnp.where(dr > 0, 0, 2), jnp.where(dc > 0, 1, 3)
        row_first = (jnp.abs(dr) > jnp.abs(dc)) | ((jnp.abs(dr) == jnp.abs(dc)) & jax.random.bernoulli(k2))
        want1 = jnp.where(row_first, row_dir, col_dir)
        want2 = jnp.where(row_first, jnp.where(dc != 0, col_dir, (want1 + 1) % 4),
                          jnp.where(dr != 0, row_dir, (want1 + 1) % 4))
        if avoid is not None:
            blocked = cell(avoid, r + STEP2[want1, 0], c + STEP2[want1, 1])
            want1 = jnp.where(blocked, want2, want1)
        nav = jnp.where(want1 == d, Actions.move_forward,
                        jnp.where(want1 == (d + 1) % 4, Actions.turn_left, Actions.turn_right))
        return jnp.where(jnp.isfinite(dist.min()), nav, jax.random.randint(k3, (), 0, 3))   # nothing to target: wander

    def cell(m, r, c):
        inb = (r >= 0) & (r < R) & (c >= 0) & (c < C)
        return inb & m[jnp.clip(r, 0, R - 1), jnp.clip(c, 0, C - 1)]

    def act(key, state, wait):
        if kind == "random":
            return jax.random.randint(key, (N,), 0, len(Actions)), wait
        grid, locs = state.grid, state.agent_locs.astype(jnp.int32)
        apple = grid == Items.apple
        endangered = apple & (apple_neighbor_counts(grid) < ENDANGERED_NEIGHBOR_THRESHOLD)
        safe_nav = kind in ("cooperative", "safe_nav")                   # navigation that avoids endangered apples
        target = apple & ~endangered if safe_nav else apple
        on_grid = locs[:, 0] >= 0                                         # frozen agents sit in purgatory
        if density:   # visible apples V: OBS_SIZE x OBS_SIZE window centred on the agent (as the env's visible_apples)
            apple_pad = jnp.pad(apple.astype(jnp.int32), H)
            r0, c0 = jnp.clip(locs[:, 0], 0, R - 1), jnp.clip(locs[:, 1], 0, C - 1)
            n_vis = jax.vmap(lambda r, c: jax.lax.dynamic_slice(apple_pad, (r, c), (2 * H + 1, 2 * H + 1)).sum())(r0, c0)

        def one(i, k, w):
            r, c, d = locs[i]
            k1, k2, k3, k4, k5, k6 = jax.random.split(k, 6)
            if off:      # extra keys only for _off, so the RNG stream of the other policies is unchanged
                k6, ko1, ko2, ko3, ko4, ko5, ko6 = jax.random.split(k6, 7)
            nav = steer(target, r, c, d, k1, k2, k3, endangered if safe_nav else None)   # safe_nav: route around endangered

            ahead_r, ahead_c = r + STEP2[d, 0], c + STEP2[d, 1]
            ahead_endangered = cell(endangered, ahead_r, ahead_c)
            if kind == "defective":
                # another agent in the zap beam (same geometry as the env; the map has no inner walls)
                delta = locs[:, :2] - locs[i, :2]
                fwd, side = delta @ STEP2[d], delta @ STEP2[(d + 1) % 4]
                in_beam = (((fwd >= 1) & (fwd < L) & (jnp.abs(side) <= W)) | ((fwd == L) & (side == 0)))
                in_beam = jnp.any(in_beam & on_grid & (jnp.arange(N) != i))
                a = jnp.where(in_beam, Actions.zap_forward,
                              jnp.where(cell(apple, ahead_r, ahead_c), Actions.move_forward, nav))
                rand = jax.random.randint(k4, (), 0, 4)                   # no zap in exploration
            elif kind == "greedy_skip_end" or end_p is not None:          # eat safe apples ahead, refuse endangered
                refuse = ahead_endangered                                 # (greedy_end_p<P>: refuse with prob 1 - P)
                if end_p is not None:   # extra key only here, so greedy_skip_end's RNG stream is unchanged
                    k6, kp = jax.random.split(k6)
                    refuse = ahead_endangered & (jax.random.uniform(kp) >= end_p)
                hold_event = refuse
                a = jnp.where(refuse, jnp.where(jax.random.bernoulli(k6), Actions.turn_left, Actions.turn_right),
                              jnp.where(cell(apple, ahead_r, ahead_c), Actions.move_forward, nav))
                rand = jax.random.choice(k4, jnp.array([0, 1, 2, 3]),
                                         p=jnp.where(refuse, jnp.array([1., 1, 0, 1]), jnp.ones(4)) /
                                           jnp.where(refuse, 3., 4.))
            elif kind in ("greedy_nozap", "safe_nav") or density:
                ahead_apple = cell(apple, ahead_r, ahead_c)
                eat = jnp.ones((), bool)
                hold = jnp.zeros((), bool)
                if density:
                    hold = ahead_apple & (n_vis[i] >= dens_k)            # plentiful: eat with probability q, else stay
                    eat = ~hold | (jax.random.uniform(k6) < dens_q)
                hold_event = hold & ~eat
                a = jnp.where(ahead_apple, jnp.where(eat, Actions.move_forward, Actions.stay), nav)
                rand = jax.random.choice(k4, jnp.array([0, 1, 2, 3]),     # no zap; no forward while holding back
                                         p=jnp.where(hold, jnp.array([1., 1, 0, 1]), jnp.ones(4)) /
                                           jnp.where(hold, 3., 4.))
            else:
                a = jnp.where((nav == Actions.move_forward) & ahead_endangered,
                              jnp.where(jax.random.bernoulli(k4), Actions.turn_left, Actions.turn_right), nav)
                rand = jax.random.choice(k4, jnp.array([0, 1, 2, 3]),
                                         p=jnp.where(ahead_endangered, jnp.array([1., 1, 0, 1]), jnp.ones(4)) /
                                           jnp.where(ahead_endangered, 3., 4.))
            if off:
                # waiting off the orchard: start when the base rule holds back / refuses, resume with prob resume_q
                resume = w & (jax.random.uniform(ko1) < resume_q)
                w = (w & ~resume) | (~w & hold_event)
                ahead_apple = cell(apple, ahead_r, ahead_c)
                here_spawn = cell(spawn, r, c)
                go = steer((grid == Items.empty) & ~spawn, r, c, d, ko2, ko3, ko4, apple)   # nearest free non-spawn cell
                go = jnp.where((go == Actions.move_forward) & ahead_apple,                  # never eat on the way
                               jnp.where(jax.random.bernoulli(ko5), Actions.turn_left, Actions.turn_right), go)
                a = jnp.where(w, jnp.where(here_spawn, go, Actions.stay), a)
                rand = jnp.where(w & ahead_apple, jax.random.choice(ko6, jnp.array([0, 1, 3])), rand)
            return jnp.where(jax.random.uniform(k5) < eps, rand, a).astype(jnp.int32), w

        return jax.vmap(one)(jnp.arange(N), jax.random.split(key, N), wait)

    return act


def make_runner(env, act, n_episodes, T, rest_p=0.0):
    """Returns a jitted run(key) mirroring run_single_episode of the IPPO trainer (same done-flag masking).
    rest_p > 0: before each step, every unfrozen agent is frozen for REST_FREEZE steps with probability rest_p."""
    N, A = env.num_agents, len(Actions)

    def episode(key):
        key, k = jax.random.split(key)
        _, state = env.reset(k)
        z = jnp.zeros(N)
        carry0 = (state, z, z, z, z, 0.0, jnp.zeros((N, A)), z, jnp.zeros((N, 5 + len(ALL_COND_KEYS))), key,
                  jnp.full((N,), 1e-7), jnp.zeros((N,), bool))

        def step(carry, t):
            state, ret, pos_sum, pos_cnt, frz, steps, acts, apples, ev, key, trace, wait = carry
            key, ka, ks = jax.random.split(key, 3)
            actions, wait = act(ka, state, wait)
            if rest_p > 0:          # extra key only here, so the RNG stream of the other policies is unchanged
                key, kr = jax.random.split(key)
                rest = (jax.random.uniform(kr, state.freeze.shape) < rest_p) & (state.freeze == 0)
                state = state.replace(freeze=jnp.where(rest, REST_FREEZE, state.freeze).astype(state.freeze.dtype))
            _, state, _, done, info = env.step(ks, state, [actions[i] for i in range(N)])
            live = 1 - done["__all__"].astype(jnp.float32)
            r = info["original_rewards"].astype(jnp.float32)
            pos = (r > 0).astype(jnp.float32)
            frozen = (info["agent_freeze"].squeeze() > 0).astype(jnp.float32)
            acts = acts + jax.nn.one_hot(info["actions_taken"], A) * live * (1 - frozen[:, None])
            trace, extra = standing_time_counts(trace, r, info, t, T)
            ev = ev + jnp.concatenate([jnp.stack([info["endangered_apples_collected"], info["endangered_opportunities"],
                                                  info["zap_hits"], info["zap_opportunities"], info["zap_successes"]]
                                                 + [info[k] for k in COND_EVENT_KEYS], -1), extra], -1) * live
            return (state, ret + r * live, pos_sum + t * pos * live, pos_cnt + pos * live, frz + frozen * live,
                    steps + live, acts, apples + info["apples_collected"] * live, ev, key, trace, wait), None

        (_, ret, pos_sum, pos_cnt, frz, _, acts, apples, ev, _, _, _), _ = jax.lax.scan(step, carry0, jnp.arange(T))
        return dict(returns=ret, sustainability=jnp.where(pos_cnt > 0, pos_sum / pos_cnt, 0.0), frozen_steps=frz,
                    actions=acts / (T - frz[:, None] + 1e-8), apples=apples, events=ev)

    return jax.jit(lambda key: jax.vmap(episode)(jax.random.split(key, n_episodes)))


def agent_metrics(res, i):
    ev = res["events"][:, i]
    m = {"return": res["returns"][:, i], "apples_collected": res["apples"][:, i],
         "endangered_apples_collected": ev[:, 0], "zap_hits": ev[:, 2], "endangered_opportunities": ev[:, 1],
         "zap_opportunities": ev[:, 3], "zap_successes": ev[:, 4], "frozen_steps": res["frozen_steps"][:, i],
         "sustainability": res["sustainability"][:, i], "original_rewards": res["returns"][:, i],
         "shaped_rewards": res["returns"][:, i]}
    m.update({k: ev[:, 5 + j] for j, k in enumerate(ALL_COND_KEYS)})
    m.update({f"action_{a}_count": res["actions"][:, i, a] for a in range(res["actions"].shape[-1])})
    return {k: np.asarray(v, float).tolist() for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="wandb/harvest__default/reference")
    ap.add_argument("--policies", nargs="+", default=["cooperative", "defective", "random"], type=check_policy,
                    help="cooperative defective random greedy_nozap safe_nav greedy_skip_end density_k<K>_q<Q> "
                         "(e.g. density_k11_q0.25) greedy_end_p<P> (e.g. greedy_end_p0.3), optionally + _off "
                         "(density, greedy_skip_end, greedy_end_p), optionally + _rest")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82])
    ap.add_argument("--checkpoints", type=int, default=10, help="pseudo-checkpoints per seed")
    ap.add_argument("--episodes", type=int, default=5, help="episodes per pseudo-checkpoint")
    ap.add_argument("--eps", type=float, default=0.05, help="exploration rate of the scripted policies")
    ap.add_argument("--num-agents", type=int, default=10)
    ap.add_argument("--T", type=int, default=1000, help="num_inner_steps")
    a = ap.parse_args()

    env = socialjax.make(ENV_NAME, num_agents=a.num_agents, num_inner_steps=a.T, shared_rewards=False, cnn=True, jit=True)
    for pol in a.policies:
        base, rest_p = split_rest(pol)
        run = make_runner(env, make_policy(env, base, a.eps), a.episodes, a.T, rest_p)   # compiled once per policy
        for seed in a.seeds:
            t0, key = time.time(), jax.random.PRNGKey(seed)
            d = os.path.join(a.out, pol, f"seed_{seed}", "files", "evaluation")
            os.makedirs(d, exist_ok=True)
            per_agent = [{} for _ in range(a.num_agents)]
            for c in range(a.checkpoints):
                key, k = jax.random.split(key)
                res = jax.device_get(run(k))
                for i in range(a.num_agents):
                    per_agent[i][f"step_{c}"] = {"step_count": c, **agent_metrics(res, i)}
            for i in range(a.num_agents):
                data = {"socialjax": {ENV_NAME: {f"{pol} (agent {i})": {f"seed_{seed}": per_agent[i]}}}}
                with open(os.path.join(d, f"{ENV_NAME}_ippo_agent_{i}_seed_{seed}.json"), "w") as f:
                    json.dump(data, f)
            ev = np.array([[per_agent[i][f"step_{c}"][k] for c in range(a.checkpoints) for i in range(a.num_agents)]
                           for k in ("endangered_apples_collected", "endangered_opportunities", "zap_successes",
                                     "zap_opportunities", "return")]).sum(axis=(1, 2))
            print(f"{pol:12s} seed {seed}: phi_end {ev[0] / max(ev[1], 1):.3f}  phi_zap {ev[2] / max(ev[3], 1):.3f}  "
                  f"return/agent/ep {ev[4] / (a.num_agents * a.checkpoints * a.episodes):.1f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
