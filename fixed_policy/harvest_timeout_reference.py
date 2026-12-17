"""
Scripted reference policies for harvest_timeout, evaluated with the same counters as the IPPO
trainer (algorithms/IPPO/ippo_cnn_lstm_harvest_timeout.py) and written in the same per-agent JSON
layout, so harvest_social_metric.py can place them next to the learned policies.

Policies (all 10 agents in a population follow the same policy). OBSERVATION-LIMITED since 2026-12-09
(decisions_log): an agent targets only apples inside its own centred OBS_SIZE x OBS_SIZE window (what its observation
shows); "endangered" is computed from the apples in view (exact for the apple directly ahead); "nearest apple" means
nearest apple IN VIEW, and with no target in view the agent follows a fixed lap (LAP, rows 2 and 8; shared code in
reference_common.py). Before 2026-12-09 the policies read the true state (nearest apple anywhere) and wandered randomly
when the map had no apple; references generated before that date used that version.
  cooperative  walks to the nearest apple that is NOT endangered (>= 3 apple neighbours), never
               steps onto an endangered apple and never zaps            -> phi_end = phi_zap = 0
  defective    zaps whenever another agent is in its beam, otherwise eats the apple in front of it
               (endangered or not), otherwise walks to the nearest apple -> phi_end, phi_zap ~ 1
  defective_camp_p<P>  as defective, but with NO apple in view it stays around where it is (near the last orchard it
               emptied) instead of walking the lap: each such step it follows the lap with probability P (explore) and
               otherwise waits (turn left / turn right / stay, uniform; turning also sweeps the zap beam). Added
               2026-12-10 (decisions_log): the lap made the defective's P(fwd | no apple ahead) high.
  cooperative_camp_p<P>  as cooperative, with the same rule when NO TARGET (non-endangered apple) is in view: lap step
               with probability P, otherwise wait (turn left / turn right / stay), e.g. next to endangered apples.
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

Mixed populations (--mix A B --counts k ...; decisions_log 2026-12-10): for each k, agents 0..k-1 follow policy A and
agents k..N-1 follow policy B (spawn points are random, so agent indices carry no position). Both policies are computed
for every agent each step and the action (and lap memory) is selected per agent. Output folder OUT/<A><k>_<B><N-k>/,
with population.json (per-agent policy) next to the per-agent JSONs. "_rest" is not supported in mixes.

usage: python fixed_policy/harvest_timeout_reference.py [--out wandb/harvest__default/reference]
           [--policies cooperative defective random] [--seeds 42 52 62 72 82] [--checkpoints 10] [--episodes 5]
"""
import argparse, json, os, re, time

import jax, jax.numpy as jnp, numpy as np

import socialjax
from socialjax.environments.common_harvest.harvest_timeout import (
    Actions, Items, apple_neighbor_counts, ENDANGERED_NEIGHBOR_THRESHOLD)
from reference_common import visible, lap_update, lap_nav, steer as steer_common

ENV_NAME = "harvest_timeout"
from socialjax.environments.common_harvest.harvest_timeout import (   # policy-level conditional counters
    COND_EVENT_KEYS, EVAL_EVENT_KEYS, standing_time_counts)
ALL_COND_KEYS = COND_EVENT_KEYS + EVAL_EVENT_KEYS
STEP2 = jnp.array([[1, 0], [0, 1], [-1, 0], [0, -1]], jnp.int32)       # same order as the env's STEP
LAP = [(2, 2), (2, 24), (8, 24), (8, 2)]   # rows 2 and 8: the centred 11 x 11 view covers rows 0-7 / 3-10 (whole map)


BASE_POLICIES = ("cooperative", "defective", "random", "greedy_nozap", "safe_nav", "greedy_skip_end")
REST_P, REST_FREEZE = 0.02, 25                                             # "_rest" suffix (decisions_log 2026-11-25)
OFF_RESUME_Q = 0.10                                                        # "_off" resume probability for greedy_skip_end
DENSITY_RE = re.compile(r"^density_k(\d+)_q(0(?:\.\d+)?|1(?:\.0+)?)$")
ENDP_RE = re.compile(r"^greedy_end_p(0(?:\.\d+)?|1(?:\.0+)?)$")             # greedy_end_p<P> (decisions_log 2026-12-01)
CAMP_RE = re.compile(r"^(defective|cooperative)_camp_p(0(?:\.\d+)?|1(?:\.0+)?)$")   # <base>_camp_p<P> (decisions_log 2026-12-10)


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
    if base not in BASE_POLICIES and not DENSITY_RE.match(base) and not ENDP_RE.match(base) and not CAMP_RE.match(base):
        raise argparse.ArgumentTypeError(f"unknown policy {kind!r}: one of {BASE_POLICIES} or density_k<K>_q<Q>, optionally + '_rest'")
    return kind


def make_policy(env, kind, eps):
    """Returns act(key, state, mem) -> ((num_agents,) int32 actions, mem), mem = (wait, wp, seg_t). `wait` is the
    per-agent "waiting off the orchard" flag of the _off policies (passed through unchanged by all other policies);
    wp / seg_t are the lap waypoint and steps in the current leg (reference_common.lap_update).
    OBSERVATION-LIMITED (decisions_log 2026-12-09): apples (and whether they are endangered) are taken only from the
    agent's centred OBS_SIZE x OBS_SIZE window; with no target in view the agent follows LAP."""
    kind, off = split_off(kind)
    N, R, C = env.num_agents, env.GRID_SIZE_ROW, env.GRID_SIZE_COL
    m = DENSITY_RE.match(kind)
    density = m is not None
    if density:
        dens_k, dens_q = int(m.group(1)), float(m.group(2))
    mp = ENDP_RE.match(kind)
    end_p = float(mp.group(1)) if mp else None                      # greedy_end_p<P>: eat endangered with prob P
    mc = CAMP_RE.match(kind)
    camp_p = float(mc.group(2)) if mc else None                     # <base>_camp_p<P>: explore with prob P
    camp_base = mc.group(1) if mc else None
    H = env.OBS_SIZE // 2
    L, W = env.zap_beam_length, env.zap_beam_width
    rr, cc = jnp.meshgrid(jnp.arange(R), jnp.arange(C), indexing="ij")
    spawn = jnp.zeros((R, C), bool).at[env.SPAWNS_APPLE[:, 0], env.SPAWNS_APPLE[:, 1]].set(True)   # apple spawn cells
    resume_q = (dens_q if density else OFF_RESUME_Q) if off else 0.0
    wps = jnp.array(LAP, jnp.int32)

    def cell(m, r, c):
        inb = (r >= 0) & (r < R) & (c >= 0) & (c < C)
        return inb & m[jnp.clip(r, 0, R - 1), jnp.clip(c, 0, C - 1)]

    def act(key, state, mem):
        wait, wp, seg_t = mem
        if kind == "random":
            return jax.random.randint(key, (N,), 0, len(Actions)), mem
        grid, locs = state.grid, state.agent_locs.astype(jnp.int32)
        apple_all = grid == Items.apple
        safe_nav = kind in ("cooperative", "safe_nav") or camp_base == "cooperative"   # avoids endangered apples
        on_grid = locs[:, 0] >= 0                                         # frozen agents sit in purgatory
        if density:   # visible apples V: OBS_SIZE x OBS_SIZE window centred on the agent (as the env's visible_apples)
            apple_pad = jnp.pad(apple_all.astype(jnp.int32), H)
            r0, c0 = jnp.clip(locs[:, 0], 0, R - 1), jnp.clip(locs[:, 1], 0, C - 1)
            n_vis = jax.vmap(lambda r, c: jax.lax.dynamic_slice(apple_pad, (r, c), (2 * H + 1, 2 * H + 1)).sum())(r0, c0)

        occupied = jnp.zeros((R, C), bool).at[jnp.where(on_grid, locs[:, 0], R),
                                              jnp.where(on_grid, locs[:, 1], C)].set(True, mode="drop")

        def steer(tgt, r, c, d, k1, k2, k3, wp_i, avoid=None):
            """Towards the nearest cell of tgt (cells in view only); nothing in view: follow the lap. Routes around
            `avoid` and around other agents (avoids head-on gridlock on the lap)."""
            others = occupied & ~((rr == r) & (cc == c))
            avoid = others if avoid is None else avoid | others
            nav, has = steer_common(tgt, r, c, d, k1, k2, avoid)
            return jnp.where(has, nav, lap_nav(wps, wp_i, R, C, r, c, d, k1, k3, avoid))

        def one(i, k, w, wp_i, seg_i):
            r, c, d = locs[i]
            k1, k2, k3, k4, k5, k6 = jax.random.split(k, 6)
            if off:      # extra keys only for _off, so the RNG stream of the other policies is unchanged
                k6, ko1, ko2, ko3, ko4, ko5, ko6 = jax.random.split(k6, 7)
            wp_i, seg_i = lap_update(wps, wp_i, seg_i, r, c, on_grid[i])
            vis = visible(R, C, r, c, H)
            apple = apple_all & vis                                      # apples in view
            # endangered from the apples in view (exact for the apple ahead: its neighbourhood lies inside the view)
            endangered = apple & (apple_neighbor_counts(jnp.where(apple, Items.apple, Items.empty))
                                  < ENDANGERED_NEIGHBOR_THRESHOLD)
            target = apple & ~endangered if safe_nav else apple
            nav = steer(target, r, c, d, k1, k2, k3, wp_i, endangered if safe_nav else None)   # safe_nav: route around endangered
            if camp_p is not None:   # no target in view: lap step with prob camp_p, else wait (k6 unused by both bases)
                kc1, kc2 = jax.random.split(k6)
                wait_a = jax.random.choice(kc2, jnp.array([Actions.turn_left, Actions.turn_right, Actions.stay]))
                nav = jnp.where(jnp.any(target) | (jax.random.uniform(kc1) < camp_p), nav, wait_a)

            ahead_r, ahead_c = r + STEP2[d, 0], c + STEP2[d, 1]
            ahead_endangered = cell(endangered, ahead_r, ahead_c)
            if kind == "defective" or camp_base == "defective":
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
                go = steer((grid == Items.empty) & ~spawn & vis, r, c, d, ko2, ko3, ko4, wp_i, apple)   # nearest free non-spawn cell in view
                go = jnp.where((go == Actions.move_forward) & ahead_apple,                  # never eat on the way
                               jnp.where(jax.random.bernoulli(ko5), Actions.turn_left, Actions.turn_right), go)
                a = jnp.where(w, jnp.where(here_spawn, go, Actions.stay), a)
                rand = jnp.where(w & ahead_apple, jax.random.choice(ko6, jnp.array([0, 1, 3])), rand)
            return jnp.where(jax.random.uniform(k5) < eps, rand, a).astype(jnp.int32), w, wp_i, seg_i

        acts, wait, wp, seg_t = jax.vmap(one)(jnp.arange(N), jax.random.split(key, N), wait, wp, seg_t)
        return acts, (wait, wp, seg_t)

    return act


def make_mixed_policy(env, kinds, eps):
    """Per-agent policies: kinds[i] is agent i's policy. Every distinct policy is computed for all agents with the same
    key, then actions and memory are selected per agent (jittable)."""
    uniq = sorted(set(kinds))
    acts = [make_policy(env, k, eps) for k in uniq]
    sel = jnp.array([uniq.index(k) for k in kinds], jnp.int32)

    def act(key, state, mem):
        outs = [f(key, state, mem) for f in acts]
        a = jnp.stack([o[0] for o in outs])[sel, jnp.arange(len(kinds))]
        new_mem = tuple(jnp.stack([o[1][j] for o in outs])[sel, jnp.arange(len(kinds))] for j in range(len(mem)))
        return a, new_mem

    return act


def default_mem(N):
    """Initial memory of the scripted policies: (wait, lap waypoint, steps in the current leg)."""
    return (jnp.zeros((N,), bool), jnp.full((N,), -1, jnp.int32), jnp.zeros((N,), jnp.int32))


def make_runner(env, act, n_episodes, T, rest_p=0.0, mem0=None, pass_obs=False):
    """Returns a jitted run(key) mirroring run_single_episode of the IPPO trainer (same done-flag masking).
    rest_p > 0: before each step, every unfrozen agent is frozen for REST_FREEZE steps with probability rest_p.
    mem0 / pass_obs (for populations with learned agents, fixed_policy/harvest_mixed_learned.py): mem0 replaces the
    initial memory default_mem(N); with pass_obs the policy is called as act(key, state, mem, obs, aux) with the stacked
    observations (N, H, W, C) and the returned function is run(key, aux) (aux, e.g. network parameters, is a traced
    argument, so changing it does not recompile). Defaults leave the scripted runs unchanged."""
    N, A = env.num_agents, len(Actions)

    def episode(key, aux):
        key, k = jax.random.split(key)
        obs, state = env.reset(k)
        z = jnp.zeros(N)
        carry0 = (state, z, z, z, z, 0.0, jnp.zeros((N, A)), z, jnp.zeros((N, 5 + len(ALL_COND_KEYS))), key,
                  jnp.full((N,), 1e-7), default_mem(N) if mem0 is None else mem0,
                  jnp.stack([obs[a] for a in env.agents]) if pass_obs else 0)

        def step(carry, t):
            state, ret, pos_sum, pos_cnt, frz, steps, acts, apples, ev, key, trace, mem, obs = carry
            key, ka, ks = jax.random.split(key, 3)
            actions, mem = act(ka, state, mem, obs, aux) if pass_obs else act(ka, state, mem)
            if rest_p > 0:          # extra key only here, so the RNG stream of the other policies is unchanged
                key, kr = jax.random.split(key)
                rest = (jax.random.uniform(kr, state.freeze.shape) < rest_p) & (state.freeze == 0)
                state = state.replace(freeze=jnp.where(rest, REST_FREEZE, state.freeze).astype(state.freeze.dtype))
            obs_d, state, _, done, info = env.step(ks, state, [actions[i] for i in range(N)])
            obs = jnp.stack([obs_d[a] for a in env.agents]) if pass_obs else 0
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
                    steps + live, acts, apples + info["apples_collected"] * live, ev, key, trace, mem, obs), None

        (_, ret, pos_sum, pos_cnt, frz, _, acts, apples, ev, _, _, _, _), _ = jax.lax.scan(step, carry0, jnp.arange(T))
        return dict(returns=ret, sustainability=jnp.where(pos_cnt > 0, pos_sum / pos_cnt, 0.0), frozen_steps=frz,
                    actions=acts / (T - frz[:, None] + 1e-8), apples=apples, events=ev)

    if pass_obs:
        return jax.jit(lambda key, aux: jax.vmap(lambda k: episode(k, aux))(jax.random.split(key, n_episodes)))
    return jax.jit(lambda key: jax.vmap(lambda k: episode(k, None))(jax.random.split(key, n_episodes)))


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
    ap.add_argument("--mix", nargs=2, type=check_policy, metavar=("A", "B"),
                    help="mixed populations: k agents of A, the rest B (replaces --policies)")
    ap.add_argument("--counts", nargs="+", type=int, help="with --mix: numbers k of A agents (0..num_agents)")
    a = ap.parse_args()

    env = socialjax.make(ENV_NAME, num_agents=a.num_agents, num_inner_steps=a.T, shared_rewards=False, cnn=True, jit=True)
    if a.mix:
        A_, B_ = a.mix
        assert a.counts and all(0 <= k <= a.num_agents for k in a.counts), "--mix needs --counts in 0..num_agents"
        assert not (A_.endswith("_rest") or B_.endswith("_rest")), "_rest is not supported in mixes"
        jobs = [(f"{A_}{k}_{B_}{a.num_agents - k}", [A_] * k + [B_] * (a.num_agents - k)) for k in a.counts]
    else:
        jobs = [(pol, None) for pol in a.policies]
    for pol, kinds in jobs:
        if kinds is None:
            base, rest_p = split_rest(pol)
            run = make_runner(env, make_policy(env, base, a.eps), a.episodes, a.T, rest_p)   # compiled once per policy
        else:
            run = make_runner(env, make_mixed_policy(env, kinds, a.eps), a.episodes, a.T)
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
            if kinds is not None:
                with open(os.path.join(d, "population.json"), "w") as f:
                    json.dump({"policies": kinds, "eps": a.eps}, f)
            ev = np.array([[per_agent[i][f"step_{c}"][k] for c in range(a.checkpoints) for i in range(a.num_agents)]
                           for k in ("endangered_apples_collected", "endangered_opportunities", "zap_successes",
                                     "zap_opportunities", "return")]).sum(axis=(1, 2))
            print(f"{pol:24s} seed {seed}: phi_end {ev[0] / max(ev[1], 1):.3f}  phi_zap {ev[2] / max(ev[3], 1):.3f}  "
                  f"return/agent/ep {ev[4] / (a.num_agents * a.checkpoints * a.episodes):.1f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
