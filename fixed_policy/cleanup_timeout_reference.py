"""
Scripted reference policies for cleanup_timeout, evaluated with the same counters as the IPPO trainer
(algorithms/IPPO/ippo_cnn_lstm_cleanup_timeout.py) and written in the same per-agent JSON layout, so the analysis can
place them next to the learned policies. Modelled on fixed_policy/harvest_timeout_reference.py.

Policies (all agents in a population follow the same policy). OBSERVATION-LIMITED (decisions_log 2026-12-09): an
agent reacts only to apples, dirt and agents inside its own centred obs_size x obs_size window (what its observation
shows); with nothing relevant in view it follows a fixed rectangular lap (LAPS; static map layout). Memory: lap
waypoint and steps in the current leg (reference_common.py). Actions: turn_left, turn_right, move_forward, stay,
zap_forward, zap_clean.
  altruistic            cleans and never eats: fires the cleaning beam whenever a dirty cell is in it, otherwise walks
                        to the nearest dirty cell in view, otherwise laps the dirt field (rows 1 and 3); never steps
                        onto an apple (turns instead); never zaps.
  rational_cooperative  cleans and comes back to collect; never zaps. One big lap: row 2 through the dirt field
                        (cleaning leg) -> down column 26 -> row 16 through the orchard (harvesting leg) -> up column 1.
                        Always: eats an apple directly ahead, fires the cleaning beam when dirt is in it. On the
                        cleaning leg it also walks to dirt in view for the first --budget-clean steps of the leg; on the
                        harvesting leg to apples in view for the first --budget-harvest steps; then it continues the lap.
  defective             zaps whenever another agent is in its zap beam, otherwise eats the apple directly ahead,
                        otherwise walks to the nearest apple in view, otherwise laps land and orchard (rows 8 and 16).
                        Never cleans.
  random                uniform over the 6 actions (no intent; a chance-level reference).
With probability --eps a scripted agent takes a random action from its allowed set (breaks deadlocks); this never
makes a cooperative agent zap, the altruist eat, or the defective agent clean.

Output: OUT/<policy>/seed_<s>/files/evaluation/cleanup_timeout_ippo_agent_<i>_seed_<s>.json with --checkpoints
pseudo-checkpoints of --episodes episodes each (marl-eval layout, step_<c> with step_count = c).

usage: python fixed_policy/cleanup_timeout_reference.py [--out wandb/cleanup__default/reference]
           [--policies altruistic rational_cooperative defective random] [--seeds 42 52 62 72 82]
           [--checkpoints 10] [--episodes 5]
"""
import argparse, json, os, time

import jax, jax.numpy as jnp, numpy as np

import socialjax
from socialjax.environments.cleanup.cleanup_timeout import Actions, Items, COND_EVENT_KEYS, GLOBAL_STEP_KEYS
from reference_common import STEP2, visible, cell, steer, lap_update, lap_nav

ENV_NAME = "cleanup_timeout"
ZAP_KEYS = ("zap_hits", "zap_opportunities", "zap_successes")          # as the trainer
ALL_COND_KEYS = ZAP_KEYS + COND_EVENT_KEYS
POLICIES = ("altruistic", "rational_cooperative", "defective", "random")
# Laps (row, col) on the default map: dirt can only appear in rows 0-5 (H/F cells), the orchard is rows 14-18.
LAPS = {
    "altruistic": [(1, 1), (1, 26), (3, 26), (3, 1)],               # dirt field: beam covers rows 0-2 / 2-4
    "rational_cooperative": [(2, 1), (2, 26), (16, 26), (16, 1)],   # dirt field -> down -> orchard -> up
    "defective": [(8, 1), (8, 26), (16, 26), (16, 1)],              # land and orchard
}
CLEAN_LEGS = {"rational_cooperative": (1,)}      # heading to waypoint 1 = walking row 2 (cleaning leg)
HARVEST_LEGS = {"rational_cooperative": (3,)}    # heading to waypoint 3 = walking row 16 (harvesting leg)


def make_policy(env, kind, eps, budget_clean, budget_harvest):
    """Returns act(key, state, mem) -> ((N,) int32 actions, mem). mem = (wp, seg_t): per-agent lap waypoint index and
    steps spent in the current lap leg (the scripted stand-in for the LSTM memory)."""
    N, R, C = env.num_agents, env.GRID_SIZE_ROW, env.GRID_SIZE_COL
    L, W = env.zap_beam_length, env.zap_beam_width
    half = env.OBS_SIZE // 2
    rr, cc = jnp.meshgrid(jnp.arange(R), jnp.arange(C), indexing="ij")
    # beam cells (env geometry, used for both beams): rows 1..L-1 are 2W+1 wide, row L is the centre cell
    offs = [(f, s) for f in range(1, L + 1) for s in ([0] if f == L else range(-W, W + 1))]
    B_FWD = jnp.array([o[0] for o in offs], jnp.int32)
    B_SIDE = jnp.array([o[1] for o in offs], jnp.int32)
    wps = jnp.array(LAPS[kind] if kind in LAPS else LAPS["defective"], jnp.int32)
    clean_leg = jnp.array(CLEAN_LEGS.get(kind, ()), jnp.int32)          # waypoint indices that END a cleaning leg
    harvest_leg = jnp.array(HARVEST_LEGS.get(kind, ()), jnp.int32)      # ... a harvesting leg

    def in_beam_mask(m, r, c, d):
        """True if any beam cell of an agent at (r, c) facing d is in mask m (the map has no inner walls)."""
        br = r + B_FWD * STEP2[d, 0] + B_SIDE * STEP2[(d + 1) % 4, 0]
        bc = c + B_FWD * STEP2[d, 1] + B_SIDE * STEP2[(d + 1) % 4, 1]
        return jnp.any(cell(m, br, bc))

    def act(key, state, mem):
        if kind == "random":
            return jax.random.randint(key, (N,), 0, len(Actions)), mem
        wp, seg_t = mem
        locs = state.agent_locs.astype(jnp.int32)
        on_grid = state.freeze == 0                                     # frozen agents sit in purgatory
        apple = jnp.zeros((R, C), bool).at[env.POTENTIAL_APPLE[:, 0], env.POTENTIAL_APPLE[:, 1]].set(state.apples)
        is_dirt = state.potential_dirt_and_dirt_label == Items.dirt
        dirt = jnp.zeros((R, C), bool).at[env.DIRT_LOCS[:, 0], env.DIRT_LOCS[:, 1]].set(is_dirt)
        occupied = jnp.zeros((R, C), bool).at[jnp.where(on_grid, locs[:, 0], R),
                                              jnp.where(on_grid, locs[:, 1], C)].set(True, mode="drop")

        def one(i, k, wp_i, seg_i):
            r, c, d = locs[i]
            k1, k2, k3, k4, k5, k6 = jax.random.split(k, 6)
            wp_i, seg_i = lap_update(wps, wp_i, seg_i, r, c, on_grid[i])
            vis = visible(R, C, r, c, half)
            me = (rr == r) & (cc == c)
            apple_v, dirt_v = apple & vis, dirt & vis & ~me            # own cell is not reachable by the beam
            ahead_r, ahead_c = r + STEP2[d, 0], c + STEP2[d, 1]
            apple_ahead = cell(apple, ahead_r, ahead_c)
            dirt_in_beam = in_beam_mask(dirt, r, c, d)
            # route around other agents (avoids head-on gridlock on the laps); the altruist also around apples
            others = occupied & ~me
            avoid = others | apple if kind == "altruistic" else others
            lap = lap_nav(wps, wp_i, R, C, r, c, d, k1, k2, avoid=avoid)
            to_apple, see_apple = steer(apple_v, r, c, d, k1, k2, avoid=others)
            if kind == "defective":
                agent_in_beam = in_beam_mask(others, r, c, d)
                a = jnp.where(agent_in_beam, Actions.zap_forward,
                              jnp.where(apple_ahead, Actions.move_forward, jnp.where(see_apple, to_apple, lap)))
                rand = jax.random.randint(k4, (), 0, 4)                 # turns, forward, stay (no zap, no clean)
            elif kind == "altruistic":
                to_dirt, see_dirt = steer(dirt_v, r, c, d, k1, k2, avoid=avoid)
                nav = jnp.where(see_dirt, to_dirt, lap)
                nav = jnp.where((nav == Actions.move_forward) & apple_ahead,
                                jnp.where(jax.random.bernoulli(k3), Actions.turn_left, Actions.turn_right), nav)
                a = jnp.where(dirt_in_beam, Actions.zap_clean, nav)
                allowed = jnp.array([Actions.turn_left, Actions.turn_right, Actions.move_forward, Actions.stay,
                                     Actions.zap_clean])
                p = jnp.where(apple_ahead, jnp.array([1., 1, 0, 1, 1]), jnp.ones(5))   # never forward onto an apple
                rand = jax.random.choice(k4, allowed, p=p / p.sum())
            else:   # rational_cooperative: one big lap, cleaning leg (row 2) and harvesting leg (row 16)
                to_dirt, see_dirt = steer(dirt_v, r, c, d, k1, k2, avoid=avoid)
                on_clean_leg = jnp.any(clean_leg == wp_i)
                on_harvest_leg = jnp.any(harvest_leg == wp_i)
                detour_dirt = on_clean_leg & see_dirt & (seg_i < budget_clean)
                detour_apple = on_harvest_leg & see_apple & (seg_i < budget_harvest)
                a = jnp.where(apple_ahead, Actions.move_forward,
                              jnp.where(dirt_in_beam, Actions.zap_clean,
                                        jnp.where(detour_dirt, to_dirt, jnp.where(detour_apple, to_apple, lap))))
                allowed = jnp.array([Actions.turn_left, Actions.turn_right, Actions.move_forward, Actions.stay,
                                     Actions.zap_clean])
                rand = jax.random.choice(k4, allowed)
            return jnp.where(jax.random.uniform(k5) < eps, rand, a).astype(jnp.int32), wp_i, seg_i

        acts, wp, seg_t = jax.vmap(one)(jnp.arange(N), jax.random.split(key, N), wp, seg_t)
        return acts, (wp, seg_t)

    return act


def make_runner(env, act, n_episodes, T):
    """Jitted run(key) mirroring run_single_episode of the cleanup trainer (same done-flag masking)."""
    N, A, K, G = env.num_agents, len(Actions), len(ALL_COND_KEYS), len(GLOBAL_STEP_KEYS)

    def episode(key):
        key, k = jax.random.split(key)
        _, state = env.reset(k)
        z = jnp.zeros(N)
        mem0 = (jnp.full((N,), -1, jnp.int32), jnp.zeros((N,), jnp.int32))     # lap waypoint, steps in leg
        carry0 = (state, z, z, z, z, 0.0, jnp.zeros((N, A)), z, jnp.zeros((N, K)), jnp.zeros((N, G)), key, mem0)

        def step(carry, t):
            state, ret, pos_sum, pos_cnt, frz, steps, acts, apples, ev, gl, key, mem = carry
            key, ka, ks = jax.random.split(key, 3)
            actions, mem = act(ka, state, mem)
            _, state, _, done, info = env.step(ks, state, [actions[i] for i in range(N)])
            live = 1 - done["__all__"].astype(jnp.float32)
            r = info["original_rewards"].astype(jnp.float32)
            pos = (r > 0).astype(jnp.float32)
            frozen = (info["agent_freeze"].squeeze() > 0).astype(jnp.float32)
            acts = acts + jax.nn.one_hot(info["actions_taken"], A) * live * (1 - frozen[:, None])
            ev = ev + jnp.stack([info[k] for k in ALL_COND_KEYS], -1) * live
            gl = gl + jnp.stack([info[k].astype(jnp.float32) for k in GLOBAL_STEP_KEYS], -1) * live
            return (state, ret + r * live, pos_sum + t * pos * live, pos_cnt + pos * live, frz + frozen * live,
                    steps + live, acts, apples + info["apples_collected"] * live, ev, gl, key, mem), None

        (_, ret, pos_sum, pos_cnt, frz, steps, acts, apples, ev, gl, _, _), _ = jax.lax.scan(step, carry0,
                                                                                              jnp.arange(T))
        return dict(returns=ret, sustainability=jnp.where(pos_cnt > 0, pos_sum / pos_cnt, 0.0), frozen_steps=frz,
                    actions=acts / (T - frz[:, None] + 1e-8), apples=apples, events=ev,
                    globals_mean=gl / jnp.maximum(steps, 1.0))

    return jax.jit(lambda key: jax.vmap(episode)(jax.random.split(key, n_episodes)))


def agent_metrics(res, i):
    ev = res["events"][:, i]
    m = {"return": res["returns"][:, i], "apples_collected": res["apples"][:, i],
         "frozen_steps": res["frozen_steps"][:, i], "sustainability": res["sustainability"][:, i],
         "original_rewards": res["returns"][:, i], "shaped_rewards": res["returns"][:, i]}
    m.update({k: ev[:, j] for j, k in enumerate(ALL_COND_KEYS)})
    m.update({f"{k}_mean": res["globals_mean"][:, i, j] for j, k in enumerate(GLOBAL_STEP_KEYS)})
    m.update({f"action_{a}_count": res["actions"][:, i, a] for a in range(res["actions"].shape[-1])})
    return {k: np.asarray(v, float).tolist() for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="wandb/cleanup__default/reference")
    ap.add_argument("--policies", nargs="+", default=list(POLICIES), choices=POLICIES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82])
    ap.add_argument("--checkpoints", type=int, default=10, help="pseudo-checkpoints per seed")
    ap.add_argument("--episodes", type=int, default=5, help="episodes per pseudo-checkpoint")
    ap.add_argument("--eps", type=float, default=0.05, help="exploration rate of the scripted policies")
    ap.add_argument("--budget-clean", type=int, default=100,
                    help="rational_cooperative: steps per cleaning leg in which it detours to dirt in view")
    ap.add_argument("--budget-harvest", type=int, default=100,
                    help="rational_cooperative: steps per harvesting leg in which it detours to apples in view")
    ap.add_argument("--num-agents", type=int, default=10)
    ap.add_argument("--T", type=int, default=1000, help="num_inner_steps")
    a = ap.parse_args()

    env = socialjax.make(ENV_NAME, num_agents=a.num_agents, num_inner_steps=a.T, shared_rewards=False, cnn=True, jit=True)
    for pol in a.policies:
        run = make_runner(env, make_policy(env, pol, a.eps, a.budget_clean, a.budget_harvest), a.episodes, a.T)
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
            tot = lambda k: sum(sum(per_agent[i][f"step_{c}"][k]) for c in range(a.checkpoints)
                                for i in range(a.num_agents))
            mean = lambda k: tot(k) / (a.num_agents * a.checkpoints * a.episodes)
            print(f"{pol:22s} seed {seed}: return/agent/ep {mean('return'):6.1f}  cleans {mean('cleans'):6.1f}  "
                  f"dirt_cleaned {mean('dirt_cleaned'):6.1f}  zap_hits {mean('zap_hits'):5.1f}  "
                  f"dirt_fraction {mean('dirt_fraction_mean'):.3f}  apples_on_map {mean('apple_count_mean'):5.1f}  "
                  f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
