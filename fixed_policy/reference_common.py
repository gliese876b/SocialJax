"""
Shared pieces of the scripted reference policies (harvest_timeout_reference.py, cleanup_timeout_reference.py).

Observation-limited setting (decisions_log 2026-12-09): a scripted agent reacts only to dynamic objects (apples, dirt,
other agents) inside its own obs_size x obs_size window centred on itself, i.e. the cells its observation shows.
When nothing relevant is in view it follows a fixed rectangular LAP through the map (static map layout and its own
position are known, as a trained agent can learn a fixed map). Per-agent memory (waypoint index, steps in the current
leg, a mode flag) stands in for the LSTM state of the learned agents.
"""
import jax, jax.numpy as jnp

STEP2 = jnp.array([[1, 0], [0, 1], [-1, 0], [0, -1]], jnp.int32)       # same order as the envs' STEP
TURN_LEFT, TURN_RIGHT, MOVE_FORWARD = 0, 1, 2                           # same codes in both envs


def visible(R, C, r, c, half):
    """(R, C) bool: cells inside the (2 half + 1)^2 window centred on (r, c) (the agent's observation window)."""
    rr, cc = jnp.meshgrid(jnp.arange(R), jnp.arange(C), indexing="ij")
    return (jnp.abs(rr - r) <= half) & (jnp.abs(cc - c) <= half)


def cell(m, r, c):
    R, C = m.shape
    inb = (r >= 0) & (r < R) & (c >= 0) & (c < C)
    return inb & m[jnp.clip(r, 0, R - 1), jnp.clip(c, 0, C - 1)]


def steer(tgt, r, c, d, k1, k2, avoid=None):
    """(action, has_target): action towards the nearest cell of mask tgt (Manhattan, random tie-break); `avoid`: route
    around these cells. has_target is False if tgt is empty (the action is then meaningless)."""
    R, C = tgt.shape
    rr, cc = jnp.meshgrid(jnp.arange(R), jnp.arange(C), indexing="ij")
    dist = jnp.where(tgt, jnp.abs(rr - r) + jnp.abs(cc - c) + 0.5 * jax.random.uniform(k1, (R, C)), jnp.inf)
    idx = jnp.argmin(dist)
    dr, dc = idx // C - r, idx % C - c
    row_dir, col_dir = jnp.where(dr > 0, 0, 2), jnp.where(dc > 0, 1, 3)
    row_first = (jnp.abs(dr) > jnp.abs(dc)) | ((jnp.abs(dr) == jnp.abs(dc)) & jax.random.bernoulli(k2))
    want1 = jnp.where(row_first, row_dir, col_dir)
    want2 = jnp.where(row_first, jnp.where(dc != 0, col_dir, (want1 + 1) % 4),
                      jnp.where(dr != 0, row_dir, (want1 + 1) % 4))
    if avoid is not None:
        want1 = jnp.where(cell(avoid, r + STEP2[want1, 0], c + STEP2[want1, 1]), want2, want1)
    nav = jnp.where(want1 == d, MOVE_FORWARD, jnp.where(want1 == (d + 1) % 4, TURN_LEFT, TURN_RIGHT))
    return nav, jnp.isfinite(dist.min())


def lap_update(wps, wp, seg_t, r, c, on_grid):
    """Advance the lap: wp = index of the waypoint the agent is heading to (-1 = not started: nearest waypoint);
    reached (Manhattan <= 1) -> next waypoint. seg_t = steps since the current leg started (reset on advance).
    Frozen agents (off the grid) keep their memory."""
    dist = jnp.abs(wps[:, 0] - r) + jnp.abs(wps[:, 1] - c)
    wp0 = jnp.where(wp < 0, jnp.argmin(dist), wp)
    reached = dist[wp0] <= 1
    new_wp = jnp.where(reached, (wp0 + 1) % len(wps), wp0)
    new_seg = jnp.where(reached | (wp < 0), 0, seg_t + 1)
    return jnp.where(on_grid, new_wp, wp), jnp.where(on_grid, new_seg, seg_t)


def lap_nav(wps, wp, R, C, r, c, d, k1, k2, avoid=None):
    """Action towards the current lap waypoint on an R x C map."""
    tgt = jnp.zeros((R, C), bool).at[wps[wp, 0], wps[wp, 1]].set(True)
    return steer(tgt, r, c, d, k1, k2, avoid)[0]
