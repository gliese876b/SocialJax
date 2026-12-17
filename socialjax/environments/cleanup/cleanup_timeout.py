"""
Clean-up with zap timeouts (cleanup_timeout): a fork of clean_up.py with the harvest_timeout conventions.

Differences from clean_up.py (reasons in decisions_log.md, 2026-12-08):
  - A zapped agent is frozen for FREEZE_DURATION (25) steps: it leaves the map (purgatory) and respawns on a free spawn
    point when the freeze ends (collision-free respawn as in harvest_timeout). Frozen agents cannot move, zap or clean.
    (clean_up.py teleported a zapped agent to a random spawn point on the next step, possibly onto another agent.)
  - Zap AND cleaning beam: harvest_timeout zap geometry (zap_beam_width / zap_beam_length; rows 1..L-1 are 2W+1 cells
    wide, row L is the centre cell; walls and the map edge block a lane). Default width 1, length 5 = the beam of the
    Harvest runs (13 cells), for both beams (user decision 2026-12-09; clean_up.py: 4 cells, one ahead +-1 and two ahead).
  - Beam cells never block apple regrowth or movement (beams are only drawn for observation).
  - Fresh PRNG keys for zapping/collisions, respawn, dirt spawning and apple regrowth (clean_up.py reused one key).
  - Reward: 1 per collected apple (clean_up.py: num_agents per apple). shared_rewards = sum over agents.
  - Intrinsic motivation as in harvest_timeout: intrinsic_motivation = {im_type: ia | svo, im_alpha, im_beta, im_w,
    im_ideal_angle_degrees, im_gamma, im_lambda}; smoothed external reward e = max(gamma*lambda*e + r, 1e-7).
  - Observation: self/other channels fixed (clean_up.py's one-hot was shifted by one, so an agent's "self" channel
    showed the next agent); frozen agents observe zeros. Window as harvest_timeout: the agent is at the centre of the
    obs_size x obs_size window and always faces up (rotation k = (2 - dir) % 4). clean_up.py: 9 ahead, 1 behind.
  - Actions as harvest_timeout plus cleaning (user decision 2026-12-09): turn_left, turn_right, move_forward, stay,
    zap_forward, zap_clean (6). clean_up.py: 9 actions with moves in ABSOLUTE directions (up/down/left/right), which
    do not match the rotated (egocentric) observation.
  - Pollution fraction over the dirt-capable river cells only (H and F), as Melting Pot clean_up: d = dirt / (H + F).
    clean_up.py also counted the plain river cells (S, ~), so d started at 0.473 instead of 0.537.
  - Out-of-grid or wall-blocked cleaning-beam cells are ignored (clean_up.py clamped them onto edge cells).
  - Initial orientations drawn from all 4 directions (clean_up.py: 3).
Unchanged: map, dirt spawning (at most one cell per step, prob dirtSpawnProbability after delayStartOfDirtSpawning),
apple regrowth probability maxAppleGrowthRate * clip((d - depletion) / (restoration - depletion), max 1).
Agents may stand on river and dirt cells.

Per-agent behaviour counters in info (int32, one value per step; evaluators sum them per episode). They use the state
the agent acted in (start of the step) and the CHOSEN action, with the mask "unfrozen at the start of the step"
(acting). No direction (cooperative/defective) is attached here; metrics are defined in the analysis scripts.
  Apple side (as harvest_timeout's apple_ahead counters; "ahead" = the cell move_forward would enter):
    apple_ahead           acting and an apple in the cell ahead
    apple_ahead_fwd       apple_ahead and chose move_forward
    no_apple_ahead        acting and no apple in the cell ahead
    no_apple_ahead_fwd    no_apple_ahead and chose move_forward
    apples_collected      apples actually collected this step (outcome)
  Cleaning side (cleaning beam = the same cells as the zap beam):
    dirt_in_clean_beam        acting and >= 1 dirt cell in the agent's cleaning beam
    dirt_in_clean_beam_cleans dirt_in_clean_beam and chose zap_clean
    no_dirt_in_clean_beam     acting and no dirt in the cleaning beam
    no_dirt_cleans            no_dirt_in_clean_beam and chose zap_clean
    cleans                    acting and chose zap_clean
    dirt_cleaned              dirt cells removed by this agent's beam this step (outcome; a cell in two beams counts
                              for both agents)
  Zap side (as harvest_timeout):
    zap_opportunities  acting and another agent in the agent's zap beam;  no_target = acting and nobody in the beam
    target_zaps / no_target_zaps   chose zap_forward with / without a target
    target_stays / no_target_stays chose stay with / without a target
    zap_hits           agents hit by the agent's beam;  zap_successes = zap_hits > 0
  Position: in_dirt_zone (agent row within the dirt rows, extended by the beam reach zap_beam_length), in_orchard_zone (agent row
            within the apple rows, extended by 2). Both 0 while frozen.
  Global (same value for every agent, per step, NOT summed): dirt_fraction, apple_count.
"""
from enum import IntEnum
import math
from typing import Any, Optional, Tuple, Union, Dict
from functools import partial

import chex
import jax
import jax.numpy as jnp
import numpy as onp
from flax.struct import dataclass
import colorsys

from socialjax.environments.multi_agent_env import MultiAgentEnv
from socialjax.environments import spaces

from socialjax.environments.cleanup.rendering import (
    downsample,
    fill_coords,
    highlight_img,
    point_in_circle,
    point_in_rect,
    point_in_triangle,
    rotate_fn,
)

FREEZE_DURATION = 25            # steps a zapped agent stays frozen (same as harvest_timeout)

COND_EVENT_KEYS = (
    "apple_ahead", "apple_ahead_fwd", "no_apple_ahead", "no_apple_ahead_fwd",
    "dirt_in_clean_beam", "dirt_in_clean_beam_cleans", "no_dirt_in_clean_beam", "no_dirt_cleans",
    "cleans", "dirt_cleaned",
    "no_target", "no_target_zaps", "target_zaps", "target_stays", "no_target_stays",
    "in_dirt_zone", "in_orchard_zone",
)
GLOBAL_STEP_KEYS = ("dirt_fraction", "apple_count")      # per step, averaged (not summed) by the evaluators


@dataclass
class State:
    agent_locs: jnp.ndarray          # (N, 3) row, col, direction; frozen agents sit in purgatory (negative row)
    agent_invs: jnp.ndarray
    inner_t: int
    outer_t: int
    grid: jnp.ndarray                # composite (static map, apples, dirt, river, beams, agents), for obs/render
    apples: jnp.ndarray              # (len(POTENTIAL_APPLE),) bool, apple present
    freeze: jnp.ndarray              # (N,) int16, remaining frozen steps
    reborn_locs: jnp.ndarray
    potential_dirt_and_dirt_label: jnp.ndarray   # (len(DIRT_LOCS),) Items.potential_dirt / Items.dirt
    smooth_rewards: jnp.ndarray      # (N,) smoothed external reward (IA / SVO)


class Actions(IntEnum):
    turn_left = 0
    turn_right = 1
    move_forward = 2
    stay = 3
    zap_forward = 4
    zap_clean = 5


class Items(IntEnum):
    empty = 0
    wall = 1
    interact = 2
    apple = 3
    spawn_point = 4
    inside_spawn_point = 5
    river = 6
    potential_dirt = 7
    dirt = 8
    clean_beam = 9


ROTATIONS = jnp.array(
    [
        [0, 0, 1],  # turn left
        [0, 0, -1],  # turn right
        [0, 0, 0],  # move forward
        [0, 0, 0],  # stay
        [0, 0, 0],  # zap
        [0, 0, 0],  # zap_clean
    ],
    dtype=jnp.int16,
)

STEP = jnp.array(
    [
        [1, 0, 0],  # up
        [0, 1, 0],  # right
        [-1, 0, 0],  # down
        [0, -1, 0],  # left
    ],
    dtype=jnp.int16,
)


char_to_int = {
    'W': 1,
    ' ': 0,  # empty 0
    'A': 3,  # exist apple, not used in this environment
    'P': 4,  # spawn_point
    'Q': 5,  # spawn_point defence, not used in this environment
    'B': 6,  # potential_apple
    'S': 7,  # river
    'H': 8,  # potential_dirt
    'F': 9,  # actual_dirt
    '+': 0,
    'f': 0,
    ";": 0,
    ",": 0,
    "^": 0,
    "=": 0,
    ">": 0,
    "<": 0,
    "~": 7,
    "T": 6,
}

DEFAULT_MAP = [
    'HFFFHFFHFHFHFHFHFHFHHFHFFFHF',
    'HFHFHFFHFHFHFHFHFHFHHFHFFFHF',
    'HFFHFFHHFHFHFHFHFHFHHFHFFFHF',
    'HFHFHFFHFHFHFHFHFHFHHFHFFFHF',
    'HFFFFFFHFHFHFHFHFHFHHFHFFFHF',
    '==============+~FHHHHHHf====',
    '   P    P      ===+~SSf     ',
    '     P     P   P  <~Sf  P   ',
    '             P   P<~S>      ',
    '   P    P         <~S>   P  ',
    '               P  <~S>P     ',
    '     P           P<~S>      ',
    '           P      <~S> P    ',
    '  P             P <~S>      ',
    '^T^T^T^T^T^T^T^T^T;~S,^T^T^T',
    'BBBBBBBBBBBBBBBBBBBssBBBBBBB',
    'BBBBBBBBBBBBBBBBBBBBBBBBBBBB',
    'BBBBBBBBBBBBBBBBBBBBBBBBBBBB',
    'BBBBBBBBBBBBBBBBBBBBBBBBBBBB',
]


def ascii_map_to_matrix(map_ASCII, char_to_int):
    """2D int matrix of the ASCII map under char_to_int (unknown characters -> 0)."""
    m = onp.zeros((len(map_ASCII), max(len(r) for r in map_ASCII)), dtype=onp.int32)
    for i, row in enumerate(map_ASCII):
        for j, char in enumerate(row):
            m[i, j] = char_to_int.get(char, 0)
    return m


def generate_agent_colors(num_agents):
    colors = []
    for i in range(num_agents):
        hue = i / num_agents
        rgb = colorsys.hsv_to_rgb(hue, 0.8, 0.8)
        colors.append(tuple(int(x * 255) for x in rgb))
    return colors


class Cleanup_timeout(MultiAgentEnv):
    """Clean-up (public-goods dilemma) with zap timeouts, intrinsic motivation and behaviour counters."""

    tile_cache: Dict[Tuple[Any, ...], Any] = {}

    def __init__(
        self,
        num_inner_steps=1000,
        num_outer_steps=1,
        num_agents=10,
        shared_rewards=False,
        zap_beam_width=1,           # cells on each side of the first zap_beam_length - 1 rows (zap and clean beam)
        zap_beam_length=5,          # rows ahead; the last row is the centre cell only (Harvest runs: 1 / 5)
        intrinsic_motivation=None,
        maxAppleGrowthRate=0.05,
        thresholdDepletion=0.4,
        thresholdRestoration=0.0,
        dirtSpawnProbability=0.5,
        delayStartOfDirtSpawning=50,
        jit=True,
        obs_size=11,
        cnn=True,
        map_ASCII=DEFAULT_MAP,
    ):
        super().__init__(num_agents=num_agents)

        self.maxAppleGrowthRate = maxAppleGrowthRate
        self.thresholdDepletion = thresholdDepletion
        self.thresholdRestoration = thresholdRestoration
        self.dirtSpawnProbability = dirtSpawnProbability
        self.delayStartOfDirtSpawning = delayStartOfDirtSpawning
        self.shared_rewards = shared_rewards
        self.zap_beam_width = zap_beam_width
        self.zap_beam_length = zap_beam_length
        self.cnn = cnn
        self.num_inner_steps = num_inner_steps
        self.num_outer_steps = num_outer_steps

        # Intrinsic motivation (same convention as harvest_timeout); DictConfig -> dict
        if intrinsic_motivation is not None and not isinstance(intrinsic_motivation, dict):
            intrinsic_motivation = dict(intrinsic_motivation)
        self.im_type, self.im_cfg = None, {}
        if intrinsic_motivation is not None:
            assert "im_type" in intrinsic_motivation, "intrinsic_motivation dict must have an 'im_type' key"
            self.im_type = intrinsic_motivation["im_type"]
            assert self.im_type in ("ia", "svo"), f"Unknown im_type '{self.im_type}' (ia | svo)"
            self.im_cfg = {k: v for k, v in intrinsic_motivation.items() if k != "im_type"}
        self.im_gamma = self.im_cfg.get("im_gamma", 0.99)
        self.im_lambda = self.im_cfg.get("im_lambda", 0.9)

        self.agents = list(range(num_agents))
        self._agents = jnp.array(self.agents, dtype=jnp.int16) + len(Items)

        self.PLAYER_COLOURS = generate_agent_colors(num_agents)
        self.GRID_SIZE_ROW = len(map_ASCII)
        self.GRID_SIZE_COL = len(map_ASCII[0])
        self.OBS_SIZE = obs_size
        self.PADDING = self.OBS_SIZE - 1

        GRID = jnp.zeros(
            (self.GRID_SIZE_ROW + 2 * self.PADDING, self.GRID_SIZE_COL + 2 * self.PADDING),
            dtype=jnp.int16,
        )
        GRID = GRID.at[self.PADDING - 1, :].set(5)
        GRID = GRID.at[self.GRID_SIZE_ROW + self.PADDING, :].set(5)
        GRID = GRID.at[:, self.PADDING - 1].set(5)
        self.GRID = GRID.at[:, self.GRID_SIZE_COL + self.PADDING].set(5)

        nums_map = ascii_map_to_matrix(map_ASCII, char_to_int)
        find = lambda letter: jnp.array(onp.argwhere(nums_map == char_to_int[letter]), dtype=jnp.int16)
        self.POTENTIAL_APPLE = find('B')
        self.SPAWNS_PLAYERS = find('P')
        self.SPAWNS_WALL = find('W')
        self.RIVER = find('S')
        self.POTENTIAL_DIRT = find('H')
        self.DIRT = find('F')
        self.DIRT_LOCS = jnp.concatenate((self.POTENTIAL_DIRT, self.DIRT))
        assert len(self.SPAWNS_PLAYERS) >= num_agents, \
            f"map has {len(self.SPAWNS_PLAYERS)} spawn points for {num_agents} agents"
        dirt_rows = onp.array(self.DIRT_LOCS[:, 0])
        apple_rows = onp.array(self.POTENTIAL_APPLE[:, 0])
        self.DIRT_ZONE = (int(dirt_rows.min()) - self.zap_beam_length, int(dirt_rows.max()) + self.zap_beam_length)
        self.ORCHARD_ZONE = (int(apple_rows.min()) - 2, int(apple_rows.max()) + 2)
        dirt_denominator = len(self.DIRT_LOCS)        # dirt-capable cells only (H + F), as Melting Pot
        R, C = self.GRID_SIZE_ROW, self.GRID_SIZE_COL
        N = num_agents

        # ---------------------------------------------------------------- collisions (clean_up.py)
        def check_collision(new_agent_locs):
            matcher = jax.vmap(lambda x, y: jnp.all(x[:2] == y[:2]), in_axes=(0, None))
            return jax.vmap(matcher, in_axes=(None, 0))(new_agent_locs, new_agent_locs)

        def fix_collisions(key, collided_moved, collision_matrix, agent_locs, new_agent_locs):
            def scan_fn(state, idx):
                key, collided_moved, collision_matrix, agent_locs, new_agent_locs = state
                return jax.lax.cond(
                    collided_moved[idx] > 0,
                    lambda: _fix_collisions(key, collided_moved, collision_matrix, agent_locs, new_agent_locs),
                    lambda: (state, new_agent_locs),
                )
            _, ys = jax.lax.scan(scan_fn, (key, collided_moved, collision_matrix, agent_locs, new_agent_locs),
                                 jnp.arange(self.num_agents))
            return ys[-1]

        def _fix_collisions(key, collided_moved, collision_matrix, agent_locs, new_agent_locs):
            def select_random_true_index(key, array):
                cumsum_array = jnp.cumsum(array)
                rand_index = jax.random.randint(key, (1,), 0, cumsum_array[-1])
                return jnp.argmax(cumsum_array > rand_index)
            colliders_idx = jnp.argmax(collided_moved)
            collisions = collision_matrix[colliders_idx]
            collision_subjects = jnp.where(collisions, collided_moved, collisions)
            collision_mask = collisions == collision_subjects
            stayed = jnp.all(collision_mask)
            stayed_mask = jnp.logical_and(~stayed, ~collision_mask)
            stayed_idx = jnp.where(jnp.max(stayed_mask) > 0, jnp.argmax(stayed_mask), 0)
            k1, k2 = jax.random.split(key, 2)
            rand_idx = select_random_true_index(k1, collisions)
            collisions_rand = collisions.at[rand_idx].set(False)
            new_locs_rand = jax.vmap(lambda p, l, n: jnp.where(p, l, n))(collisions_rand, agent_locs, new_agent_locs)
            collisions_stayed = jax.lax.select(jnp.max(stayed_mask) > 0,
                                               collisions.at[stayed_idx].set(False), collisions_rand)
            new_locs_stayed = jax.vmap(lambda p, l, n: jnp.where(p, l, n))(collisions_stayed, agent_locs, new_agent_locs)
            new_agent_locs = jnp.where(stayed, new_locs_rand, new_locs_stayed)
            collided_moved = jnp.clip(collided_moved - collisions, 0, 1)
            collision_matrix = collision_matrix.at[colliders_idx].set([False] * collisions.shape[0])
            return ((k2, collided_moved, collision_matrix, agent_locs, new_agent_locs), new_agent_locs)

        # ---------------------------------------------------------------- observations
        def combine_channels(grid, agent, angles):
            """Items one-hot (incl. empty) + self + other + 4 relative orientations = len(Items) + 6 channels."""
            def move_and_collapse(x, angle):
                agent_element = jnp.array([jnp.int8(x[agent])])
                mask = x[len(Items):] > 0
                other_agent = jnp.int8(jnp.logical_and(jnp.any(mask), jnp.logical_not(agent_element)))
                return jnp.concatenate([x[:len(Items)], agent_element, other_agent, angle], axis=-1)
            return jax.vmap(jax.vmap(move_and_collapse))(grid, angles)

        def check_relative_orientation(agent, agent_locs, grid):
            idx = agent - len(Items)
            agents = jnp.delete(self._agents, idx, assume_unique_indices=True)
            curr_agent_dir = agent_locs[idx, 2]

            def calc_relative_direction(cell):
                cell_direction = agent_locs[cell - len(Items), 2]
                return (cell_direction - curr_agent_dir) % 4
            return jnp.where(jnp.isin(grid, agents), jax.vmap(calc_relative_direction)(grid), -1)

        def rotate_grid(agent_loc, grid):
            # k = (2 - dir) % 4 (as harvest_timeout): the faced cell is always directly above the agent in the obs.
            # clean_up.py used k = dir, which put the faced cell below the agent for directions 0 and 2.
            return jax.lax.switch(
                (2 - agent_loc[2]) % 4,
                [lambda g: g, lambda g: jnp.rot90(g, 1), lambda g: jnp.rot90(g, 2), lambda g: jnp.rot90(g, 3)],
                grid,
            )

        def _get_obs_point(agent_loc):
            x, y, direction = agent_loc
            x, y = x + self.PADDING, y + self.PADDING
            # agent at the centre of the window (harvest_timeout)
            return x - (self.OBS_SIZE // 2), y - (self.OBS_SIZE // 2)

        def _get_obs(state: State) -> jnp.ndarray:
            grid = jnp.pad(state.grid, ((self.PADDING, self.PADDING), (self.PADDING, self.PADDING)),
                           constant_values=Items.wall)
            agent_start_idxs = jax.vmap(_get_obs_point)(state.agent_locs)
            dynamic_slice = partial(jax.lax.dynamic_slice, operand=grid, slice_sizes=(self.OBS_SIZE, self.OBS_SIZE))
            grids = jax.vmap(dynamic_slice)(start_indices=agent_start_idxs)
            grids = jax.vmap(rotate_grid)(state.agent_locs, grids)
            angles = jax.vmap(check_relative_orientation, in_axes=(0, None, 0))(self._agents, state.agent_locs, grids)
            angles = jax.nn.one_hot(angles, 4)
            # one class per item and per agent id: agent id a (= len(Items) + i) -> channel a
            grids = jax.nn.one_hot(grids, num_agents + len(Items), dtype=jnp.int8)
            grids = jax.vmap(combine_channels, in_axes=(0, 0, 0))(grids, self._agents, angles)
            frozen_mask = (state.freeze > 0)[:, None, None, None]
            return jnp.where(frozen_mask, 0, grids)

        # ---------------------------------------------------------------- helpers on (R, C) layers
        def in_grid(rc):
            return (rc[..., 0] >= 0) & (rc[..., 0] < R) & (rc[..., 1] >= 0) & (rc[..., 1] < C)

        def lookup(layer, rc, fill):
            ok = in_grid(rc)
            v = layer[jnp.clip(rc[..., 0], 0, R - 1), jnp.clip(rc[..., 1], 0, C - 1)]
            return jnp.where(ok, v, fill)

        def apple_layer(apples):
            return jnp.zeros((R, C), bool).at[self.POTENTIAL_APPLE[:, 0], self.POTENTIAL_APPLE[:, 1]].set(apples)

        def dirt_layer(labels):
            return jnp.zeros((R, C), bool).at[self.DIRT_LOCS[:, 0], self.DIRT_LOCS[:, 1]].set(labels == Items.dirt)

        def agent_index_layer(locs, on_grid):
            """(R, C) int32: index of the on-grid agent in a cell, -1 elsewhere."""
            r = jnp.where(on_grid, locs[:, 0], R)
            c = jnp.where(on_grid, locs[:, 1], C)
            return jnp.full((R, C), -1, jnp.int32).at[r, c].set(jnp.arange(N, dtype=jnp.int32), mode='drop')

        # Zap beam cells relative to an agent: rows 1..L-1 full width, row L centre (harvest_timeout geometry)
        zap_offsets = []
        for fwd in range(1, self.zap_beam_length + 1):
            sides = [0] if fwd == self.zap_beam_length else range(-self.zap_beam_width, self.zap_beam_width + 1)
            for side in sides:
                zap_offsets.append((fwd, side))
        ZAP_FWD = jnp.array([o[0] for o in zap_offsets], jnp.int16)
        ZAP_SIDE = jnp.array([o[1] for o in zap_offsets], jnp.int16)

        def beam_cells(loc, fwd, side):
            """(K, 2) cells for an agent at loc: fwd * forward + side * right (right = dir + 1, as clean_up.py)."""
            d = loc[2]
            f, rgt, lft = STEP[d, :2], STEP[(d + 1) % 4, :2], STEP[(d - 1) % 4, :2]
            side_vec = jnp.where(side[:, None] > 0, rgt[None, :] * side[:, None], lft[None, :] * (-side[:, None]))
            return loc[None, :2] + fwd[:, None] * f[None, :] + side_vec

        def zap_beam(loc):
            """Zap beam cells and validity; a cell is invalid if off-grid or behind an off-grid cell in its lane."""
            cells = beam_cells(loc, ZAP_FWD, ZAP_SIDE)
            off = ~in_grid(cells) | (lookup(self._wall_layer, cells, True))
            same_lane_earlier = (ZAP_SIDE[:, None] == ZAP_SIDE[None, :]) & (ZAP_FWD[None, :] < ZAP_FWD[:, None])
            blocked = off | jnp.any(same_lane_earlier & off[None, :], axis=1)
            return cells, ~blocked

        clean_beam = zap_beam  # same cells and blocking as the zap beam (user decision 2026-12-09)

        self._wall_layer = jnp.zeros((R, C), bool).at[self.SPAWNS_WALL[:, 0], self.SPAWNS_WALL[:, 1]].set(True) \
            if len(self.SPAWNS_WALL) else jnp.zeros((R, C), bool)

        def compose_grid(apples, labels, locs, freeze, zap_cells, zap_valid, clean_cells, clean_valid):
            """Composite grid: apples, dirt / potential dirt, river, walls, this step's beams on empty cells, agents."""
            g = jnp.zeros((R, C), jnp.int16)
            g = g.at[self.POTENTIAL_APPLE[:, 0], self.POTENTIAL_APPLE[:, 1]].set(
                jnp.where(apples, jnp.int16(Items.apple), jnp.int16(Items.empty)))
            g = g.at[self.DIRT_LOCS[:, 0], self.DIRT_LOCS[:, 1]].set(labels.astype(jnp.int16))
            g = g.at[self.RIVER[:, 0], self.RIVER[:, 1]].set(jnp.int16(Items.river))
            if len(self.SPAWNS_WALL):
                g = g.at[self.SPAWNS_WALL[:, 0], self.SPAWNS_WALL[:, 1]].set(jnp.int16(Items.wall))
            for cells, valid, item in ((clean_cells, clean_valid, Items.clean_beam), (zap_cells, zap_valid, Items.interact)):
                cells = cells.reshape(-1, 2)
                valid = valid.reshape(-1)
                cur = lookup(g, cells, -1)
                put = valid & (cur == Items.empty)
                r = jnp.where(put, cells[:, 0], R)
                c = jnp.where(put, cells[:, 1], C)
                g = g.at[r, c].set(jnp.int16(item), mode='drop')
            on_grid = (freeze == 0) & (locs[:, 0] >= 0)
            r = jnp.where(on_grid, locs[:, 0], R)
            c = jnp.where(on_grid, locs[:, 1], C)
            return g.at[r, c].set(self._agents, mode='drop')

        no_zap = (jnp.zeros((N, len(zap_offsets), 2), jnp.int16), jnp.zeros((N, len(zap_offsets)), bool))
        no_clean = no_zap  # same beam shape

        # ---------------------------------------------------------------- step
        def _step(key: chex.PRNGKey, state: State, actions: jnp.ndarray):
            actions = jnp.array(actions).reshape(-1).astype(jnp.int32)
            k_col, k_perm, k_dir, k_dirt, k_dirt2, k_regrow, k_reset = jax.random.split(key, 7)

            locs0 = state.agent_locs
            acting = state.freeze == 0                         # unfrozen = on the map at the start of the step
            apples0 = apple_layer(state.apples)
            dirt0 = dirt_layer(state.potential_dirt_and_dirt_label)
            occ0 = agent_index_layer(locs0, acting)

            chose_fwd = actions == Actions.move_forward
            chose_clean = actions == Actions.zap_clean
            chose_zap = actions == Actions.zap_forward
            chose_stay = actions == Actions.stay

            # ---- apple-side counters (cell ahead = the cell move_forward would enter)
            ahead = locs0[:, :2] + STEP[locs0[:, 2], :2]
            apple_ahead = acting & lookup(apples0, ahead, False)
            no_apple_ahead = acting & ~lookup(apples0, ahead, False)

            # ---- cleaning beam (start-of-step positions)
            c_cells, c_valid = jax.vmap(clean_beam)(locs0)                                # (N, K, 2), (N, K)
            dirt_in_cbeam = (lookup(dirt0, c_cells, False) & c_valid)                     # (N, K)
            dirt_adj_clean = acting & dirt_in_cbeam.any(axis=1)
            cleaning = acting & chose_clean
            cleaned_cells = dirt_in_cbeam & cleaning[:, None]
            dirt_cleaned = cleaned_cells.sum(axis=1).astype(jnp.int32)
            cl = c_cells.reshape(-1, 2)
            put = cleaned_cells.reshape(-1)
            cleaned_layer = jnp.zeros((R, C), bool).at[jnp.where(put, cl[:, 0], R), jnp.where(put, cl[:, 1], C)].set(
                True, mode='drop')
            was_cleaned = cleaned_layer[self.DIRT_LOCS[:, 0], self.DIRT_LOCS[:, 1]]
            labels = jnp.where(was_cleaned, jnp.int16(Items.potential_dirt), state.potential_dirt_and_dirt_label)

            # ---- zap beam (start-of-step positions)
            z_cells, z_valid = jax.vmap(zap_beam)(locs0)                                  # (N, K, 2), (N, K)
            hit_idx = jnp.where(z_valid, lookup(occ0, z_cells, -1), -1)                   # (N, K) agent index or -1
            in_beam = (hit_idx >= 0).any(axis=1)
            zapping = acting & chose_zap
            hit_by = (hit_idx[:, :, None] == jnp.arange(N)[None, None, :]) & zapping[:, None, None]   # (N, K, N)
            zap_hits = hit_by.any(axis=1).sum(axis=1).astype(jnp.int32)
            hit_agents = hit_by.any(axis=(0, 1)) & acting
            freeze_after_zap = jnp.where(hit_agents, jnp.int16(FREEZE_DURATION), state.freeze).astype(jnp.int16)
            frozen_now = freeze_after_zap > 0

            # ---- movement (frozen agents: purgatory)
            purg = -self.OBS_SIZE * 2
            purgatory_locs = jnp.stack([jnp.full((N,), purg, jnp.int16), (purg - jnp.arange(N)).astype(jnp.int16),
                                        jnp.zeros((N,), jnp.int16)], axis=-1)
            eff_actions = jnp.where(frozen_now, Actions.stay, actions)
            new_dir = (locs0[:, 2] + ROTATIONS[eff_actions, 2]) % 4
            moved = locs0[:, :2] + STEP[locs0[:, 2], :2] * (eff_actions == Actions.move_forward)[:, None]
            moved = jnp.stack([jnp.clip(moved[:, 0], 0, R - 1), jnp.clip(moved[:, 1], 0, C - 1)], axis=-1)
            # A move into a cell held by another agent at the start of the step is blocked (harvest_timeout rule).
            # Without it an agent could follow into a cell whose owner is then sent back by the collision lottery,
            # leaving two agents on one cell (clean_up.py behaviour).
            occ0 = agent_index_layer(locs0, acting)
            occupant = lookup(occ0, moved, -1)
            moved = jnp.where(((occupant >= 0) & (occupant != jnp.arange(N)))[:, None], locs0[:, :2], moved)
            proposed = jnp.concatenate([moved, new_dir[:, None]], axis=-1).astype(jnp.int16)
            proposed = jnp.where(frozen_now[:, None], purgatory_locs, proposed)
            agent_move = jnp.any(proposed[:, :2] != locs0[:, :2], axis=-1) & ~frozen_now
            collision_matrix = check_collision(proposed)
            collisions = jnp.minimum(jnp.sum(collision_matrix, axis=-1, dtype=jnp.int8) - 1, 1)
            collided_moved = jnp.maximum(collisions - ~agent_move, 0)
            new_locs = jax.lax.cond(jnp.max(collided_moved) > 0,
                                    lambda: fix_collisions(k_col, collided_moved, collision_matrix, locs0, proposed),
                                    lambda: proposed)
            new_locs = jnp.where(frozen_now[:, None], purgatory_locs, new_locs)

            # ---- apples
            on_grid_after = ~frozen_now
            collected = on_grid_after & lookup(apples0, new_locs[:, :2], False)
            coll_idx_r = jnp.where(collected, new_locs[:, 0], R)
            coll_idx_c = jnp.where(collected, new_locs[:, 1], C)
            apples_after = apples0.at[coll_idx_r, coll_idx_c].set(False, mode='drop')

            # ---- freeze decrement and collision-free respawn (harvest_timeout)
            new_freeze = jnp.maximum(freeze_after_zap - 1, 0).astype(jnp.int16)
            just_unfrozen = (freeze_after_zap > 0) & (new_freeze == 0)
            stay_on_grid = freeze_after_zap == 0
            spawn_occ = jax.vmap(lambda s: jnp.any((new_locs[:, 0] == s[0]) & (new_locs[:, 1] == s[1]) & stay_on_grid))(
                self.SPAWNS_PLAYERS)
            num_spawns = len(self.SPAWNS_PLAYERS)
            shuffled = jax.random.permutation(k_perm, num_spawns)
            priority = spawn_occ[shuffled].astype(jnp.int32) * num_spawns + jnp.arange(num_spawns)
            free_first = shuffled[jnp.argsort(priority)]
            slot = jnp.where(just_unfrozen, jnp.cumsum(just_unfrozen.astype(jnp.int32)) - 1, 0)
            spawn = self.SPAWNS_PLAYERS[free_first[slot]]
            spawn_dir = jax.random.randint(k_dir, (N,), 0, 4, dtype=jnp.int16)
            respawn_locs = jnp.concatenate([spawn, spawn_dir[:, None]], axis=-1).astype(jnp.int16)
            final_locs = jnp.where(just_unfrozen[:, None], respawn_locs, new_locs).astype(jnp.int16)
            on_grid_final = new_freeze == 0
            occ_final = agent_index_layer(final_locs, on_grid_final)

            # ---- dirt spawning: at most one potential-dirt cell (without an agent on it) turns into dirt
            free_pd = (labels == Items.potential_dirt) & (occ_final[self.DIRT_LOCS[:, 0], self.DIRT_LOCS[:, 1]] < 0)
            pick = jax.random.categorical(k_dirt, jnp.where(free_pd, 0.0, -jnp.inf))
            spawn_dirt = ((jax.random.uniform(k_dirt2) < self.dirtSpawnProbability)
                          & (state.inner_t > self.delayStartOfDirtSpawning) & free_pd.any())
            labels = jnp.where(spawn_dirt & (jnp.arange(len(labels)) == pick), jnp.int16(Items.dirt), labels)

            # ---- apple regrowth (probability from the start-of-step dirt fraction, as clean_up.py);
            #      any apple cell without an apple or an agent can regrow (beams never block)
            dirt_fraction = jnp.sum(state.potential_dirt_and_dirt_label == Items.dirt) / dirt_denominator
            interp = (dirt_fraction - self.thresholdDepletion) / (self.thresholdRestoration - self.thresholdDepletion)
            p_regrow = self.maxAppleGrowthRate * jnp.clip(interp, -jnp.inf, 1.0)
            apples_vec = apples_after[self.POTENTIAL_APPLE[:, 0], self.POTENTIAL_APPLE[:, 1]]
            free_apple_cell = ~apples_vec & (occ_final[self.POTENTIAL_APPLE[:, 0], self.POTENTIAL_APPLE[:, 1]] < 0)
            regrow = free_apple_cell & (jax.random.uniform(k_regrow, (len(apples_vec),)) < p_regrow)
            apples_vec = apples_vec | regrow

            grid = compose_grid(apples_vec, labels, final_locs, new_freeze,
                                z_cells, z_valid & zapping[:, None], c_cells, c_valid & cleaning[:, None])

            # ---- rewards
            individual = collected.astype(jnp.float32).reshape(-1, 1)
            rewards = individual
            if self.shared_rewards:
                rewards = jnp.full_like(individual, jnp.sum(individual))
            smooth = state.smooth_rewards
            info = {"original_rewards": individual.squeeze(-1)}
            if self.im_type is not None:
                smooth = jnp.maximum(self.im_gamma * self.im_lambda * state.smooth_rewards + rewards.squeeze(-1), 1e-7)
                cfg = {k: v for k, v in self.im_cfg.items() if k not in ("im_gamma", "im_lambda")}
                if self.im_type == "ia":
                    rewards, _, _ = self._apply_ia(rewards, smooth, **cfg)
                else:
                    rewards, svo_theta = self._apply_svo(rewards, smooth, **cfg)
                    theta_deg = jnp.rad2deg(svo_theta).reshape(-1)
                    info["svo_theta"] = theta_deg
                    info["svo_theta_mean"] = jnp.full((N,), jnp.mean(theta_deg))
                info["smooth_rewards"] = smooth
            info["final_rewards"] = rewards.squeeze(-1)
            info["shaped_rewards"] = rewards.squeeze(-1)

            i32 = lambda x: x.astype(jnp.int32)
            row = locs0[:, 0]
            info.update({
                "actions_taken": actions,
                "agent_locs": final_locs,
                "agent_freeze": new_freeze,
                "apples_collected": i32(collected),
                "apple_count": jnp.full((N,), jnp.sum(apples_vec), jnp.int32),
                "dirt_fraction": jnp.full((N,), dirt_fraction, jnp.float32),
                "apple_ahead": i32(apple_ahead),
                "apple_ahead_fwd": i32(apple_ahead & chose_fwd),
                "no_apple_ahead": i32(no_apple_ahead),
                "no_apple_ahead_fwd": i32(no_apple_ahead & chose_fwd),
                "dirt_in_clean_beam": i32(dirt_adj_clean),
                "dirt_in_clean_beam_cleans": i32(dirt_adj_clean & chose_clean),
                "no_dirt_in_clean_beam": i32(acting & ~dirt_adj_clean),
                "no_dirt_cleans": i32(acting & ~dirt_adj_clean & chose_clean),
                "cleans": i32(cleaning),
                "dirt_cleaned": dirt_cleaned,
                "zap_opportunities": i32(acting & in_beam),
                "no_target": i32(acting & ~in_beam),
                "target_zaps": i32(acting & in_beam & chose_zap),
                "no_target_zaps": i32(acting & ~in_beam & chose_zap),
                "target_stays": i32(acting & in_beam & chose_stay),
                "no_target_stays": i32(acting & ~in_beam & chose_stay),
                "zap_hits": zap_hits,
                "zap_successes": i32(zap_hits > 0),
                "in_dirt_zone": i32(acting & (row >= self.DIRT_ZONE[0]) & (row <= self.DIRT_ZONE[1])),
                "in_orchard_zone": i32(acting & (row >= self.ORCHARD_ZONE[0]) & (row <= self.ORCHARD_ZONE[1])),
            })

            state_nxt = State(
                agent_locs=final_locs,
                agent_invs=state.agent_invs + collected[:, None].astype(state.agent_invs.dtype),
                inner_t=state.inner_t + 1,
                outer_t=state.outer_t,
                grid=grid,
                apples=apples_vec,
                freeze=new_freeze,
                reborn_locs=final_locs,
                potential_dirt_and_dirt_label=labels,
                smooth_rewards=smooth,
            )

            reset_inner = state_nxt.inner_t == num_inner_steps
            state_re = _reset_state(k_reset).replace(outer_t=state_nxt.outer_t + 1)
            state = jax.tree_util.tree_map(lambda x, y: jnp.where(reset_inner, x, y), state_re, state_nxt)
            reset_outer = state.outer_t == num_outer_steps
            done = {f'{a}': reset_outer for a in self.agents}
            done["__all__"] = reset_outer

            obs = _get_obs(state)
            rewards = jnp.where(reset_inner, jnp.zeros_like(rewards), rewards)
            return obs, state, rewards.squeeze(-1), done, info

        def _reset_state(key: jnp.ndarray) -> State:
            k_pos, k_dir = jax.random.split(key)
            agent_pos = jax.random.permutation(k_pos, self.SPAWNS_PLAYERS)[:num_agents]
            player_dir = jax.random.randint(k_dir, (num_agents,), 0, 4, dtype=jnp.int16)
            agent_locs = jnp.concatenate([agent_pos, player_dir[:, None]], axis=-1).astype(jnp.int16)
            apples = jnp.zeros((len(self.POTENTIAL_APPLE),), bool)
            labels = jnp.concatenate((jnp.full((len(self.POTENTIAL_DIRT),), Items.potential_dirt, jnp.int16),
                                      jnp.full((len(self.DIRT),), Items.dirt, jnp.int16)))
            freeze = jnp.zeros((num_agents,), jnp.int16)
            grid = compose_grid(apples, labels, agent_locs, freeze, *no_zap, *no_clean)
            return State(
                agent_locs=agent_locs,
                agent_invs=jnp.zeros((num_agents, 2), dtype=jnp.int8),
                inner_t=0,
                outer_t=0,
                grid=grid,
                apples=apples,
                freeze=freeze,
                reborn_locs=agent_locs,
                potential_dirt_and_dirt_label=labels,
                smooth_rewards=jnp.full((num_agents,), 1e-7, dtype=jnp.float32),
            )

        def reset(key: jnp.ndarray) -> Tuple[jnp.ndarray, State]:
            state = _reset_state(key)
            return _get_obs(state), state

        if jit:
            self.step_env = jax.jit(_step)
            self.reset = jax.jit(reset)
            self.get_obs_point = jax.jit(_get_obs_point)
            self.get_obs = jax.jit(_get_obs)
        else:
            self.step_env = _step
            self.reset = reset
            self.get_obs_point = _get_obs_point
            self.get_obs = _get_obs

    # -------------------------------------------------------------------- spaces
    @property
    def name(self) -> str:
        return "cleanup_timeout"

    @property
    def num_actions(self) -> int:
        return len(Actions)

    def action_space(self, agent_id: Union[int, None] = None) -> spaces.Discrete:
        return spaces.Discrete(len(Actions))

    def observation_space(self) -> spaces.Dict:
        n_ch = len(Items) + 6
        _shape_obs = (self.OBS_SIZE, self.OBS_SIZE, n_ch) if self.cnn else (self.OBS_SIZE ** 2 * n_ch,)
        return spaces.Box(low=0, high=1E9, shape=_shape_obs, dtype=jnp.uint8), _shape_obs

    def state_space(self) -> spaces.Dict:
        _shape = (self.GRID_SIZE_ROW, self.GRID_SIZE_COL, len(Items))
        return spaces.Box(low=0, high=1, shape=_shape, dtype=jnp.uint8)

    # -------------------------------------------------------------------- intrinsic motivation (harvest_timeout)
    def _apply_ia(self, immediate, smoothed, im_alpha: float = 5.0, im_beta: float = 0.05, im_target_agents=None, **_):
        """Inequity aversion (Hughes et al. 2018): comparison on smoothed rewards e, penalty subtracted from r."""
        e_i = smoothed.reshape(-1, 1)
        e_j = e_i.T
        mask = 1 - jnp.eye(self.num_agents)
        disadvantageous = jnp.maximum(e_j - e_i, 0) * mask
        advantageous = jnp.maximum(e_i - e_j, 0) * mask
        penalty = (im_alpha * jnp.sum(disadvantageous, axis=1, keepdims=True)
                   + im_beta * jnp.sum(advantageous, axis=1, keepdims=True)) / (self.num_agents - 1)
        shaped = immediate - penalty
        if im_target_agents is not None:
            agent_mask = jnp.zeros(self.num_agents, dtype=bool).at[jnp.array(im_target_agents)].set(True)
            shaped = jnp.where(agent_mask.reshape(-1, 1), shaped, immediate)
        return shaped, jnp.sum(disadvantageous, axis=1, keepdims=True), jnp.sum(advantageous, axis=1, keepdims=True)

    def _apply_svo(self, immediate, smoothed, im_w: float = 0.5, im_ideal_angle_degrees: float = 45.0,
                   im_target_agents=None, **_):
        """Social value orientation (McKee et al. 2020): angle from smoothed rewards, penalty subtracted from r."""
        ideal_angle = (im_ideal_angle_degrees * jnp.pi) / 180.0
        e_i = smoothed.reshape(-1, 1)
        mask = 1 - jnp.eye(self.num_agents)
        e_minus_i = jnp.matmul(mask, e_i) / (self.num_agents - 1)
        theta = jnp.arctan2(e_minus_i, e_i)
        shaped = immediate - im_w * jnp.abs(ideal_angle - theta)
        if im_target_agents is not None:
            agent_mask = jnp.zeros(self.num_agents, dtype=bool).at[jnp.array(im_target_agents)].set(True)
            shaped = jnp.where(agent_mask.reshape(-1, 1), shaped, immediate)
        return shaped, theta

    # -------------------------------------------------------------------- rendering (clean_up.py)
    def render_tile(self, obj: int, agent_dir: Union[int, None] = None, agent_hat: bool = False,
                    highlight: bool = False, tile_size: int = 32, subdivs: int = 3) -> onp.ndarray:
        key: tuple[Any, ...] = (agent_dir, agent_hat, highlight, tile_size)
        if obj:
            key = (obj, 0, 0, 0) + key
        if key in self.tile_cache:
            return self.tile_cache[key]
        img = onp.full(shape=(tile_size * subdivs, tile_size * subdivs, 3), fill_value=(190, 170, 120), dtype=onp.uint8)
        agent_color = None
        if obj is not None and obj in self._agents:
            agent_color = self.PLAYER_COLOURS[obj - len(Items)]
        elif obj == Items.apple:
            fill_coords(img, point_in_circle(0.5, 0.5, 0.31), (214.0, 39.0, 40.0))
        elif obj == Items.river:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (40.0, 80.0, 214.0))
        elif obj == Items.potential_dirt:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (40.0, 80.0, 214.0))
        elif obj == Items.dirt:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (40.0, 80.0, 80.0))
        elif obj == Items.wall:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (127.0, 127.0, 127.0))
        elif obj == Items.interact:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (188.0, 189.0, 34.0))
        elif obj == Items.clean_beam:
            fill_coords(img, point_in_rect(0, 1, 0, 1), (170, 220, 255))
        if agent_dir is not None and agent_color is not None:
            tri_fn = point_in_triangle((0.12, 0.19), (0.87, 0.50), (0.12, 0.81), 0.0)
            tri_fn = rotate_fn(tri_fn, cx=0.5, cy=0.5, theta=0.5 * math.pi * (1 - agent_dir))
            fill_coords(img, tri_fn, agent_color)
        if highlight:
            highlight_img(img)
        img = downsample(img, subdivs)
        self.tile_cache[key] = img
        return img

    def render(self, state: State) -> onp.ndarray:
        tile_size = 32
        highlight_mask = onp.zeros_like(onp.array(self.GRID))
        width_px = self.GRID.shape[1] * tile_size
        height_px = self.GRID.shape[0] * tile_size
        img = onp.zeros(shape=(height_px, width_px, 3), dtype=onp.uint8)
        grid = onp.pad(onp.array(state.grid), ((self.PADDING, self.PADDING), (self.PADDING, self.PADDING)),
                       constant_values=Items.wall)
        locs = onp.array(state.agent_locs)
        freeze = onp.array(state.freeze)
        for a in range(self.num_agents):
            if freeze[a] > 0:
                continue
            startx, starty = self.get_obs_point(state.agent_locs[a])
            highlight_mask[int(startx):int(startx) + self.OBS_SIZE, int(starty):int(starty) + self.OBS_SIZE] = True
        agent_ids = onp.array(self._agents)
        for j in range(grid.shape[1]):
            for i in range(grid.shape[0]):
                cell = int(grid[i, j])
                agent_dir = None
                if cell in agent_ids:
                    agent_dir = int(locs[cell - len(Items), 2])
                tile_img = self.render_tile(cell if cell != 0 else None, agent_dir=agent_dir,
                                            highlight=bool(highlight_mask[i, j]), tile_size=tile_size)
                img[i * tile_size:(i + 1) * tile_size, j * tile_size:(j + 1) * tile_size, :] = tile_img
        img = onp.rot90(
            img[(self.PADDING - 1) * tile_size: -(self.PADDING - 1) * tile_size,
                (self.PADDING - 1) * tile_size: -(self.PADDING - 1) * tile_size, :],
            2,
        )
        return img
