"""
ppo_utils.py - the parts of PPO that do not need torch (tested on their own):
  * compact observation encoding for the rollout buffer / pipes
  * GAE for a semi-MDP (every step has its own discount gamma**dt)
  * rotation / mirror augmentation: the transform of the map, of the action index and of the heading
"""
import math

import numpy as np

G = 128


# ------------------------------------------------------------------ observation encoding
def encode_obs(obs):
    """map values are multiples of 1/25 (fractions of 5x5 fine cells) -> uint8 without loss"""
    mask = obs["mask"].astype(bool)
    if not mask.any():                 # boxed in (should not happen): allow everything so the softmax is defined;
        mask = np.ones_like(mask)      # the env then treats the goal as invalid and charges invalid_wait
    return {"map": np.round(obs["map"] * 25.0).astype(np.uint8),
            "scalars": obs["scalars"].astype(np.float32),
            "mask": mask}


def decode_map(map_u8):
    return map_u8.astype(np.float32) / 25.0


# ------------------------------------------------------------------ GAE (semi-MDP)
def gae(rewards, values, last_values, discounts, dones, lam):
    """rewards, values, discounts, dones: [T, N]; last_values: [N].
    discounts[t] = gamma**dt of step t (from the env); dones[t] = episode ended at step t
    (terminated, or truncated with the bootstrap value already added to the reward).
    delta_t = r_t + disc_t * V(s_{t+1}) * (1 - done_t) - V(s_t)
    A_t     = delta_t + disc_t * lam * (1 - done_t) * A_{t+1}"""
    T = rewards.shape[0]
    adv = np.zeros_like(rewards, dtype=np.float32)
    next_v = last_values.astype(np.float32)
    next_a = np.zeros_like(next_v)
    for t in reversed(range(T)):
        nd = 1.0 - dones[t].astype(np.float32)
        delta = rewards[t] + discounts[t] * next_v * nd - values[t]
        next_a = delta + discounts[t] * lam * nd * next_a
        adv[t] = next_a
        next_v = values[t]
    return adv, adv + values


# ------------------------------------------------------------------ augmentation
# Observation arrays are [row = y (north up), col = x]. np.rot90 / torch.rot90 with k > 0 turns the
# first axis towards the second, which for (y, x) arrays is a CLOCKWISE turn of the world by k * 90 deg.
# A mirror flips the columns (x -> -x).
def transform_grid(a, k, flip):
    """numpy version; the same calls exist in torch (torch.rot90 / torch.flip on the last two dims)"""
    a = np.rot90(a, k, axes=(-2, -1))
    if flip:
        a = np.flip(a, axis=-1)
    return a


def action_permutation(k, flip):
    """new_index[a] = where action a ends up after the transform"""
    src = transform_grid(np.arange(G * G).reshape(G, G), k, flip).reshape(-1)   # src[p] = old index at p
    new_index = np.empty(G * G, np.int64)
    new_index[src] = np.arange(G * G)
    return new_index


def transform_heading(theta, k, flip):
    """heading (rad, 0 = +x, counter-clockwise) after the same world transform"""
    theta = theta - k * math.pi / 2          # k clockwise quarter turns
    if flip:
        theta = math.pi - theta              # x -> -x
    return math.atan2(math.sin(theta), math.cos(theta))


def transform_vec(dx, dy, k, flip):
    """a world offset (dx, dy) after the same transform (used by the self-test)"""
    for _ in range(k % 4):
        dx, dy = dy, -dx                     # clockwise quarter turn
    if flip:
        dx = -dx
    return dx, dy


# ------------------------------------------------------------------ curriculum
def parse_curriculum(text):
    """'single_room:300000,single_room+apartment:1000000,all' -> [(layouts or None, until_step), ...]"""
    stages = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        name, _, until = part.partition(":")
        layouts = None if name == "all" else tuple(name.split("+"))
        stages.append((layouts, float(until) if until else float("inf")))
    if not stages or stages[-1][1] != float("inf"):
        stages.append((None, float("inf")))
    return stages


def stage_at(stages, step):
    for i, (layouts, until) in enumerate(stages):
        if step < until:
            return i, layouts
    return len(stages) - 1, stages[-1][0]
