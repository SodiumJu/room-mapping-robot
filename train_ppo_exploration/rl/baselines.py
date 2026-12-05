#!/usr/bin/env python3
"""
baselines.py - reference policies for RoomExploreEnv (the RL agent has to beat these).

  FrontierPolicy : nearest open edge, same rules as explore_frontier.py (2026-11-30 version):
                   open edge = known-free cell next to unknown; an edge counts if it has >= 6 cells AND
                   >= 2 cells more than 10 cm from a known wall; go to the one with the shortest route.
  RandomPolicy   : a random legal cell.

Both take (env, obs) and return an action (int). Call policy.reset() at the start of an episode and
policy.observe(info) after every env.step().
"""
import numpy as np
from scipy import ndimage

from room_env import RES


class RandomPolicy:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        pass

    def observe(self, info):
        pass

    def __call__(self, env, obs):
        legal = np.flatnonzero(obs["mask"])
        return int(self.rng.choice(legal))


class FrontierPolicy:
    def __init__(self, min_frontier=6, wall_gap=0.10, min_far=2, window=4, goal_tol=0.30, give_up_r=0.40,
                 seed=None):
        self.min_frontier, self.wall_gap, self.min_far, self.window = min_frontier, wall_gap, min_far, window
        self.goal_tol, self.give_up_r = goal_tol, give_up_r
        self.fallback = RandomPolicy(seed)
        self.reset()

    def reset(self):
        """call at the start of every episode"""
        self.blacklist = []          # goals we gave up on (like explore_frontier.give_up_goal)
        self.last = None             # (goal_xy, coverage when it was chosen)

    def observe(self, info):
        """call after env.step(): give up a goal that got us blocked or did not reveal anything"""
        if self.last is not None and (info["blocked"] or info["coverage"] <= self.last[1] + 1e-4):
            self.blacklist.append(self.last[0])

    def __call__(self, env, obs):
        occ, free, unk = env._known()
        un = np.zeros_like(unk)
        un[1:, :] |= unk[:-1, :]; un[:-1, :] |= unk[1:, :]
        un[:, 1:] |= unk[:, :-1]; un[:, :-1] |= unk[:, 1:]
        raw = free & un
        lab, n = ndimage.label(raw, structure=np.ones((3, 3)))
        if n == 0:
            return self.fallback(env, obs)
        far = raw & (env.lvl > int(round(self.wall_gap / RES)))
        idx = np.arange(1, n + 1)
        size = ndimage.sum(raw, lab, idx)
        nfar = ndimage.sum(far, lab, idx)
        good = np.zeros(n + 1, bool)
        good[1:] = (size >= self.min_frontier) & (nfar >= self.min_far)
        cand = far & good[lab]
        if not cand.any():
            return self.fallback(env, obs)
        # ignore edge cells within goal_tolerance of the robot (explore_frontier: 0.30 m = already there)
        yy, xx = np.ogrid[:env.h, :env.w]
        tol = self.goal_tol / RES
        cand &= ((yy + 0.5 - env.y / RES) ** 2 + (xx + 0.5 - env.x / RES) ** 2) > tol * tol
        for bx, by in self.blacklist:
            g = self.give_up_r / RES
            cand &= ((yy + 0.5 - by / RES) ** 2 + (xx + 0.5 - bx / RES) ** 2) > g * g
        if not cand.any():
            return self.fallback(env, obs)
        # route length to the nearest reachable cell around each candidate edge cell
        dist = env.dist.reshape(env.h, env.w)
        near = ndimage.minimum_filter(dist, size=2 * self.window + 1, mode="constant", cval=np.inf)
        score = np.where(cand, near, np.inf)
        k = int(np.argmin(score))
        if not np.isfinite(score.flat[k]):
            return self.fallback(env, obs)
        r, c = divmod(k, env.w)
        w = self.window
        r0, c0 = max(0, r - w), max(0, c - w)
        sub = dist[r0:r + w + 1, c0:c + w + 1]
        gr, gc = np.unravel_index(int(np.argmin(sub)), sub.shape)
        a = env.world_to_action((c0 + gc + 0.5) * RES, (r0 + gr + 0.5) * RES)
        if a is None or not obs["mask"].flat[a]:
            return self.fallback(env, obs)
        self.last = ((c + 0.5) * RES, (r + 0.5) * RES), env.coverage
        return int(a)
