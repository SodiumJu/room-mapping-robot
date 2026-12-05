#!/usr/bin/env python3
"""
run_baselines.py - run a baseline policy in RoomExploreEnv and report how fast it explores.

  python3 run_baselines.py --policy frontier --maps test_maps          # the 50 test maps (one episode each)
  python3 run_baselines.py --policy random --episodes 10               # freshly generated maps
  python3 run_baselines.py --policy frontier --episodes 3 --render runs/   # also save a picture per episode
"""
import argparse
import json
import os
import time

import numpy as np

from room_env import RoomExploreEnv
from baselines import FrontierPolicy, RandomPolicy


def run_episode(env, policy, options=None):
    obs, info = env.reset(options=options)
    policy.reset()
    t90 = t95 = None
    steps = invalid = blocked = 0
    ret = 0.0
    while True:
        a = policy(env, obs)
        obs, r, term, trunc, info = env.step(a)
        policy.observe(info)
        ret += r
        steps += 1
        invalid += info["invalid"]
        blocked += info["blocked"]
        if t90 is None and info["coverage"] >= 0.90:
            t90 = info["time"]
        if t95 is None and info["coverage"] >= 0.95:
            t95 = info["time"]
        if term or trunc:
            break
    return {"map": info["map"], "coverage": round(info["coverage"], 3), "time": round(info["time"], 1),
            "t90": t90, "t95": t95, "steps": steps, "invalid": invalid, "blocked": blocked,
            "return": round(ret, 2), "free_m2": round(env.n_free * 0.05 * 0.05, 1), "max_time": env.max_time}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["frontier", "random"], default="frontier")
    ap.add_argument("--maps", default=None, help="folder with index.json (e.g. test_maps); default: generate")
    ap.add_argument("--episodes", type=int, default=None, help="default: all maps in --maps, else 5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--render", default=None, help="folder: save a PNG of the final map of each episode")
    ap.add_argument("--out", default=None, help="write the per-episode results to this JSON file")
    a = ap.parse_args()

    if a.maps:
        env = RoomExploreEnv(seed=a.seed, map_source="folder", map_folder=a.maps)
        n_maps = len(json.load(open(os.path.join(a.maps, "index.json"))))
        n = a.episodes or n_maps
    else:
        env = RoomExploreEnv(seed=a.seed)
        n = a.episodes or 5
    pol = FrontierPolicy(seed=a.seed) if a.policy == "frontier" else RandomPolicy(seed=a.seed)
    if a.render:
        os.makedirs(a.render, exist_ok=True)

    rows = []
    t_wall = time.time()
    total_steps = 0
    for i in range(n):
        res = run_episode(env, pol, {"map_index": i} if a.maps else None)
        rows.append(res)
        total_steps += res["steps"]
        f = lambda v: "   -  " if v is None else f"{v:6.1f}"
        print(f"{i:3d} {res['map'][:28]:28s} {res['free_m2']:6.1f} m2  cov {res['coverage']:.2f}  "
              f"t90 {f(res['t90'])} s  t95 {f(res['t95'])} s  steps {res['steps']:3d}  "
              f"blocked {res['blocked']:2d}  invalid {res['invalid']}", flush=True)
        if a.render:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.imsave(os.path.join(a.render, f"{a.policy}_{i:03d}.png"), env.render())
    wall = time.time() - t_wall

    ok = [r for r in rows if r["t95"] is not None]
    print(f"\n{a.policy}: {len(ok)}/{len(rows)} episodes reached 95 % coverage")
    for key in ("t90", "t95"):
        v = [r[key] for r in rows if r[key] is not None]
        if v:
            print(f"  {key}: mean {np.mean(v):6.1f} s   median {np.median(v):6.1f} s")
    print(f"  mean return {np.mean([r['return'] for r in rows]):.2f}")
    print(f"  simulator speed: {total_steps / wall:.1f} RL steps/s ({wall:.0f} s for {total_steps} steps, one CPU core)")
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
