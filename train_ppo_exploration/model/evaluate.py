#!/usr/bin/env python3
"""
evaluate.py - run a trained checkpoint on the 50 fixed test maps (never used for training) and compare
with the frontier baseline (same numbers as rl/run_baselines.py).

    python3 evaluate.py runs/<name>/ckpt_latest.pt                       # greedy (argmax), all 50 maps
    python3 evaluate.py runs/<name>/ckpt_latest.pt --sample --seeds 3    # sampled actions, 3 runs per map
    python3 evaluate.py runs/<name>/ckpt_latest.pt --render renders/     # also save the final map of each run
    python3 evaluate.py --policy random --maps ../rl/test_maps --episodes 3   # check the loop without a model

Writes <checkpoint folder>/eval_<checkpoint name>.json (per map) unless --out is given.
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ppo_utils import encode_obs, decode_map   # noqa: E402


class NetPolicy:
    def __init__(self, ckpt, device, sample, seed):
        import torch
        from unet import UNetPolicy
        self.torch = torch
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        self.net = UNetPolicy(widths=tuple(ck["widths"]), blocks=ck["blocks"]).to(device).eval()
        self.net.load_state_dict(ck["model"])
        self.device, self.sample = device, sample
        self.gen = torch.Generator(device=device).manual_seed(seed)
        print(f"loaded {ckpt}: trained {ck['steps']} steps ({ck['update']} updates)")

    def __call__(self, obs):
        t = self.torch
        e = encode_obs(obs)
        maps = t.from_numpy(decode_map(e["map"]))[None].to(self.device)
        sc = t.from_numpy(e["scalars"])[None].to(self.device)
        mask = t.from_numpy(e["mask"])[None].to(self.device)
        with t.no_grad():
            logits, v = self.net(maps, sc, mask)
        if self.sample:
            a = t.multinomial(t.softmax(logits, -1), 1, generator=self.gen)
            return int(a.item()), float(v.item())
        return int(logits.argmax(-1).item()), float(v.item())


class RandomPolicy:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        return int(self.rng.choice(np.flatnonzero(encode_obs(obs)["mask"]))), 0.0


def run_episode(env, policy, map_index, seed):
    obs, info = env.reset(seed=seed, options={"map_index": map_index})
    t90 = t95 = None
    steps = invalid = blocked = 0
    ret, v0 = 0.0, None
    while True:
        a, v = policy(obs)
        v0 = v if v0 is None else v0
        obs, r, term, trunc, info = env.step(a)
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
            "return": round(ret, 2), "value_at_start": round(v0, 3), "free_m2": round(env.n_free * 0.0025, 1),
            "max_time": env.max_time}


def summary(rows, name):
    ok = [r for r in rows if r["t95"] is not None]
    out = [f"{name}: {len(ok)}/{len(rows)} runs reached 95 % coverage"]
    if rows:
        out.append(f"  mean final coverage {np.mean([r['coverage'] for r in rows]):.2%}")
    for key in ("t90", "t95"):
        v = [r[key] for r in rows if r[key] is not None]
        if v:
            out.append(f"  {key}: mean {np.mean(v):6.1f} s   median {np.median(v):6.1f} s")
    out.append(f"  mean return {np.mean([r['return'] for r in rows]):.2f}   "
               f"invalid {sum(r['invalid'] for r in rows)}   blocked {sum(r['blocked'] for r in rows)}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", nargs="?", default=None)
    ap.add_argument("--policy", choices=["net", "random"], default="net")
    ap.add_argument("--rl-dir", default=os.path.join(HERE, "..", "rl"))
    ap.add_argument("--maps", default=None, help="default: <rl-dir>/test_maps")
    ap.add_argument("--baseline", default=None, help="default: <rl-dir>/frontier_test_maps.json if it exists")
    ap.add_argument("--episodes", type=int, default=None, help="number of maps (default all)")
    ap.add_argument("--seeds", type=int, default=1, help="runs per map (LiDAR noise / sampling differ)")
    ap.add_argument("--sample", action="store_true", help="sample actions instead of argmax")
    ap.add_argument("--device", default=None)
    ap.add_argument("--render", default=None, help="folder for a PNG of the final map of each run")
    ap.add_argument("--trajectory-dir", default=None, help="folder for an executed pose CSV per episode")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.rl_dir))
    from room_env import RoomExploreEnv
    maps = a.maps or os.path.join(a.rl_dir, "test_maps")
    n_maps = len(json.load(open(os.path.join(maps, "index.json"))))
    n = min(a.episodes or n_maps, n_maps)
    trajectory_options = {"record_trajectory": True} if a.trajectory_dir else {}
    env = RoomExploreEnv(seed=0, map_source="folder", map_folder=maps, **trajectory_options)

    if a.policy == "net":
        if not a.ckpt:
            ap.error("give a checkpoint (or --policy random)")
        import torch
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        pol = NetPolicy(a.ckpt, dev, a.sample, seed=0)
        name = os.path.splitext(os.path.basename(a.ckpt))[0]
        out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.ckpt)), f"eval_{name}.json")
    else:
        pol, name, out = RandomPolicy(0), "random", a.out
    if a.render:
        os.makedirs(a.render, exist_ok=True)
    if a.trajectory_dir:
        os.makedirs(a.trajectory_dir, exist_ok=True)

    rows, t_wall = [], time.time()
    for i in range(n):
        for s in range(a.seeds):
            res = run_episode(env, pol, i, seed=1000 * s + i)
            res["seed"] = s
            rows.append(res)
            if a.trajectory_dir:
                path = os.path.join(a.trajectory_dir, f"{name}_{i:03d}_{s}.csv")
                with open(path, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["time_s", "x_m", "y_m", "heading_rad", "action_step"])
                    writer.writerows((t, f"{x:.5f}", f"{y:.5f}", f"{heading:.6f}", action_step)
                                     for t, x, y, heading, action_step in env.trajectory)
            f = lambda v: "   -  " if v is None else f"{v:6.1f}"
            print(f"{i:3d}/{s} {res['map'][:12]:12s} {res['free_m2']:6.1f} m2  cov {res['coverage']:.2f}  "
                  f"t90 {f(res['t90'])} s  t95 {f(res['t95'])} s  steps {res['steps']:3d}  "
                  f"blocked {res['blocked']:2d}  invalid {res['invalid']}", flush=True)
            if a.render:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                plt.imsave(os.path.join(a.render, f"{name}_{i:03d}_{s}.png"), env.render())
    print(f"\n{summary(rows, name)}\n  wall time {time.time() - t_wall:.0f} s")

    base_path = a.baseline or os.path.join(a.rl_dir, "frontier_test_maps.json")
    if os.path.exists(base_path):
        base = {r["map"]: r for r in json.load(open(base_path))}
        both = [r for r in rows if r["map"] in base]
        print("\n" + summary([base[m] for m in sorted({r['map'] for r in both})], "frontier baseline"))
        pairs = [(r["t95"], base[r["map"]]["t95"]) for r in both if r["t95"] and base[r["map"]]["t95"]]
        if pairs:
            ratio = np.array([p / q for p, q in pairs])
            print(f"\nmaps where both reached 95 %: {len(pairs)}   t95 model / frontier: "
                  f"median {np.median(ratio):.2f}  mean {ratio.mean():.2f}   model faster on "
                  f"{int((ratio < 1).sum())}/{len(pairs)} maps")
    if out:
        json.dump(rows, open(out, "w"), indent=1)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
