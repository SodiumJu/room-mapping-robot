#!/usr/bin/env python3
"""
replay_trajectory.py - replay a saved test trajectory (evaluate.py --trajectory-dir CSV) in the simulator
and write it as a GIF.

The CSV has the pose every 0.2 s and the RL step number (time_s, x_m, y_m, heading_rad, action_step). It does
not store the chosen cell, so the GOAL of RL step k = the pose where step k ended (= the goal cell when the car
got there; the stop point when the 10 s step limit or a bump ended the step). The replay gives the simulator the
same goals in the same order; the simulator plans the route, drives and builds the map with its LiDAR model.
A step that did not move (illegal / "stay here" action) is replayed as an illegal action (+1 s, like the test).

    python3 replay_trajectory.py ../../experiments/eval_held_out_50_maps/ckpt_00921600_007_0.csv
    python3 replay_trajectory.py <csv> --out run7.gif --every 2 --fps 10 --scale 3
    python3 replay_trajectory.py <folder with csvs>            # every CSV in the folder -> one GIF each

The map is taken from the file name (..._<map index>_<episode>.csv) unless --map-index is given.
Only numpy + scipy + Pillow (no torch, no ROS).
"""
import argparse
import csv
import glob
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from room_env import RoomExploreEnv, G, HALF  # noqa: E402

MOVE_EPS = 0.02          # m: a step that ended closer than this to where it started "did not move"


def read_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append((float(r["time_s"]), float(r["x_m"]), float(r["y_m"]), float(r["heading_rad"]),
                         int(r["action_step"])))
    return rows


def steps_of(rows):
    """[(step, t_end, x_end, y_end, th_end, x_start, y_start)] for steps 1..N"""
    out, last = [], {}
    for t, x, y, th, k in rows:
        last[k] = (t, x, y, th)
    prev = last.get(0, rows[0][:4])
    for k in sorted(last):
        if k == 0:
            continue
        t, x, y, th = last[k]
        out.append((k, t, x, y, th, prev[1], prev[2]))
        prev = last[k]
    return out


def map_index_of(path):
    m = re.search(r"_(\d+)_(\d+)\.csv$", os.path.basename(path))
    if not m:
        raise SystemExit(f"cannot read the map index from '{path}' (use --map-index)")
    return int(m.group(1))


def nearest_legal(env, gx, gy):
    """legal action whose cell centre is closest to (gx, gy) (the goal cell may be masked in the replay map)"""
    cand = np.argwhere(env.mask)
    if not len(cand):
        return None
    cx = env.x + (cand[:, 1] - HALF + 0.5) * 0.25
    cy = env.y + (cand[:, 0] - HALF + 0.5) * 0.25
    k = int(np.argmin((cx - gx) ** 2 + (cy - gy) ** 2))
    return int(cand[k, 0] * G + cand[k, 1])


# ------------------------------------------------------------------ drawing
def frame(env, rows, upto_t, goal, k, n_steps, dev, scale, title):
    from PIL import Image, ImageDraw
    img = Image.fromarray(env.render()).resize((env.w * scale, env.h * scale), Image.NEAREST)
    d = ImageDraw.Draw(img)
    H = env.h

    def px(x, y):
        return (x / 0.05 * scale, (H - y / 0.05) * scale)

    rec = [px(x, y) for t, x, y, _, _ in rows if t <= upto_t + 1e-6]
    if len(rec) > 1:
        d.line(rec, fill=(240, 130, 20), width=max(1, scale // 2))          # recorded test path (orange)
    if goal is not None:
        gx, gy = px(*goal)
        r = 2.5 * scale
        d.line([(gx - r, gy - r), (gx + r, gy + r)], fill=(200, 0, 200), width=max(1, scale // 2 + 1))
        d.line([(gx - r, gy + r), (gx + r, gy - r)], fill=(200, 0, 200), width=max(1, scale // 2 + 1))
    W = max(img.width, 470)                                               # room for the text on small maps
    bar = Image.new("RGB", (W, 30), (255, 255, 255))
    db = ImageDraw.Draw(bar)
    db.text((4, 2), title, fill=(0, 0, 0))
    db.text((4, 14), f"step {k}/{n_steps}   t {env.t:6.1f} s   coverage {env.coverage * 100:5.1f} %   "
                     f"off the test path {dev:.2f} m", fill=(0, 0, 0))
    out = Image.new("RGB", (W, img.height + bar.height), (140, 140, 140))
    out.paste(bar, (0, 0))
    out.paste(img, ((W - img.width) // 2, bar.height))
    return out


# ------------------------------------------------------------------ replay
def replay(csv_path, args):
    rows = read_csv(csv_path)
    steps = steps_of(rows)
    idx = args.map_index if args.map_index is not None else map_index_of(csv_path)
    env = RoomExploreEnv(seed=args.seed, map_source="folder", map_folder=args.maps)
    env.reset(options={"map_index": idx})
    t0, x0, y0, th0, _ = rows[0]
    if math.hypot(env.x - x0, env.y - y0) > 0.05:
        print(f"!!! start pose of map {idx} ({env.x:.2f}, {env.y:.2f}) is not the CSV start ({x0:.2f}, {y0:.2f}) "
              f"- wrong map index?")
    every = args.every or max(1, math.ceil(len(steps) / args.max_frames))
    title = f"{os.path.basename(csv_path)}   map {idx} ({env.map_name})"
    frames = [frame(env, rows, 0.0, None, 0, len(steps), 0.0, args.scale, title)]
    devs, n_still, n_fallback, end = [], 0, 0, "trajectory finished"
    for i, (k, t_end, gx, gy, gth, sx, sy) in enumerate(steps):
        if math.hypot(gx - sx, gy - sy) < MOVE_EPS:
            a = HALF * G + HALF                       # "stay here" = illegal action (+invalid_wait), as in the test
            n_still += 1
            goal = None
        else:
            a = env.world_to_action(gx, gy)
            if a is None or not env.mask.flat[a]:
                a = nearest_legal(env, gx, gy)
                n_fallback += 1
            goal = (gx, gy)
        _, _, term, trunc, info = env.step(a if a is not None else HALF * G + HALF, goal_xy=goal)
        dev = math.hypot(env.x - gx, env.y - gy)
        devs.append(dev)
        if (i + 1) % every == 0 or i == len(steps) - 1 or term or trunc:
            frames.append(frame(env, rows, t_end, goal, k, len(steps), dev, args.scale, title))
        if term or trunc:
            end = "simulator: coverage goal reached" if term else "simulator: time limit"
            if i < len(steps) - 1:
                end += f" after step {k} (the test went on to step {len(steps)})"
            break
    frames += [frames[-1]] * int(args.fps * 2)          # hold the last frame 2 s
    out = args.out if args.out and not os.path.isdir(args.out) else os.path.join(
        args.out if args.out else os.path.dirname(os.path.abspath(csv_path)),
        os.path.splitext(os.path.basename(csv_path))[0] + ".gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0,
                   optimize=True)
    devs = np.array(devs) if devs else np.zeros(1)
    print(f"{os.path.basename(csv_path)}: map {idx}, {len(steps)} steps ({n_still} did not move, {n_fallback} goal "
          f"cells not legal in the replay -> nearest legal cell), {end}")
    print(f"    replay: t {env.t:.1f} s (test {rows[-1][0]:.1f} s), coverage {env.coverage * 100:.1f} %, "
          f"step end off the test pose: mean {devs.mean():.2f} m, max {devs.max():.2f} m")
    print(f"    GIF: {out} ({len(frames)} frames, every {every} step(s))")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="trajectory CSV, or a folder of them")
    ap.add_argument("--maps", default=os.path.join(HERE, "test_maps"), help="map folder (index.json + yaml/pgm)")
    ap.add_argument("--map-index", type=int, default=None, help="default: from the file name")
    ap.add_argument("--seed", type=int, default=0, help="simulator seed (LiDAR noise / drop-outs)")
    ap.add_argument("--out", default=None, help="GIF file (one CSV) or folder (default: next to the CSV)")
    ap.add_argument("--every", type=int, default=0, help="one frame every N RL steps (0 = auto, <= --max-frames)")
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--fps", type=float, default=8.0 / 1.5)
    ap.add_argument("--scale", type=int, default=2, help="pixels per 5 cm map cell")
    args = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(args.csv, "*.csv"))) if os.path.isdir(args.csv) else [args.csv]
    if not paths:
        raise SystemExit(f"no CSV in {args.csv}")
    for p in paths:
        replay(p, args)


if __name__ == "__main__":
    main()
