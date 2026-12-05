#!/usr/bin/env python3
"""
scan_stats.py - measure how the REAL LiDAR misses returns, to make the RL simulator realistic.

Idea: the SLAM map of an already-mapped room is used as the "answer". For every beam of every /scan we
ray-cast in the map from the LiDAR pose to get the EXPECTED distance (first wall cell) and the incidence
angle on that wall, and compare it with what the LiDAR really measured:
    return OK        |measured - expected| <= max(10 cm, 5 %)
    no return        measured = inf (bridge got nothing in that 1-degree bin)
    shorter / longer something not in the map (person, moved chair) or a map / pose error

How to use (real car):
  1. ros2 launch ./mapping.launch.py robot_ip:=192.168.1.158    and drive the room once (teleop or explore)
     until the map is complete and clean.
  2. python3 scan_stats.py      while you keep driving SLOWLY around the room for 3-5 minutes
     (different distances and angles to the walls). Ctrl-C stops and writes
        <final project>/experiments/scan_stats_<date>_<time>/
            beams.npz            every recorded beam (re-analysable)
            report.txt           tables: no-return rate vs distance / incidence angle, range noise, ...
            sim_params.json      suggested numbers for the simulator
            *.png                plots
  python3 scan_stats.py --analyze <folder or beams.npz>     re-run only the analysis (no ROS needed)

Limits: an object that NEVER returns (black sofa, glass) is also missing from the map, so it cannot be
measured this way; dark surfaces that return only sometimes ARE measured (per-surface no-return rate).
Beams are only used while the car drives slowly (fast turns smear the scan).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

EXP_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))
MAX_RANGE = 12.0
DIST_BINS = [0.15, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0]
INC_BINS = [0, 15, 30, 45, 60, 75, 90]
SURF_CELL = 0.10        # m: surface patches for the "does this spot ever return" analysis
MIN_LOOKS = 8           # a patch must be expected this many times to judge it


# =============================================================== map preparation + ray casting (pure numpy)
def prepare_map(grid, res):
    """grid: int8 [rows, cols] (-1 unknown, 0..100). Returns occ, unknown, outward wall normals (nx, ny)."""
    from scipy import ndimage
    occ = grid >= 65
    unk = grid < 0
    sm = ndimage.gaussian_filter(occ.astype(np.float32), 1.2)
    gy, gx = np.gradient(sm)                     # points INTO the wall (more occupied)
    nrm = np.hypot(gx, gy)
    with np.errstate(invalid="ignore", divide="ignore"):
        nx, ny = np.where(nrm > 1e-4, -gx / nrm, 0.0), np.where(nrm > 1e-4, -gy / nrm, 0.0)
    return occ, unk, nx.astype(np.float32), ny.astype(np.float32)


def raycast(occ, unk, nx, ny, res, ox, oy, x, y, ang, max_r=MAX_RANGE):
    """Expected first-wall distance for rays from (x, y) in world directions `ang` (radians, array).
    Returns r_exp (nan = no wall or unknown space first), incidence angle (deg), hit point (hx, hy)."""
    h, w = occ.shape
    steps = np.arange(0.02, max_r, res / 2.0, dtype=np.float32)            # half-cell steps
    dx, dy = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    px = x + dx[:, None] * steps[None, :]
    py = y + dy[:, None] * steps[None, :]
    c = np.floor((px - ox) / res).astype(np.int32)
    r = np.floor((py - oy) / res).astype(np.int32)
    inside = (c >= 0) & (c < w) & (r >= 0) & (r < h)
    cc, rr = np.clip(c, 0, w - 1), np.clip(r, 0, h - 1)
    is_occ = occ[rr, cc] & inside
    is_unk = unk[rr, cc] | ~inside
    S = len(steps)
    first_occ = np.where(is_occ.any(1), is_occ.argmax(1), S)
    first_unk = np.where(is_unk.any(1), is_unk.argmax(1), S)
    valid = (first_occ < S) & (first_occ <= first_unk)
    k = np.minimum(first_occ, S - 1)
    idx = np.arange(len(ang))
    r_exp = np.where(valid, steps[k], np.nan)
    hr, hc = rr[idx, k], cc[idx, k]
    wnx, wny = nx[hr, hc], ny[hr, hc]
    cos_i = -(wnx * dx + wny * dy)                                          # 1 = hits the wall head-on
    inc = np.where(valid & (np.hypot(wnx, wny) > 0.5), np.degrees(np.arccos(np.clip(cos_i, -1, 1))), np.nan)
    hx = np.where(valid, px[idx, k], np.nan)
    hy = np.where(valid, py[idx, k], np.nan)
    return r_exp, inc, hx, hy


# =============================================================== analysis (no ROS)
def classify(r, r_exp):
    tol = np.maximum(0.10, 0.05 * r_exp)
    miss = ~np.isfinite(r)
    hit = ~miss & (np.abs(r - r_exp) <= tol)
    short = ~miss & (r < r_exp - tol)
    long_ = ~miss & (r > r_exp + tol)
    return miss, hit, short, long_


def analyze(path):
    npz = path if path.endswith(".npz") else os.path.join(path, "beams.npz")
    out = os.path.dirname(os.path.abspath(npz))
    d = np.load(npz)
    ok = np.isfinite(d["r_exp"]) & (d["r_exp"] >= 0.15)
    r, re, inc, it = d["r"][ok], d["r_exp"][ok], d["inc_deg"][ok], d["intensity"][ok]
    hx, hy = d["hx"][ok], d["hy"][ok]
    miss, hit, short, long_ = classify(r, re)
    L = []
    L.append(f"scans used: {int(d['n_scans'])}, beams with a known wall in the map: {len(r)}")
    L.append(f"return OK {hit.mean():.1%}   NO RETURN {miss.mean():.1%}   shorter than map {short.mean():.1%}"
             f"   longer than map {long_.mean():.1%}")
    L.append("(shorter = something not in the map, e.g. a person or a moved chair; longer = map/pose error or gaps)")

    # --- no-return rate vs distance and vs incidence angle
    db = np.digitize(re, DIST_BINS) - 1
    L.append("\nNO-RETURN rate vs expected distance")
    dist_rows = []
    for i in range(len(DIST_BINS) - 1):
        m = db == i
        if m.sum() >= 30:
            dist_rows.append([DIST_BINS[i], DIST_BINS[i + 1], int(m.sum()), float(miss[m].mean())])
            L.append(f"  {DIST_BINS[i]:5.2f} - {DIST_BINS[i + 1]:5.2f} m   n = {m.sum():7d}   no return {miss[m].mean():6.1%}")
    ib = np.digitize(np.nan_to_num(inc, nan=-1), INC_BINS) - 1
    L.append("\nNO-RETURN rate vs incidence angle (0 = hits the wall head-on, 90 = grazing)")
    inc_rows = []
    for i in range(len(INC_BINS) - 1):
        m = (ib == i) & np.isfinite(inc)
        if m.sum() >= 30:
            inc_rows.append([INC_BINS[i], INC_BINS[i + 1], int(m.sum()), float(miss[m].mean())])
            L.append(f"  {INC_BINS[i]:3d} - {INC_BINS[i + 1]:3d} deg   n = {m.sum():7d}   no return {miss[m].mean():6.1%}")
    L.append("\nNO-RETURN rate, distance (rows) x incidence (columns)")
    L.append("              " + "".join(f"{a:>3d}-{b:<3d}  " for a, b in zip(INC_BINS[:-1], INC_BINS[1:])))
    table = []
    for i in range(len(DIST_BINS) - 1):
        row, txt = [], f"  {DIST_BINS[i]:4.1f}-{DIST_BINS[i + 1]:4.1f} m "
        for j in range(len(INC_BINS) - 1):
            m = (db == i) & (ib == j) & np.isfinite(inc)
            v = float(miss[m].mean()) if m.sum() >= 30 else None
            row.append(v)
            txt += f"{v:7.1%}  " if v is not None else "     -   "
        table.append(row)
        L.append(txt)

    # --- range noise on good returns
    e = (r - re)[hit]
    L.append(f"\nRANGE ERROR on good returns (measured - map): mean {e.mean() * 100:+.1f} cm, std {e.std() * 100:.1f} cm")
    L.append("  (this includes the 5 cm map cells and the SLAM pose error, so the LiDAR itself is a bit better)")
    noise_rows = []
    for i in range(len(DIST_BINS) - 1):
        m = hit & (db == i)
        if m.sum() >= 30:
            ee = (r - re)[m]
            noise_rows.append([DIST_BINS[i], DIST_BINS[i + 1], float(ee.mean()), float(ee.std())])
            L.append(f"  {DIST_BINS[i]:5.2f} - {DIST_BINS[i + 1]:5.2f} m   mean {ee.mean() * 100:+5.1f} cm   std {ee.std() * 100:4.1f} cm")

    # --- intensity of good returns vs distance
    L.append("\nINTENSITY of good returns (LD19 0-255) vs distance")
    for i in range(len(DIST_BINS) - 1):
        m = hit & (db == i)
        if m.sum() >= 30:
            L.append(f"  {DIST_BINS[i]:5.2f} - {DIST_BINS[i + 1]:5.2f} m   median {np.median(it[m]):5.0f}   "
                     f"10 % lowest below {np.percentile(it[m], 10):5.0f}")

    # --- persistence: does the SAME spot keep missing? (dark / shiny surfaces)
    q = np.stack([np.round(hx / SURF_CELL), np.round(hy / SURF_CELL)], 1).astype(np.int64)
    keys, inv, counts = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    miss_per = np.bincount(inv, weights=miss.astype(float)) / counts
    judged = counts >= MIN_LOOKS
    rates = miss_per[judged]
    if len(rates):
        dark = float((rates > 0.8).mean())
        partly = float(((rates > 0.3) & (rates <= 0.8)).mean())
        normal_cells = judged & (miss_per <= 0.3)
        good_beams = normal_cells[inv] & (re < 3.0) & (np.nan_to_num(inc, nan=90) < 45)
        p_iid = float(miss[good_beams].mean()) if good_beams.sum() > 50 else float("nan")
        L.append(f"\nSURFACE PATCHES ({SURF_CELL * 100:.0f} cm, looked at >= {MIN_LOOKS} times): {len(rates)}")
        L.append(f"  almost never return (> 80 % missing):  {dark:.1%}   <- 'dark' surfaces in the simulator")
        L.append(f"  often missing (30-80 %):               {partly:.1%}")
        L.append(f"  random miss on normal surfaces (< 3 m, < 45 deg): {p_iid:.1%}   <- per-beam random drop")
    else:
        dark = partly = p_iid = float("nan")
        L.append("\nnot enough repeated looks at the same spots for the persistence analysis (drive longer)")

    params = {
        "comment": "measured on the real LD19 + car_bridge (360 bins). Use as the centre of domain randomisation.",
        "beams": 360, "range_min": 0.12, "range_max": MAX_RANGE,
        "p_random_drop": p_iid,
        "dark_surface_fraction": dark, "partly_dark_fraction": partly,
        "no_return_vs_distance": dist_rows,
        "no_return_vs_incidence_deg": inc_rows,
        "no_return_table": {"dist_bins": DIST_BINS, "inc_bins": INC_BINS, "rate": table},
        "range_noise_vs_distance_m": noise_rows,
        "short_return_rate": float(short.mean()),
    }
    with open(os.path.join(out, "sim_params.json"), "w") as f:
        json.dump(params, f, indent=1)
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    plots(out, re, inc, miss, hit, r, it, rates)
    print(f"\nwritten: {out}/report.txt, sim_params.json, *.png")


def plots(out, re, inc, miss, hit, r, it, rates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    db = np.digitize(re, DIST_BINS) - 1
    xs, ys = [], []
    for i in range(len(DIST_BINS) - 1):
        m = db == i
        if m.sum() >= 30:
            xs.append((DIST_BINS[i] + DIST_BINS[i + 1]) / 2); ys.append(miss[m].mean() * 100)
    ax[0, 0].plot(xs, ys, "o-"); ax[0, 0].set_xlabel("expected distance (m)"); ax[0, 0].set_ylabel("no return (%)")
    ax[0, 0].set_title("no-return rate vs distance"); ax[0, 0].grid(alpha=.3)
    ib = np.digitize(np.nan_to_num(inc, nan=-1), INC_BINS) - 1
    xs, ys = [], []
    for i in range(len(INC_BINS) - 1):
        m = (ib == i) & np.isfinite(inc)
        if m.sum() >= 30:
            xs.append((INC_BINS[i] + INC_BINS[i + 1]) / 2); ys.append(miss[m].mean() * 100)
    ax[0, 1].plot(xs, ys, "o-", color="C1"); ax[0, 1].set_xlabel("incidence angle (deg, 90 = grazing)")
    ax[0, 1].set_ylabel("no return (%)"); ax[0, 1].set_title("no-return rate vs incidence"); ax[0, 1].grid(alpha=.3)
    e = (r - re)[hit] * 100
    ax[1, 0].hist(e, bins=60, color="C2"); ax[1, 0].set_xlabel("measured - map (cm)")
    ax[1, 0].set_title(f"range error on good returns (std {e.std():.1f} cm)")
    if len(rates):
        ax[1, 1].hist(rates * 100, bins=20, color="C3")
    ax[1, 1].set_xlabel("no return (%) per 10 cm surface patch"); ax[1, 1].set_ylabel("patches")
    ax[1, 1].set_title("same spot keeps missing? (right side = dark surfaces)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "scan_stats.png"), dpi=100); plt.close(fig)


# =============================================================== recording (ROS)
def record(args):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import OccupancyGrid, Odometry
    from tf2_ros import Buffer, TransformListener

    def yaw_of(q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    class Recorder(Node):
        def __init__(self):
            super().__init__("scan_stats")
            mq = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(OccupancyGrid, "map", self.on_map, mq)
            self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
            self.create_subscription(Odometry, "odom", self.on_odom, 20)
            self.tfb = Buffer()
            self.tfl = TransformListener(self.tfb, self)
            self.map_msg, self.prep, self.v, self.w = None, None, 0.0, 0.0
            self.cols = {k: [] for k in ("r", "r_exp", "inc_deg", "intensity", "hx", "hy", "beam", "v", "w", "t")}
            self.n_scans = self.n_seen = 0
            self.t0 = time.time()
            self.create_timer(5.0, self.status)
            self.get_logger().info("recording - keep driving slowly around the mapped room, Ctrl-C to stop")

        def on_map(self, m):
            self.map_msg, self.prep = m, None

        def on_odom(self, m):
            self.v, self.w = m.twist.twist.linear.x, m.twist.twist.angular.z

        def on_scan(self, s):
            self.n_seen += 1
            if self.n_seen % args.every or self.map_msg is None:
                return
            if abs(self.w) > args.max_turn or abs(self.v) > args.max_speed:
                return
            try:
                t = self.tfb.lookup_transform("map", s.header.frame_id, rclpy.time.Time()).transform
            except Exception:
                return
            m = self.map_msg
            if self.prep is None:
                g = np.asarray(m.data, np.int8).reshape(m.info.height, m.info.width)
                self.prep = prepare_map(g, m.info.resolution)
            occ, unk, nx, ny = self.prep
            n = len(s.ranges)
            beam_ang = s.angle_min + np.arange(n) * s.angle_increment
            yaw = yaw_of(t.rotation)
            r_exp, inc, hx, hy = raycast(occ, unk, nx, ny, m.info.resolution, m.info.origin.position.x,
                                         m.info.origin.position.y, t.translation.x, t.translation.y, yaw + beam_ang)
            r = np.asarray(s.ranges, np.float32)
            r[~np.isfinite(r)] = np.nan
            it = np.asarray(s.intensities, np.float32) if len(s.intensities) == n else np.zeros(n, np.float32)
            c = self.cols
            c["r"].append(r); c["r_exp"].append(r_exp.astype(np.float32)); c["inc_deg"].append(inc.astype(np.float32))
            c["intensity"].append(it); c["hx"].append(hx.astype(np.float32)); c["hy"].append(hy.astype(np.float32))
            c["beam"].append(np.arange(n, dtype=np.int16)); c["v"].append(np.full(n, self.v, np.float32))
            c["w"].append(np.full(n, self.w, np.float32)); c["t"].append(np.full(n, time.time() - self.t0, np.float32))
            self.n_scans += 1

        def status(self):
            if not self.n_scans:
                self.get_logger().info("waiting for /map, /scan and TF (and for the car to drive slowly)")
                return
            r = np.concatenate(self.cols["r"][-50:]); re = np.concatenate(self.cols["r_exp"][-50:])
            ok = np.isfinite(re)
            self.get_logger().info(f"{self.n_scans} scans recorded, recent no-return rate "
                                   f"{np.mean(~np.isfinite(r[ok])):.1%} on {ok.sum()} beams with a known wall")

        def save(self):
            if not self.n_scans:
                print("nothing recorded"); return None
            out = os.path.join(args.out, time.strftime("scan_stats_%Y%m%d_%H%M%S"))
            os.makedirs(out, exist_ok=True)
            arr = {k: np.concatenate(v) for k, v in self.cols.items()}
            np.savez_compressed(os.path.join(out, "beams.npz"), n_scans=self.n_scans, **arr)
            print(f"saved {self.n_scans} scans to {out}/beams.npz")
            return out

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Recorder()
    t_end = time.time() + args.duration if args.duration > 0 else None
    try:
        while rclpy.ok() and (t_end is None or time.time() < t_end):
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    out = node.save()
    node.destroy_node()
    rclpy.try_shutdown()
    if out:
        analyze(out)


def main():
    ap = argparse.ArgumentParser(description="measure LiDAR no-return statistics against the SLAM map")
    ap.add_argument("--analyze", metavar="PATH", help="analyse a saved folder / beams.npz (no ROS)")
    ap.add_argument("--out", default=EXP_DIR, help="where to save (default: final project/experiments)")
    ap.add_argument("--duration", type=float, default=0, help="stop after this many seconds (0 = Ctrl-C)")
    ap.add_argument("--every", type=int, default=2, help="use every N-th scan (default 2 = 5 Hz)")
    ap.add_argument("--max-speed", type=float, default=0.30, help="skip scans while driving faster (m/s)")
    ap.add_argument("--max-turn", type=float, default=0.5, help="skip scans while turning faster (rad/s)")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.analyze)
    else:
        record(args)


if __name__ == "__main__":
    main()
