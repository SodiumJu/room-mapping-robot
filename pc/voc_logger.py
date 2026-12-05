#!/usr/bin/env python3
"""
voc_logger.py - record the SGP40 VOC readings together with the car's position on the SLAM map,
and draw a VOC map when you stop it.

Needs mapping.launch.py running (car_bridge publishes /voc_raw, about once a second).
Run it next to explore_frontier / car_agent / teleop:
    python3 voc_logger.py                        # Ctrl-C to stop -> saves everything below
    python3 voc_logger.py --render <folder>      # draw the pictures again from a saved folder
    python3 voc_logger.py --selftest             # draw pictures from made-up data (no car needed)

Output: final project/experiments/voc_<date>_<time>/
    voc.csv        one row per reading: t_s, x, y, yaw (map frame), sraw, voc_rise
    map.pgm/.yaml  the SLAM map when you stopped (ROS map_server format, like explore_frontier)
    voc_map.png    the map with the VOC rise averaged on a 0.25 m grid, plus the route
    voc_time.png   the raw signal over time
    summary.txt
About the numbers: SRAW is the SGP40 raw signal and goes DOWN when there are more VOCs. voc_rise = baseline - sraw,
with baseline = median of the readings in the first --baseline-s seconds: 0 = like at the start, positive = more
VOCs than at the start. Let the sensor warm up for 1-2 minutes after switching the car on before you start.
"""
import argparse
import csv
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS_DIR = os.path.normpath(os.path.join(HERE, "..", "experiments"))
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # light -> dark


# ===================================================================================================  map files
def save_map(folder, g, res, ox, oy):
    """g: int8 occupancy [rows, cols], row 0 = y = origin. Writes map.pgm (P5) + map.yaml"""
    img = np.full(g.shape, 205, np.uint8)
    img[(g >= 0) & (g < 50)] = 254
    img[g >= 50] = 0
    img = img[::-1]                                   # PGM row 0 is the top
    with open(os.path.join(folder, "map.pgm"), "wb") as f:
        f.write(f"P5\n{g.shape[1]} {g.shape[0]}\n255\n".encode())
        f.write(img.tobytes())
    with open(os.path.join(folder, "map.yaml"), "w") as f:
        f.write(f"image: map.pgm\nmode: trinary\nresolution: {res}\norigin: [{ox}, {oy}, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")


def load_map(folder):
    """returns (cls [rows, cols] 0 unknown / 1 free / 2 wall, row 0 = y = origin, res, ox, oy) or None"""
    yp = os.path.join(folder, "map.yaml")
    if not os.path.exists(yp):
        return None
    y = {}
    for line in open(yp):
        if ":" in line:
            k, v = line.split(":", 1)
            y[k.strip()] = v.strip()
    res = float(y["resolution"])
    ox, oy = [float(v) for v in y["origin"].strip("[]").split(",")[:2]]
    raw = open(os.path.join(folder, y["image"]), "rb").read()
    tok, i = [], 0
    while len(tok) < 4:                               # P5 <w> <h> <max>
        while raw[i:i + 1].isspace():
            i += 1
        j = i
        while not raw[j:j + 1].isspace():
            j += 1
        tok.append(raw[i:j])
        i = j
    w, h = int(tok[1]), int(tok[2])
    img = np.frombuffer(raw[i + 1:i + 1 + w * h], np.uint8).reshape(h, w)[::-1]
    cls = np.zeros((h, w), np.uint8)
    cls[img > 250] = 1
    cls[img < 50] = 2
    return cls, res, ox, oy


# ===================================================================================================  pictures
def read_csv(folder):
    rows = []
    with open(os.path.join(folder, "voc.csv")) as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def baseline_of(rows, baseline_s):
    first = [r["sraw"] for r in rows if r["t_s"] <= baseline_s]
    if len(first) < 3:
        first = [r["sraw"] for r in rows[:5]]
    return float(np.median(first)) if first else 0.0


def render(folder, baseline_s=20.0, cell=0.25):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from matplotlib.patches import Patch

    rows = read_csv(folder)
    if not rows:
        print("no readings in voc.csv - nothing to draw")
        return
    base = baseline_of(rows, baseline_s)
    for r in rows:
        r["voc_rise"] = base - r["sraw"]

    # ---- average per grid cell
    cells = {}
    for r in rows:
        cells.setdefault((math.floor(r["x"] / cell), math.floor(r["y"] / cell)), []).append(r["voc_rise"])
    mean = {k: float(np.mean(v)) for k, v in cells.items()}
    vals = np.array(list(mean.values()))
    vmax = max(30.0, float(vals.max()) if len(vals) else 30.0)        # the strongest spot = darkest blue
    cmap = LinearSegmentedColormap.from_list("voc", SEQ_BLUE)

    ink, muted, surface = "#1f1f1f", "#6b6b6b", "#ffffff"
    fig, ax = plt.subplots(figsize=(9, 7), facecolor=surface)
    ax.set_facecolor(surface)
    m = load_map(folder)
    xs, ys = [r["x"] for r in rows], [r["y"] for r in rows]
    if m is not None:
        cls, res, ox, oy = m
        known = np.argwhere(cls > 0)
        r0, c0 = known.min(0) if len(known) else (0, 0)
        r1, c1 = known.max(0) + 1 if len(known) else cls.shape
        ext = (ox + c0 * res, ox + c1 * res, oy + r0 * res, oy + r1 * res)
        ax.imshow(cls[r0:r1, c0:c1], cmap=ListedColormap(["#ececec", "#ffffff", "#4a4a4a"]), vmin=0, vmax=2,
                  origin="lower", extent=ext, interpolation="nearest", zorder=0)
    else:
        ext = (min(xs) - 0.5, max(xs) + 0.5, min(ys) - 0.5, max(ys) + 0.5)
    for (ix, iy), v in mean.items():
        ax.add_patch(plt.Rectangle((ix * cell, iy * cell), cell, cell, linewidth=0,
                                   facecolor=cmap(min(max(v, 0.0), vmax) / vmax), alpha=0.9, zorder=2))
    ax.plot(xs, ys, color="#9a9a9a", lw=1.0, zorder=3)
    ax.plot(xs[0], ys[0], "o", ms=8, color=surface, mec=ink, mew=1.5, zorder=4)
    kmax = max(mean, key=mean.get)
    ax.annotate(f"max +{mean[kmax]:.0f}", ((kmax[0] + 0.5) * cell, (kmax[1] + 0.5) * cell),
                xytext=(8, 8), textcoords="offset points", color=ink, fontsize=9, zorder=5,
                arrowprops=dict(arrowstyle="-", color=muted, lw=0.8))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("VOC rise vs. start (SRAW ticks; higher = more VOCs)", color=ink)
    cb.outline.set_visible(False)
    ax.legend(handles=[Patch(color="#ffffff", ec="#bdbdbd", label="free"), Patch(color="#4a4a4a", label="wall"),
                       Patch(color="#ececec", label="unknown"),
                       plt.Line2D([], [], color="#9a9a9a", lw=1, label="route"),
                       plt.Line2D([], [], marker="o", ls="", color=surface, mec=ink, label="start")],
              loc="upper left", bbox_to_anchor=(1.18, 1.0), frameon=False, fontsize=8)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color=ink)
    ax.set_ylabel("y (m)", color=ink)
    ax.tick_params(colors=muted)
    for s in ax.spines.values():
        s.set_color("#d0d0d0")
    ax.grid(color="#e0e0e0", lw=0.5, zorder=1)
    ax.set_title(f"VOC map  -  {len(rows)} readings, {cell:.2f} m cells, baseline SRAW {base:.0f}", color=ink)
    fig.savefig(os.path.join(folder, "voc_map.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- raw signal over time
    fig, ax = plt.subplots(figsize=(9, 3.2), facecolor=surface)
    t = [r["t_s"] for r in rows]
    ax.plot(t, [r["sraw"] for r in rows], color="#2370cd", lw=2)
    ax.axhline(base, color=muted, lw=1, ls="--")
    ax.text(t[-1], base, " baseline", va="bottom", ha="right", color=muted, fontsize=8)
    ax.set_xlabel("time (s)", color=ink)
    ax.set_ylabel("SRAW (lower = more VOCs)", color=ink)
    ax.tick_params(colors=muted)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e0e0e0", lw=0.5)
    ax.set_title("SGP40 raw signal", color=ink)
    fig.savefig(os.path.join(folder, "voc_time.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    best = max(rows, key=lambda r: r["voc_rise"])
    txt = (f"readings: {len(rows)} over {t[-1] - t[0]:.0f} s\n"
           f"baseline SRAW (median of the first {baseline_s:.0f} s): {base:.0f}\n"
           f"highest VOC: SRAW {best['sraw']:.0f} (rise +{best['voc_rise']:.0f}) at x {best['x']:+.2f}, "
           f"y {best['y']:+.2f} m, t {best['t_s']:.0f} s\n"
           f"grid: {cell:.2f} m cells, {len(mean)} cells visited\n")
    open(os.path.join(folder, "summary.txt"), "w").write(txt)
    print(txt + f"pictures: {os.path.join(folder, 'voc_map.png')}, voc_time.png")


# ===================================================================================================  recording
def record(a):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from nav_msgs.msg import OccupancyGrid
    from std_msgs.msg import UInt16
    from tf2_ros import Buffer, TransformListener

    folder = os.path.join(a.save_dir, time.strftime("voc_%Y%m%d_%H%M%S"))
    os.makedirs(folder, exist_ok=True)

    class Logger(Node):
        def __init__(self):
            super().__init__("voc_logger")
            self.tfb = Buffer()
            TransformListener(self.tfb, self)
            self.create_subscription(UInt16, "voc_raw", self.on_voc, 10)
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(OccupancyGrid, "map", self.on_map, qos)
            self.map = None
            self.f = open(os.path.join(folder, "voc.csv"), "w", newline="")
            self.w = csv.writer(self.f)
            self.w.writerow(["t_s", "x", "y", "yaw", "sraw"])
            self.t0 = None
            self.n = self.n_nopose = 0
            self.base = []
            self.create_timer(10.0, self.status)

        def on_map(self, m):
            self.map = m

        def pose(self):
            for frame in ("map", "odom"):
                try:
                    tf = self.tfb.lookup_transform(frame, "base_link", rclpy.time.Time()).transform
                    q = tf.rotation
                    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                    return tf.translation.x, tf.translation.y, yaw, frame
                except Exception:
                    continue
            return None

        def on_voc(self, m):
            t = time.time()
            if self.t0 is None:
                self.t0 = t
                self.get_logger().info(f"first VOC reading: SRAW {m.data}  (saving to {folder})")
            p = self.pose()
            if p is None:
                self.n_nopose += 1
                return
            x, y, yaw, frame = p
            if frame != "map" and self.n_nopose == 0:
                self.get_logger().warn("no SLAM map yet: using odom positions for now")
            self.w.writerow([f"{t - self.t0:.2f}", f"{x:.3f}", f"{y:.3f}", f"{yaw:.3f}", m.data])
            self.f.flush()
            self.n += 1
            if t - self.t0 <= a.baseline_s:
                self.base.append(m.data)

        def status(self):
            if self.n == 0:
                self.get_logger().warn("no VOC readings yet - is mapping.launch.py running, and does the car log "
                                       "'SGP40 OK'? (the bridge status line shows 'VOC -' when none arrive)")
                return
            b = float(np.median(self.base)) if self.base else float("nan")
            self.get_logger().info(f"{self.n} readings, baseline SRAW {b:.0f}"
                                   + (f", {self.n_nopose} skipped (no position)" if self.n_nopose else ""))

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Logger()
    node.get_logger().info("recording VOC + position, Ctrl-C to stop and draw the VOC map")
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        node.f.close()
        if node.map is not None:
            mi = node.map.info
            g = np.asarray(node.map.data, np.int8).reshape(mi.height, mi.width)
            save_map(folder, g, mi.resolution, mi.origin.position.x, mi.origin.position.y)
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except Exception:
            pass
    print(f"\nsaved in {folder}")
    if node.n:
        render(folder, a.baseline_s, a.cell)


def selftest(a):
    """made-up run: a 4 x 3 m room, the car drives a loop, an alcohol pad at (3.0, 2.2)"""
    folder = os.path.join(a.save_dir, "voc_selftest")
    os.makedirs(folder, exist_ok=True)
    res, ox, oy = 0.05, -0.5, -0.5
    g = np.full((80, 100), -1, np.int8)
    g[10:70, 10:90] = 0
    g[10:12, 10:90] = g[68:70, 10:90] = 100
    g[10:70, 10:12] = g[10:70, 88:90] = 100
    save_map(folder, g, res, ox, oy)
    rng = np.random.default_rng(0)
    with open(os.path.join(folder, "voc.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "x", "y", "yaw", "sraw"])
        for k in range(240):
            s = k / 240 * 2 * math.pi
            x, y = 1.75 + 1.3 * math.cos(s), 1.25 + 0.85 * math.sin(s)
            d = math.hypot(x - 3.0, y - 2.2)
            sraw = 31000 - 400 * math.exp(-d * d / 0.3) + rng.normal(0, 8) - 0.2 * k
            w.writerow([k, f"{x:.3f}", f"{y:.3f}", f"{s:.3f}", int(sraw)])
    render(folder, a.baseline_s, a.cell)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-dir", default=EXPERIMENTS_DIR)
    ap.add_argument("--baseline-s", type=float, default=20.0, help="baseline = median SRAW of the first N seconds")
    ap.add_argument("--cell", type=float, default=0.25, help="grid cell size of the VOC map (m)")
    ap.add_argument("--render", default=None, help="draw the pictures again from a saved voc_* folder")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(a)
    elif a.render:
        render(a.render, a.baseline_s, a.cell)
    else:
        record(a)
