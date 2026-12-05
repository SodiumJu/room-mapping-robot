#!/usr/bin/env python3
"""
rotation_test.py - do the LiDAR points drift when the car turns on the spot?  (gyro heading vs LiDAR)

Put the car in an open spot (at least 0.35 m free all round, walls / furniture within about 4 m), then
    ros2 launch ./mapping.launch.py robot_ip:=<car or relay IP> [robot_port:=9002] cmd_timeout:=0.5
    python3 rotation_test.py                      # ~2 min: 1 turn left + 1 turn right at each speed
    python3 rotation_test.py --speeds 0.3 0.6     # other turn commands (rad/s)
The car ONLY turns on the spot (it checks the LiDAR for room first). Ctrl-C stops it at once.

How it measures: the room does not move, so while the car turns on the spot every scan is just the scan from
before the turn, rotated. Matching them gives how far the car REALLY turned; the heading the bridge reports
(odom = gyro) is compared with it. The difference is split into
  * gyro scale : error that grows with the angle turned   -> a better gyro_scale for mapping.launch.py
  * time lag   : error that grows with the turn speed      -> the scan is older than its time stamp
  * smear      : how far the car turns DURING one scan     -> the points of one scan do not line up
Results go to  final project/experiments/rotation_test_<date_time>/ : report.txt, rotation_test.csv, .png
    python3 rotation_test.py --analyze <that folder>      # analyse a recording again
    python3 rotation_test.py --selftest                   # check the analysis on simulated data (no car)
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS_DIR = os.path.normpath(os.path.join(HERE, "..", "experiments"))


# =====================================================================================================  analysis
def match_rotation(ref, new, inc, guess, window=math.radians(25), step=math.radians(0.1)):
    """How far the car turned (rad, counter-clockwise) between scan `ref` and scan `new` (same room, same spot).
    Turning by D makes a feature at angle phi appear at phi - D, i.e. new(phi) = ref(phi + D).
    Searches D within guess +- window. Returns (D, mean range error in m, number of beams used)."""
    n = len(ref)
    idx = np.arange(n, dtype=float)
    best = (None, 9.0, 0)
    for d in np.arange(guess - window, guess + window + 1e-9, step):
        f = (idx + d / inc) % n
        i0 = np.floor(f).astype(int)
        i1 = (i0 + 1) % n
        w = f - i0
        r0, r1 = ref[i0], ref[i1]
        ok = np.isfinite(r0) & np.isfinite(r1) & np.isfinite(new) & (np.abs(r0 - r1) < 0.2)
        if ok.sum() < 60:
            continue
        rs = r0[ok] * (1 - w[ok]) + r1[ok] * w[ok]
        cost = float(np.mean(np.minimum(np.abs(new[ok] - rs), 0.3)))
        if cost < best[1]:
            best = (float(d), cost, int(ok.sum()))
    return best


def analyze(scans, odom, segments, gyro_scale=1.025):
    """scans: list of (t, ranges np.array, inc); odom: list of (t, yaw unwrapped);
    segments: list of dicts {w_cmd, dir, t_ref0, t_ref1 (still, before), t0, t1 (turning), t_end (still, after)}
    Returns (rows, summary)."""
    ot = np.array([o[0] for o in odom])
    oy = np.array([o[1] for o in odom])
    yaw_at = lambda t: float(np.interp(t, ot, oy))
    rate_at = lambda t: (yaw_at(t + 0.05) - yaw_at(t - 0.05)) / 0.10
    st = np.array([s[0] for s in scans])
    t_scan = float(np.median(np.diff(st))) if len(st) > 2 else 0.1
    rows = []
    for k, sg in enumerate(segments):
        ref_list = [s for s in scans if sg["t_ref0"] <= s[0] <= sg["t_ref1"]]
        if len(ref_list) < 3:
            continue
        stack = np.array([s[1] for s in ref_list], float)
        stack[~np.isfinite(stack)] = np.nan
        with np.errstate(all="ignore"):
            ref = np.nanmedian(stack, axis=0)
        ref[np.isnan(ref)] = np.inf
        inc = ref_list[0][2]
        yaw_ref = float(np.mean([yaw_at(s[0]) for s in ref_list]))
        for s in scans:
            if not (sg["t0"] <= s[0] <= sg["t_end"]):
                continue
            th_odom = yaw_at(s[0]) - yaw_ref
            d, cost, nb = match_rotation(ref, np.asarray(s[1], float), inc, th_odom)
            if d is None or cost > 0.08:
                continue
            rows.append({"seg": k, "w_cmd": sg["w_cmd"], "phase": "turn" if s[0] <= sg["t1"] else "still",
                         "t": s[0] - sg["t0"], "th_odom": th_odom, "th_lidar": d, "err": d - th_odom,
                         "rate": rate_at(s[0]), "cost": cost, "beams": nb})
    summ = {"scans_matched": len(rows), "scan_period_s": t_scan}
    turn = [r for r in rows if r["phase"] == "turn" and abs(r["rate"]) > 0.15]
    still = [r for r in rows if r["phase"] == "still"]
    # 1) gyro scale: after each full turn, standing still (no lag effect): err / angle
    per_seg = {}
    for r in still:
        per_seg.setdefault(r["seg"], []).append(r)
    scale_pts = [(np.median([r["err"] for r in v]), np.median([r["th_odom"] for r in v])) for v in per_seg.values()]
    scale_pts = [(e, a) for e, a in scale_pts if abs(a) > math.radians(90)]
    if scale_pts:
        a = float(np.median([e / a for e, a in scale_pts]))
        summ["scale_error"] = a                              # LiDAR turned (1 + a) x what the gyro said
        summ["gyro_scale_now"] = gyro_scale
        summ["gyro_scale_suggested"] = gyro_scale * (1 + a)
        summ["end_error_deg_per_turn"] = [math.degrees(e) * 2 * math.pi / a_ for e, a_ in scale_pts]
    # 2) lag: while turning, after removing the scale part, err = -lag * rate  (least squares, + offset)
    if len(turn) >= 8:
        a = summ.get("scale_error", 0.0)
        y = np.array([r["err"] - a * r["th_odom"] for r in turn])
        x = np.array([r["rate"] for r in turn])
        A = np.vstack([x, np.ones_like(x)]).T
        (b, c), *_ = np.linalg.lstsq(A, y, rcond=None)
        summ["lag_s"] = float(-b)
        summ["lag_fit_rms_deg"] = float(math.degrees(np.sqrt(np.mean((y - A @ np.array([b, c])) ** 2))))
    # 3) per commanded speed: real turn rate, smear within one scan, heading error while turning
    by_w = {}
    for r in turn:
        by_w.setdefault(r["w_cmd"], []).append(r)
    summ["speeds"] = []
    for w, v in sorted(by_w.items()):
        rate = float(np.median([abs(r["rate"]) for r in v]))
        summ["speeds"].append({"w_cmd": w, "real_rate": rate, "real_over_cmd": rate / w,
                               "smear_deg_per_scan": math.degrees(rate * t_scan),
                               "err_while_turning_deg": float(np.median([abs(math.degrees(r["err"])) for r in v]))})
    return rows, summ


def report_text(summ):
    L = ["rotation test: gyro heading (odom) vs how far the LiDAR scan really rotated", ""]
    L.append(f"scans matched: {summ['scans_matched']}, one scan takes {summ['scan_period_s'] * 1000:.0f} ms")
    if "scale_error" in summ:
        L.append("")
        L.append("1) gyro scale (standing still after a full turn):")
        for e in summ["end_error_deg_per_turn"]:
            L.append(f"     after one full turn the car really turned {e:+.1f} deg more than the gyro says")
        L.append(f"   -> the real turn is {100 * summ['scale_error']:+.1f} % compared with the gyro;  gyro_scale "
                 f"{summ['gyro_scale_now']:.3f} -> suggested {summ['gyro_scale_suggested']:.3f}")
    if "lag_s" in summ:
        L.append("")
        L.append(f"2) time lag: the scan is about {summ['lag_s'] * 1000:+.0f} ms older than its time stamp "
                 f"(fit rms {summ['lag_fit_rms_deg']:.1f} deg)")
    if summ.get("speeds"):
        L.append("")
        L.append("3) per turn command:")
        for s in summ["speeds"]:
            L.append(f"   cmd {s['w_cmd']:.2f} rad/s -> real {s['real_rate']:.2f} rad/s ({s['real_over_cmd']:.1f}x),"
                     f"  smear within one scan {s['smear_deg_per_scan']:.1f} deg,  heading error while turning "
                     f"{s['err_while_turning_deg']:.1f} deg")
    return "\n".join(L)


def save_results(folder, rows, summ, scans=None, odom=None, segments=None):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "rotation_test.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seg", "w_cmd", "phase", "t", "th_odom_deg", "th_lidar_deg", "err_deg", "rate", "cost", "beams"])
        for r in rows:
            w.writerow([r["seg"], r["w_cmd"], r["phase"], round(r["t"], 3), round(math.degrees(r["th_odom"]), 2),
                        round(math.degrees(r["th_lidar"]), 2), round(math.degrees(r["err"]), 2),
                        round(r["rate"], 3), round(r["cost"], 4), r["beams"]])
    json.dump(summ, open(os.path.join(folder, "summary.json"), "w"), indent=1)
    txt = report_text(summ)
    open(os.path.join(folder, "report.txt"), "w").write(txt + "\n")
    if scans is not None:                                   # raw recording, for --analyze later
        np.savez_compressed(os.path.join(folder, "recording.npz"),
                            st=np.array([s[0] for s in scans]), sr=np.array([s[1] for s in scans], float),
                            inc=scans[0][2], ot=np.array([o[0] for o in odom]), oy=np.array([o[1] for o in odom]),
                            segments=json.dumps(segments))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for k in sorted({r["seg"] for r in rows}):
            v = [r for r in rows if r["seg"] == k]
            lab = f"cmd {v[0]['w_cmd']:+.2f} rad/s" if v else ""
            ax[0].plot([r["t"] for r in v], [math.degrees(r["err"]) for r in v], ".-", ms=3, label=lab)
            ax[1].plot([math.degrees(r["rate"]) for r in v if r["phase"] == "turn"],
                       [math.degrees(r["err"]) for r in v if r["phase"] == "turn"], ".", ms=4)
        ax[0].set_xlabel("time since the turn started (s)")
        ax[0].set_ylabel("LiDAR - gyro heading (deg)")
        ax[0].set_title("heading error during and after each turn")
        ax[0].grid(alpha=0.3)
        ax[0].legend(fontsize=7)
        ax[1].set_xlabel("turn rate (deg/s)")
        ax[1].set_ylabel("LiDAR - gyro heading (deg)")
        ax[1].set_title("error vs turn rate (slope = time lag)")
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "rotation_test.png"), dpi=130)
        plt.close(fig)
    except Exception as e:
        print("plot skipped:", e)
    return txt


# =====================================================================================================  ROS part
def run_test(a):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan

    stamp = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9

    class Tester(Node):
        def __init__(self):
            super().__init__("rotation_test")
            self.pub = self.create_publisher(Twist, "cmd_vel", 10)
            self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
            self.create_subscription(Odometry, "odom", self.on_odom, 50)
            self.scans, self.odom = [], []
            self.yaw_prev, self.yaw_unw = None, 0.0
            self.plan = []
            for w in a.speeds:
                self.plan += [("still", a.still_s, 0.0), ("turn", 2 * math.pi, w), ("still", a.still_s, 0.0),
                              ("turn", 2 * math.pi, -w)]
            self.plan.append(("still", a.still_s, 0.0))
            self.i, self.t_phase, self.yaw0 = -1, None, None
            self.segments, self.cur = [], None
            self.done, self.aborted = False, ""
            self.create_timer(0.05, self.tick)

        def on_scan(self, m):
            r = np.array(m.ranges, float)
            r[(r <= m.range_min) | (r >= m.range_max)] = np.inf
            self.scans.append((stamp(m.header), r, m.angle_increment))

        def on_odom(self, m):
            q = m.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            if self.yaw_prev is not None:
                self.yaw_unw += (yaw - self.yaw_prev + math.pi) % (2 * math.pi) - math.pi
            self.yaw_prev = yaw
            self.odom.append((stamp(m.header), self.yaw_unw))

        def drive(self, w):
            t = Twist()
            t.angular.z = float(w)
            self.pub.publish(t)

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def room_ok(self):
            if not self.scans:
                return False
            r = self.scans[-1][1]
            close = r[np.isfinite(r) & (r < a.clearance)]
            if len(close):
                self.aborted = (f"something is {close.min():.2f} m from the LiDAR (need {a.clearance:.2f} m "
                                f"all round to turn on the spot safely)")
                return False
            return True

        def tick(self):
            if self.done:
                return
            t = self.now()
            if not self.odom or not self.scans:
                self.drive(0.0)
                return
            if self.i == -1 or self.phase_over(t):
                self.i += 1
                self.drive(0.0)
                if self.i >= len(self.plan):
                    self.done = True
                    return
                kind, amount, w = self.plan[self.i]
                if kind == "turn":
                    if not self.room_ok():
                        self.done = True
                        return
                    self.cur = {"w_cmd": abs(w), "dir": 1 if w > 0 else -1, "t_ref0": self.t_phase + 0.8,
                                "t_ref1": t, "t0": t}
                    self.get_logger().info(f"turning {'left' if w > 0 else 'right'} one full turn at {w:+.2f} rad/s")
                elif self.cur is not None:
                    self.cur["t1"] = t
                    self.cur["t_end"] = t + amount - 0.3
                    self.segments.append(self.cur)
                    self.cur = None
                self.t_phase, self.yaw0 = t, self.odom[-1][1]
            kind, amount, w = self.plan[self.i]
            if kind == "turn":
                if t - self.t_phase > 2 * math.pi / (0.5 * abs(w)) + 10:
                    self.aborted = "a turn took far too long (wheels stuck?)"
                    self.done = True
                    self.drive(0.0)
                    return
                self.drive(w)
            else:
                self.drive(0.0)

        def phase_over(self, t):
            kind, amount, w = self.plan[self.i]
            if kind == "still":
                return t - self.t_phase >= amount
            return abs(self.odom[-1][1] - self.yaw0) >= amount

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Tester()
    node.get_logger().info(f"rotation test: speeds {a.speeds} rad/s, {a.still_s:.0f} s still between turns. "
                           f"Ctrl-C stops the car.")
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, Exception) as e:
        node.aborted = node.aborted or f"stopped ({type(e).__name__})"
    finally:
        for _ in range(5):
            node.drive(0.0)
            time.sleep(0.02)
    if node.aborted:
        print("ABORTED:", node.aborted)
    scans, odom, segs = node.scans, node.odom, node.segments
    node.destroy_node()
    rclpy.try_shutdown()
    if not segs:
        print("no complete turn recorded - nothing to analyse")
        return
    folder = os.path.join(a.save_dir, time.strftime("rotation_test_%Y%m%d_%H%M%S"))
    rows, summ = analyze(scans, odom, segs, a.gyro_scale)
    print(save_results(folder, rows, summ, scans, odom, segs))
    print(f"\nsaved in {folder}")


def load_and_analyze(folder, gyro_scale):
    d = np.load(os.path.join(folder, "recording.npz"))
    scans = [(float(t), r, float(d["inc"])) for t, r in zip(d["st"], d["sr"])]
    odom = list(zip(d["ot"].tolist(), d["oy"].tolist()))
    segs = json.loads(str(d["segments"]))
    rows, summ = analyze(scans, odom, segs, gyro_scale)
    print(save_results(folder, rows, summ))


# =====================================================================================================  self-test
def selftest():
    """simulated car turning in a 4 x 3 m room with a box; the gyro says 4 % too little, the scan is 60 ms older
    than its stamp, LiDAR noise 2 cm + 1 %, 10 % of beams dropped -> the analysis should find those numbers"""
    rng = np.random.default_rng(0)
    walls = [((-1.0, -1.2), (3.0, -1.2)), ((3.0, -1.2), (3.0, 1.8)), ((3.0, 1.8), (-1.0, 1.8)),
             ((-1.0, 1.8), (-1.0, -1.2)), ((1.2, 0.5), (1.6, 0.5)), ((1.6, 0.5), (1.6, 0.9)),
             ((1.6, 0.9), (1.2, 0.9)), ((1.2, 0.9), (1.2, 0.5))]
    n, inc = 360, 2 * math.pi / 360

    def scan_at(yaw):
        r = np.full(n, np.inf)
        for i in range(n):
            a = -math.pi + i * inc + yaw
            dx, dy = math.cos(a), math.sin(a)
            best = np.inf
            for (x1, y1), (x2, y2) in walls:
                ex, ey = x2 - x1, y2 - y1
                den = dx * ey - dy * ex
                if abs(den) < 1e-12:
                    continue
                tt = (x1 * ey - y1 * ex) / den
                uu = (x1 * dy - y1 * dx) / den
                if tt > 0 and 0 <= uu <= 1:
                    best = min(best, tt)
            if np.isfinite(best) and rng.random() > 0.1:
                r[i] = best + rng.normal(0, 0.02 + 0.01 * best)
        return r

    true_scale, lag, period = 0.96, 0.060, 0.1        # gyro yaw = 0.96 x true yaw
    scans, odom, segs = [], [], []
    t, yaw = 0.0, 0.0

    def still(dur):
        nonlocal t
        t_end = t + dur
        while t < t_end:
            for k in range(5):
                odom.append((t + k * 0.02, true_scale * yaw))
            scans.append((t + period, scan_at(yaw), inc))    # stamp = end of the revolution
            t += period

    for w_real in (0.8, 1.6, -0.8, -1.6):
        t_ref0 = t + 0.3
        still(2.0)
        sg = {"w_cmd": abs(w_real) / 2.5, "dir": 1 if w_real > 0 else -1, "t_ref0": t_ref0, "t_ref1": t, "t0": t}
        turned = 0.0
        while abs(turned) < 2 * math.pi:
            for k in range(5):
                odom.append((t + k * 0.02, true_scale * (yaw + w_real * k * 0.02)))
            yaw_scan = yaw + w_real * (period - lag)        # the scan shows the car `lag` s before its stamp
            scans.append((t + period, scan_at(yaw_scan), inc))
            yaw += w_real * period
            turned += w_real * period
            t += period
        sg["t1"] = t
        still(2.0)
        sg["t_end"] = t - 0.3
        segs.append(sg)
    rows, summ = analyze(scans, odom, segs, gyro_scale=1.025)
    print(report_text(summ))
    exp_scale = 1 / true_scale - 1
    ok = abs(summ["scale_error"] - exp_scale) < 0.01 and abs(summ["lag_s"] - lag) < 0.02
    print(f"\nexpected: scale error {100 * exp_scale:+.1f} %, lag {lag * 1000:.0f} ms  ->  {'SELFTEST OK' if ok else 'SELFTEST FAILED'}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.3, 0.6, 0.9], help="turn commands, rad/s")
    ap.add_argument("--still-s", type=float, default=3.0, help="seconds standing still between turns")
    ap.add_argument("--clearance", type=float, default=0.35, help="m free all round needed to start a turn")
    ap.add_argument("--gyro-scale", type=float, default=1.025, help="gyro_scale used by the bridge now")
    ap.add_argument("--save-dir", default=EXPERIMENTS_DIR)
    ap.add_argument("--analyze", default=None, help="analyse a saved recording folder again")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.analyze:
        load_and_analyze(a.analyze, a.gyro_scale)
    else:
        run_test(a)
