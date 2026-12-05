#!/usr/bin/env python3
"""
voc_survey.py - after the rooms are explored: drive to points on a grid, stop at each one and measure the VOC level,
then draw a VOC map.

What is reused / new:
  * driving is explore_frontier's (this class INHERITS FrontierExplorer): path planning on the live SLAM map,
    pure pursuit, the live LiDAR safety check, escape moves, "no progress / blocked / bumped -> give up"
  * new here: WHERE to go (the grid points instead of open edges) and the stop-and-measure part

Points that are not visited ("skipped", shown as grey x in the picture):
  * closer than survey_wall_clear (0.30 m) to anything on the map
  * among furniture legs: >= 2 small separate obstacles (table / chair legs) within leg_radius (0.6 m)
  * no path there (too narrow, blocked), or the drive there was given up (blocked, stuck, bumped twice)

Run (mapping.launch.py running, the map of the rooms already built - e.g. right after explore_frontier, without
restarting the launch; car switched on >= 2 min before so the SGP40 is warm):
    python3 voc_survey.py
    python3 voc_survey.py --ros-args -p spacing:=0.5 -p measure_s:=10.0     # denser / shorter
    python3 voc_survey.py --render <folder>                                   # draw the pictures again
Ctrl-C stops early (everything measured so far is saved).

Each point: drive there, stop, wait until the reading is STEADY (the last stable_window = 10 s of readings vary by
at most stable_ticks = 6; at most max_settle = 30 s - the sensor needs up to a minute after moving into air that is
different, e.g. another room), then record measure_s (10 s); value = median SRAW.
The start point is measured first and again at the end (reference): the difference is the sensor drift, removed
linearly over time. Output in final project/experiments/voc_survey_<date>_<time>/:
    points.csv        every planned point: measured (median SRAW, spread, drift-corrected) or skipped + why
    readings.csv      every VOC reading with the car's position
    map.pgm/.yaml     the SLAM map at the end
    voc_survey.png    the map, the measured points (colour = VOC rise vs. the cleanest 10 % of the points, so 0 = the
                      cleanest places, never negative), skipped points, and a smooth
                      VOC map between the points (inverse-distance weighting, only on free space near the points)
    summary.txt
"""
import csv
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

POINT_COLS = ["idx", "kind", "target_x", "target_y", "x", "y", "status", "sraw", "spread", "n", "t_s", "wait_s",
              "settled", "sraw_corr", "voc_rise"]


# =====================================================================================================  picture
def render(folder, cell_idw=0.05, reach=1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap
    from voc_logger import load_map, SEQ_BLUE

    rows = list(csv.DictReader(open(os.path.join(folder, "points.csv"))))
    num = lambda r, k: float(r[k]) if r.get(k) not in (None, "", "nan") else float("nan")
    meas = [r for r in rows if r["status"] == "measured" and not math.isnan(num(r, "sraw"))]
    skip = [r for r in rows if r["status"].startswith("skipped")]
    if not meas:
        print("no measured points - nothing to draw")
        return
    refs = [r for r in meas if r["kind"] == "ref"]
    first = refs[0] if refs else meas[0]
    t0, s0 = num(first, "t_s"), num(first, "sraw")
    drift = 0.0
    if len(refs) >= 2 and num(refs[-1], "t_s") > t0:
        drift = (num(refs[-1], "sraw") - s0) / (num(refs[-1], "t_s") - t0)     # SRAW ticks per second
    for r in meas:
        r["sraw_corr"] = num(r, "sraw") - drift * (num(r, "t_s") - t0)
    # zero = the cleanest places: the mean of the highest 10 % (at least 1) of the drift-corrected SRAW values
    # (a mean, not the single highest value, so one odd reading does not shift the whole map). Lower SRAW = more VOCs.
    corr = sorted((r["sraw_corr"] for r in meas), reverse=True)
    k_clean = max(1, int(math.ceil(0.1 * len(corr))))
    base = float(np.mean(corr[:k_clean]))
    for r in meas:
        r["voc_rise"] = max(0.0, base - r["sraw_corr"])
    # write the corrected values back
    for r in rows:
        if r["status"] != "measured" or math.isnan(num(r, "sraw")):
            r["sraw_corr"] = r["voc_rise"] = ""
    with open(os.path.join(folder, "points.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=POINT_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.1f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in POINT_COLS})

    vals = np.array([r["voc_rise"] for r in meas if r["kind"] == "point"] or [0.0])
    vmax = max(30.0, float(np.nanmax(vals)))
    cmap = LinearSegmentedColormap.from_list("voc", SEQ_BLUE)
    ink, muted, surface = "#1f1f1f", "#6b6b6b", "#ffffff"
    fig, ax = plt.subplots(figsize=(9, 7), facecolor=surface)
    ax.set_facecolor(surface)
    m = load_map(folder)
    px = np.array([float(r["x"]) for r in meas])
    py = np.array([float(r["y"]) for r in meas])
    pv = np.array([r["voc_rise"] for r in meas])
    if m is not None:
        cls, res, ox, oy = m
        known = np.argwhere(cls > 0)
        r0, c0 = known.min(0)
        r1, c1 = known.max(0) + 1
        ext = (ox + c0 * res, ox + c1 * res, oy + r0 * res, oy + r1 * res)
        sub = cls[r0:r1, c0:c1]
        ax.imshow(sub, cmap=ListedColormap(["#ececec", "#ffffff", "#4a4a4a"]), vmin=0, vmax=2, origin="lower",
                  extent=ext, interpolation="nearest", zorder=0)
        # smooth VOC map between the points: inverse-distance weighting on free cells within `reach` of a point
        gy, gx = np.mgrid[r0:r1, c0:c1]
        cx, cy = ox + (gx + 0.5) * res, oy + (gy + 0.5) * res
        d2 = (cx[..., None] - px) ** 2 + (cy[..., None] - py) ** 2
        wgt = 1.0 / np.maximum(d2, 0.01)
        idw = (wgt * pv).sum(-1) / wgt.sum(-1)
        show = (sub == 1) & (d2.min(-1) <= reach * reach)
        rgba = cmap(np.clip(idw / vmax, 0, 1))
        rgba[..., 3] = np.where(show, 0.75, 0.0)
        ax.imshow(rgba, origin="lower", extent=ext, interpolation="bilinear", zorder=1)
    else:
        ext = (px.min() - 1, px.max() + 1, py.min() - 1, py.max() + 1)
    pts = [r for r in meas if r["kind"] == "point"]
    ax.scatter([float(r["x"]) for r in pts], [float(r["y"]) for r in pts],
               c=[cmap(min(max(r["voc_rise"], 0), vmax) / vmax) for r in pts], s=60, edgecolors="#6b6b6b",
               linewidths=1, zorder=3)
    for r in refs[:1]:
        ax.plot(float(r["x"]), float(r["y"]), "o", ms=10, color=surface, mec=ink, mew=1.5, zorder=4)
    if skip:
        ax.plot([float(r["target_x"]) for r in skip], [float(r["target_y"]) for r in skip], "x", ms=6,
                color="#8a8a8a", mew=1.5, zorder=3)
    top = max(pts, key=lambda r: r["voc_rise"]) if pts else None
    if top is not None:
        ax.annotate(f"+{top['voc_rise']:.0f}", (float(top["x"]), float(top["y"])), xytext=(9, 9),
                    textcoords="offset points", color=ink, fontsize=9, zorder=5)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("VOC rise vs. the cleanest places (SRAW ticks; higher = more VOCs)", color=ink)
    cb.outline.set_visible(False)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color="#338ced", mec="#6b6b6b", ms=8,
                                  label="measured point"),
                       plt.Line2D([], [], marker="x", ls="", color="#8a8a8a", mew=1.5, label="skipped"),
                       plt.Line2D([], [], marker="o", ls="", color=surface, mec=ink, label="start / reference")],
              loc="upper left", bbox_to_anchor=(1.18, 1.0), frameon=False, fontsize=8)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color=ink)
    ax.set_ylabel("y (m)", color=ink)
    ax.tick_params(colors=muted)
    for s in ax.spines.values():
        s.set_color("#d0d0d0")
    ax.set_title(f"VOC survey  -  {len(pts)} points measured, {len(skip)} skipped", color=ink)
    fig.savefig(os.path.join(folder, "voc_survey.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    reasons = {}
    for r in skip:
        reasons[r["status"]] = reasons.get(r["status"], 0) + 1
    txt = [f"measured points: {len(pts)} (+ {len(refs)} reference measurements at the start point)",
           f"skipped points: {len(skip)}" + "".join(f"\n    {n} x {k}" for k, n in reasons.items()),
           f"reference SRAW at the start: {s0:.0f}",
           f"zero level (cleanest {k_clean} of {len(corr)} measurements, mean SRAW after drift removal): {base:.0f}",
           f"points where the reading was not steady within the wait limit: "
           f"{sum(1 for r in meas if r.get('settled') == '0')}",
           f"sensor drift (start -> end reference): {drift * 60:+.1f} ticks / min (removed)" if len(refs) >= 2
           else "no end reference measurement -> drift not removed"]
    if top is not None:
        txt.append(f"highest VOC: rise +{top['voc_rise']:.0f} at x {float(top['x']):+.2f}, y {float(top['y']):+.2f} m")
    txt = "\n".join(txt)
    open(os.path.join(folder, "summary.txt"), "w").write(txt + "\n")
    print(txt + f"\npicture: {os.path.join(folder, 'voc_survey.png')}")


# =====================================================================================================  survey node
def make_survey_class():
    import rclpy
    from scipy import ndimage
    from std_msgs.msg import UInt16
    import explore_frontier as ef
    from voc_logger import save_map

    class VocSurvey(ef.FrontierExplorer):
        def __init__(self):
            super().__init__()                         # all of explore_frontier's driving parameters still work
            p = lambda n, d: self.declare_parameter(n, d).value
            self.spacing = p("spacing", 1.0)           # m between survey points
            self.wall_clear = p("survey_wall_clear", 0.30)   # m: points closer than this to anything are skipped
            self.leg_radius = p("leg_radius", 0.6)     # m: >= 2 small obstacles this close -> furniture legs, skip
            self.leg_max_area = p("leg_max_area", 0.04)      # m2: obstacles smaller than this count as "legs"
            # after stopping, wait until the reading is steady: the last stable_window seconds vary by at most
            # stable_ticks (the sensor needs up to ~1 min after moving into different air), at most max_settle s
            self.stable_window = p("stable_window", 10.0)    # s
            self.stable_ticks = p("stable_ticks", 6.0)       # SRAW ticks (noise is ~ +-5)
            self.max_settle = p("max_settle", 30.0)          # s
            self.settle_buf, self.rec_start, self.settled = [], None, False
            self.measure_s = p("measure_s", 10.0)      # s: then record this long; value = median
            self.max_time = p("survey_max_time", 3600.0)     # s (explore_frontier's max_time is for exploring)
            # IMU bump detection (inherited from explore_frontier) is OFF here until its threshold is tuned on the
            # real car: false bumps put "virtual obstacles" next to the car and it could not move any more
            if not p("use_bump", False):
                self.bump_accel = 1e9
            self.stuck_pose, self.stuck_n = None, 0    # where the last "blocked" happened, how often in a row
            self.paused = None                         # (x, y) where the survey paused because the car is stuck
            self.t_pause_msg = 0.0
            self.last_skip = None                      # (result row, idx) of the last skipped point (to undo)
            self.folder = os.path.join(ef.EXPERIMENTS_DIR, time.strftime("voc_survey_%Y%m%d_%H%M%S"))
            os.makedirs(self.folder, exist_ok=True)
            self.rf = open(os.path.join(self.folder, "readings.csv"), "w", newline="")
            self.rw = csv.writer(self.rf)
            self.rw.writerow(["t_s", "x", "y", "sraw", "point_idx", "phase"])
            self.create_subscription(UInt16, "voc_raw", self.on_voc, 20)
            self.points = None                         # [(kind, x, y)]
            self.results = []                          # rows for points.csv
            self.idx, self.cur, self.cur_state = 0, None, None
            self.measuring = None                      # start time of the current measurement
            self.samples = []
            self.t_start = None
            self.last_voc_t = -1e9
            self.get_logger().info(f"VOC survey: points every {self.spacing:.2f} m, measure "
                                   f"until steady (max {self.max_settle:.0f} s) + {self.measure_s:.0f} s each. "
                                   f"Saving to {self.folder}")

        # ---------- VOC readings
        def on_voc(self, m):
            t = self.now()
            self.last_voc_t = t
            if self.t_start is None:
                self.t_start = t
            pose = self.pose()
            x, y = (pose[0], pose[1]) if pose else (float("nan"), float("nan"))
            phase = "drive"
            if self.measuring is not None:
                if self.rec_start is None:                     # waiting for a steady reading
                    phase = "settle"
                    self.settle_buf.append((t, m.data))
                    waited = t - self.measuring
                    win = [v for tt, v in self.settle_buf if tt >= t - self.stable_window]
                    steady = (waited >= self.stable_window and len(win) >= 0.7 * self.stable_window
                              and max(win) - min(win) <= self.stable_ticks)
                    if steady or waited >= self.max_settle:
                        self.rec_start, self.settled = t, steady
                        self.get_logger().info(
                            f"  reading {'steady' if steady else 'NOT steady yet'} after {waited:.0f} s "
                            f"(last {self.stable_window:.0f} s: {min(win)}..{max(win)}) -> recording")
                else:
                    self.samples.append(m.data)
                    phase = "record"
            self.rw.writerow([f"{t - self.t_start:.2f}", f"{x:.3f}", f"{y:.3f}", m.data,
                              self.idx if self.cur else "", phase])
            self.rf.flush()

        # ---------- where to measure
        def make_points(self, x, y):
            mm = self.map
            res, h, w = mm.info.resolution, mm.info.height, mm.info.width
            ox, oy = mm.info.origin.position.x, mm.info.origin.position.y
            g = np.asarray(mm.data, np.int8).reshape(h, w)
            occ = g >= 50
            free = (g >= 0) & (g < 50)
            need = int(math.ceil(self.wall_clear / res))
            lvl = ef.clearance_levels(occ, need + 6)
            rh = max(1, int(self.radius / res + 1e-6))
            # only the free space connected to the car (the planner's "passable" cells)
            lab, _ = ndimage.label(free & (lvl > rh), structure=np.ones((3, 3)))
            sr, sc = int((y - oy) / res), int((x - ox) / res)
            near = lab[max(0, sr - 6):sr + 7, max(0, sc - 6):sc + 7]
            ids = near[near > 0]
            if len(ids) == 0:
                self.get_logger().warn("the car is not on free map space yet - waiting")
                return False
            passable = lab == np.bincount(ids).argmax()       # where the car can drive (from where it is now)
            ok = passable & (lvl >= need)
            # small separate obstacles = furniture legs (their centres)
            olab, n = ndimage.label(occ, structure=np.ones((3, 3)))
            legs = []
            if n:
                size = ndimage.sum(occ, olab, range(1, n + 1))
                cen = ndimage.center_of_mass(occ, olab, range(1, n + 1))
                legs = [((c + 0.5) * res + ox, (r + 0.5) * res + oy) for (r, c), s in zip(cen, size)
                        if s * res * res <= self.leg_max_area]
            legs = np.array(legs) if legs else np.zeros((0, 2))
            step = max(2, int(round(self.spacing / res)))
            pts, skipped = [], []
            for r0 in range(0, h, step):
                for c0 in range(0, w, step):
                    blk = ok[r0:r0 + step, c0:c0 + step]
                    if not blk.any():
                        continue
                    cand = np.argwhere(blk)
                    # the spot closest to the centre of the square (it already has survey_wall_clear of room):
                    # evenly spread points (picking the roomiest spot pushed points to the square edges)
                    best = min(cand, key=lambda rc: (rc[0] - (step - 1) / 2) ** 2 + (rc[1] - (step - 1) / 2) ** 2)
                    px, py = ox + (c0 + best[1] + 0.5) * res, oy + (r0 + best[0] + 0.5) * res
                    nl = int((((legs - (px, py)) ** 2).sum(1) < self.leg_radius ** 2).sum()) if len(legs) else 0
                    if nl >= 2:
                        skipped.append((px, py, f"skipped: furniture legs ({nl} small obstacles nearby)"))
                    else:
                        pts.append((px, py))
            # neighbouring grid squares can pick spots right at their shared border: keep points at least
            # 0.6 x spacing apart (the ones with more room around them first)
            pts.sort(key=lambda q: -lvl[int((q[1] - oy) / res), int((q[0] - ox) / res)])
            kept = []
            for q in pts:
                if all(math.hypot(q[0] - k[0], q[1] - k[1]) >= 0.6 * self.spacing for k in kept):
                    kept.append(q)
            # points next to the start are covered by the reference measurement there
            pts = [q for q in kept if math.hypot(q[0] - x, q[1] - y) > 0.5 * self.spacing]
            order, route_m, unreach = self.visit_order(pts, x, y, passable, res, ox, oy)
            skipped += [(px, py, "skipped: no way there (not connected to the car)") for px, py in unreach]
            self.points = [("ref", x, y)] + [("point", px, py) for px, py in order] + [("ref", x, y)]
            self.route_m = route_m
            for px, py, why in skipped:
                self.results.append({"idx": "", "kind": "point", "target_x": f"{px:.3f}", "target_y": f"{py:.3f}",
                                     "x": "", "y": "", "status": why, "sraw": "", "spread": "", "n": "", "t_s": ""})
            self.get_logger().info(f"{len(order)} survey points (+ start reference twice), {len(skipped)} skipped "
                                   f"(furniture legs / no way there); route {self.route_m:.0f} m, about "
                                   f"{(len(order) * (self.stable_window + self.measure_s) + self.route_m / max(self.v * 0.6, 0.05)) / 60:.0f}"
                                   f"-{(len(order) * (self.max_settle + self.measure_s) + self.route_m / max(self.v * 0.6, 0.05)) / 60:.0f} min")
            return True

        @staticmethod
        def visit_order(pts, x, y, passable, res, ox, oy):
            """Order the points by the REAL route length on the map (walls count, not the straight line):
            Dijkstra on the drivable cells gives the route between every two points, then nearest neighbour +
            2-opt for a short round trip start -> points -> start. Returns (order, route m, unreachable points)."""
            from scipy.sparse import csr_matrix
            from scipy.sparse.csgraph import dijkstra
            h, w = passable.shape
            cells = np.argwhere(passable)
            idx = np.full((h, w), -1, np.int64)
            idx[cells[:, 0], cells[:, 1]] = np.arange(len(cells))
            rows, cols, wts = [], [], []
            for dr, dc, step in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.414), (1, -1, 1.414)):
                a_ = idx[0:h - dr, max(0, -dc):w - max(0, dc)]     # cell (r, c) ...
                b_ = idx[dr:h, max(0, dc):w - max(0, -dc)]         # ... and its neighbour (r + dr, c + dc)
                m = (a_ >= 0) & (b_ >= 0)
                rows += [a_[m], b_[m]]
                cols += [b_[m], a_[m]]
                wts += [np.full(m.sum(), step), np.full(m.sum(), step)]
            g = csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                           shape=(len(cells), len(cells)))

            def cell_of(px, py):                        # nearest drivable cell
                r, c = (py - oy) / res - 0.5, (px - ox) / res - 0.5
                return int(np.argmin((cells[:, 0] - r) ** 2 + (cells[:, 1] - c) ** 2))

            src = [cell_of(x, y)] + [cell_of(px, py) for px, py in pts]
            d = dijkstra(g, indices=src) [:, src] * res     # metres, [k+1, k+1]; index 0 = start
            unreach = [pts[i - 1] for i in range(1, len(src)) if not np.isfinite(d[0, i])]
            keep = [i for i in range(1, len(src)) if np.isfinite(d[0, i])]
            tour, left, cur = [0], set(keep), 0             # nearest neighbour (by route length)
            while left:
                cur = min(left, key=lambda i: d[cur, i])
                tour.append(cur)
                left.remove(cur)
            tour.append(0)
            improved = True                                 # 2-opt: reverse a stretch if that makes it shorter
            while improved:
                improved = False
                for i in range(1, len(tour) - 2):
                    for j in range(i + 1, len(tour) - 1):
                        if d[tour[i - 1], tour[j]] + d[tour[i], tour[j + 1]] < \
                                d[tour[i - 1], tour[i]] + d[tour[j], tour[j + 1]] - 1e-6:
                            tour[i:j + 1] = tour[i:j + 1][::-1]
                            improved = True
            length = float(sum(d[a_, b_] for a_, b_ in zip(tour, tour[1:])))
            return [pts[i - 1] for i in tour[1:-1]], length, unreach

        # ---------- explore_frontier hooks
        def replan(self, x, y, th, t):
            if self.points is None:
                if not self.make_points(x, y):
                    return
            if self.goal is None:
                if self.cur is not None and self.cur_state == "driving":     # step() cleared it: arrived
                    self.measuring, self.samples = t, []
                    self.settle_buf, self.rec_start, self.settled = [], None, False
                    self.cur_state = "measuring"
                    self.path = []
                    return
                if self.idx >= len(self.points):
                    self.get_logger().info("all points done -> saving the VOC survey")
                    self.end_reason = "survey finished"
                    self.done = True
                    return
                self.cur, self.cur_state = self.points[self.idx], "driving"
                kind, px, py = self.cur
                self.get_logger().info(f"{'reference' if kind == 'ref' else 'point'} {self.idx}/"
                                       f"{len(self.points) - 1} at ({px:+.2f}, {py:+.2f})")
                self.t_goal, self.best_d, self.t_progress = t, 1e9, t
                self.bumps_this_goal = 0
            # path to the current point (explore_frontier's planner, "route home" mode with the point as home)
            kind, px, py = self.cur
            saved = self.start
            self.start = (px, py)
            try:
                res = self.plan(x, y, th, home=True)
            finally:
                self.start = saved
            if res is None:
                self.skip_point("skipped: no way there (too narrow or blocked)", t)
                return
            goal, self.path = res
            self.path_cum = [0.0]
            for a_, b_ in zip(self.path, self.path[1:]):
                self.path_cum.append(self.path_cum[-1] + math.hypot(b_[0] - a_[0], b_[1] - a_[1]))
            if self.goal is None:
                self.goal_budget = max(30.0, 4.0 * self.path_cum[-1] / max(self.v, 0.05))
            self.goal, self.goal_cluster = goal, []
            self.t_plan = t
            self.publish_path()

        def scan_points(self, pose=None):
            """LiDAR points + remembered bump obstacles, but never a remembered obstacle INSIDE the car (+2 cm):
            that can only be a spot whose position drifted (SLAM corrections) and it would block every move"""
            pts = super().scan_points(None)
            if pose is not None and self.virtual:
                x, y, th = pose
                c, s = math.cos(th), math.sin(th)
                for vx, vy in self.virtual:
                    qx, qy = vx - x, vy - y
                    if qx * qx + qy * qy < 0.49:
                        lx, ly = c * qx + s * qy, -s * qx + c * qy
                        if not (-self.rear - 0.02 <= lx <= self.front + 0.02 and abs(ly) <= self.half_w + 0.02):
                            pts.append((lx, ly))
            return pts

        def give_up_goal(self, why, t, pts=None):
            super().give_up_goal(why, t, pts)
            if self.cur is None or self.cur_state != "driving":
                return
            pose = self.pose()
            if "blocked" in why and pose is not None:
                if self.stuck_pose is not None and math.hypot(pose[0] - self.stuck_pose[0],
                                                              pose[1] - self.stuck_pose[1]) < 0.10:
                    self.stuck_n += 1
                else:
                    self.stuck_pose, self.stuck_n = (pose[0], pose[1]), 1
                # remembered bump obstacles around the car may be wrong (drifted): forget them
                self.virtual = [v for v in self.virtual if math.hypot(v[0] - pose[0], v[1] - pose[1]) > 0.5]
                if self.stuck_n >= 2:
                    # blocked twice at the same spot: the CAR is stuck, not the point -> do not skip the rest,
                    # undo the previous skip (same cause) and wait for help
                    if self.last_skip is not None:
                        row, idx = self.last_skip
                        if row in self.results:
                            self.results.remove(row)
                        self.idx = idx
                        self.last_skip = None
                    self.cur, self.cur_state, self.goal, self.path = None, None, None, []
                    self.paused = (pose[0], pose[1])
                    self.backup_until, self.escape = 0.0, (0.0, (0.0, 0.0))
                    self.get_logger().warn(
                        f"the car is stuck at ({pose[0]:+.2f}, {pose[1]:+.2f}) - survey PAUSED. Help it: drive it "
                        f"out with teleop or move it by hand (>= 25 cm); the survey goes on by itself after that")
                    return
            else:
                self.stuck_pose, self.stuck_n = None, 0
            self.skip_point(f"skipped: {why}", t)

        def skip_point(self, why, t):
            kind, px, py = self.cur
            self.get_logger().warn(f"point {self.idx}: {why}")
            self.results.append({"idx": self.idx, "kind": kind, "target_x": f"{px:.3f}", "target_y": f"{py:.3f}",
                                 "x": "", "y": "", "status": why, "sraw": "", "spread": "", "n": "", "t_s": ""})
            self.last_skip = (self.results[-1], self.idx)
            self.idx += 1
            self.cur, self.cur_state, self.goal, self.path = None, None, None, []
            self.t_plan = -1e9

        def step(self):
            if self.paused is not None and not self.done:
                # paused: send NO commands (so teleop can drive it); go on once the car has moved 25 cm
                t = self.now()
                pose = self.pose()
                if pose is not None and math.hypot(pose[0] - self.paused[0], pose[1] - self.paused[1]) >= 0.25:
                    self.get_logger().info("the car was moved -> survey goes on (stop teleop now)")
                    self.paused, self.stuck_pose, self.stuck_n = None, None, 0
                    self.t_plan = -1e9
                elif t - self.t_pause_msg > 10.0:
                    self.t_pause_msg = t
                    self.get_logger().warn("survey paused: the car is stuck - drive it out with teleop or move it")
                return
            if self.measuring is not None and not self.done:
                self.drive(0.0, 0.0)
                t = self.now()
                if (self.rec_start is not None and t - self.rec_start >= self.measure_s) or \
                        t - self.measuring >= self.max_settle + self.measure_s + 5.0:     # no VOC readings at all
                    self.finish_measure(t)
                return
            super().step()

        def finish_measure(self, t):
            kind, px, py = self.cur
            pose = self.pose() or (float("nan"), float("nan"), 0.0)
            s = np.array(self.samples, float)
            if len(s):
                med = float(np.median(s))
                spread = float(np.median(np.abs(s - med)))
                self.get_logger().info(f"  measured: SRAW {med:.0f} (+-{spread:.0f}, {len(s)} readings)")
            else:
                med = spread = float("nan")
                self.get_logger().warn("  no VOC readings during the measurement (is the bridge showing 'VOC ...'?)")
            self.results.append({"idx": self.idx, "kind": kind, "target_x": f"{px:.3f}", "target_y": f"{py:.3f}",
                                 "x": f"{pose[0]:.3f}", "y": f"{pose[1]:.3f}", "status": "measured",
                                 "sraw": f"{med:.1f}", "spread": f"{spread:.1f}", "n": len(s),
                                 "t_s": f"{t - (self.t_start or t):.1f}",
                                 "wait_s": f"{(self.rec_start or t) - self.measuring:.0f}",
                                 "settled": int(bool(self.settled))})
            self.write_points()
            self.idx += 1
            self.stuck_pose, self.stuck_n, self.last_skip = None, 0, None
            self.measuring, self.cur, self.cur_state = None, None, None
            self.goal, self.path, self.t_plan = None, [], -1e9

        def write_points(self):
            with open(os.path.join(self.folder, "points.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=POINT_COLS)
                w.writeheader()
                for r in self.results:
                    w.writerow({k: r.get(k, "") for k in POINT_COLS})

        def save_map(self):                            # called by explore_frontier when done (or by main on Ctrl-C)
            self.saved = True
            try:
                self.rf.close()
            except Exception:
                pass
            if self.cur is not None and self.cur_state in ("driving", "measuring"):
                kind, px, py = self.cur
                self.results.append({"idx": self.idx, "kind": kind, "target_x": f"{px:.3f}", "target_y": f"{py:.3f}",
                                     "status": "skipped: stopped (Ctrl-C) before measuring"})
            if self.points:
                for kind, px, py in self.points[self.idx + (1 if self.cur is not None else 0):]:
                    self.results.append({"idx": "", "kind": kind, "target_x": f"{px:.3f}", "target_y": f"{py:.3f}",
                                         "status": "skipped: not reached (stopped early)"})
            self.write_points()
            if self.map is not None:
                mi = self.map.info
                save_map(self.folder, np.asarray(self.map.data, np.int8).reshape(mi.height, mi.width),
                         mi.resolution, mi.origin.position.x, mi.origin.position.y)
            try:
                render(self.folder)
            except Exception as e:
                self.get_logger().error(f"drawing the VOC map failed: {e}")
            self.get_logger().info(f"VOC survey saved in {self.folder}")
            if self.done:
                self.finished = True                   # main() leaves its loop -> the program ends by itself

    return VocSurvey


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(args=sys.argv, signal_handler_options=SignalHandlerOptions.NO)
    node = make_survey_class()()
    node.finished = False
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException, RuntimeError):
        pass
    finally:
        for _ in range(3):
            node.drive(0, 0)
        if not node.saved:
            node.save_map()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--render":
        render(sys.argv[2])
    else:
        main()
