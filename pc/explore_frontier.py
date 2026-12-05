#!/usr/bin/env python3
"""
Frontier exploration v2: drive to open edges of the SLAM map until there is none left.
  frontier = a map cell that is known FREE and touches an UNKNOWN (grey) cell
(v1 is kept as explore_frontier_v1.py)

What changed in v2 (problems seen on the real car):
  * the goal is kept until it is reached / explored / unreachable (v1 re-picked every 3 s -> zig-zag)
  * A* with a "stay away from walls" cost + straight-line shortcuts (v1: jagged grid path hugging walls)
  * live LiDAR safety with the car's real shape:
      - driving forward : nothing inside the box in front of the bumper
      - turning on the spot : nothing inside the circle the car's corners sweep (else back up first)
      - backing up : nothing behind
  * no progress towards the goal for 10 s -> back up and pick another goal (v1 could circle in a corner)

Run (mapping.launch.py running, started with cmd_timeout:=0.5):
    python3 explore_frontier.py
rviz: /explore_path (blue), /frontiers (yellow = can go, red = no way there, grey = given up), /explore_goal
Ctrl-C stops the car.
"""
import heapq
import math
import os
import time
from collections import deque

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist, PoseStamped, Point
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker
from std_msgs.msg import ColorRGBA
from tf2_ros import Buffer, TransformListener

NB8 = [(-1, -1, 1.414), (-1, 0, 1.0), (-1, 1, 1.414), (0, -1, 1.0),
       (0, 1, 1.0), (1, -1, 1.414), (1, 0, 1.0), (1, 1, 1.414)]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def dilate(mask, r):
    """grow True cells by r cells (disk)"""
    out = mask.copy()
    h, w = mask.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if (dx or dy) and dx * dx + dy * dy <= r * r:
                ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
                xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
                out[ys, xs] |= mask[yd, xd]
    return out


def clearance_levels(occ, max_r):
    """lvl[r, c] = how many cells away the nearest wall is (0 = wall), capped at max_r + 1"""
    lvl = np.full(occ.shape, max_r + 1, np.int16)
    lvl[occ] = 0
    for k in range(1, max_r + 1):
        lvl[dilate(occ, k) & (lvl > k)] = k
    return lvl


def astar(passable, penalty, start, goal):
    """A* on the grid; step cost = length * penalty (penalty > 1 near walls). Returns a list of cells."""
    h, w = passable.shape
    g = np.full(h * w, np.inf)
    came = np.full(h * w, -1, np.int64)
    s, t = start[0] * w + start[1], goal[0] * w + goal[1]
    gr, gc = goal

    def heur(r, c):
        dr, dc = abs(r - gr), abs(c - gc)
        return (dr + dc) + (1.414 - 2) * min(dr, dc)

    g[s] = 0.0
    heap = [(heur(*start), s)]
    while heap:
        f, k = heapq.heappop(heap)
        if k == t:
            break
        r, c = divmod(k, w)
        gk = g[k]
        if f - heur(r, c) > gk + 1e-9:
            continue                                   # outdated heap entry
        for dr, dc, step in NB8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and passable[rr, cc]:
                kk = rr * w + cc
                ng = gk + step * penalty[rr, cc]
                if ng < g[kk]:
                    g[kk] = ng
                    came[kk] = k
                    heapq.heappush(heap, (ng + heur(rr, cc), kk))
    if not np.isfinite(g[t]):
        return None
    cells, k = [], t
    while k >= 0:
        cells.append(divmod(int(k), w))
        k = came[k]
    return cells[::-1]


def line_clear(ok, a, b):
    """every cell on the straight line a -> b is ok"""
    (r0, c0), (r1, c1) = a, b
    n = max(abs(r1 - r0), abs(c1 - c0))
    for i in range(1, n + 1):
        r = round(r0 + (r1 - r0) * i / n)
        c = round(c0 + (c1 - c0) * i / n)
        if not ok[r, c]:
            return False
    return True


def shortcut(ok, cells, max_jump=60):
    """replace the jagged grid path by straight segments where the straight line stays in `ok` cells"""
    if len(cells) < 3:
        return cells
    out, i = [cells[0]], 0
    while i < len(cells) - 1:
        j = min(len(cells) - 1, i + max_jump)
        while j > i + 1 and not line_clear(ok, cells[i], cells[j]):
            j -= 1
        out.append(cells[j])
        i = j
    return out


# ---------- timing + saving (also used by car_agent.py) ----------
# results go to <final project>/experiments  (= the folder next to pc/, also visible from Windows)
EXPERIMENTS_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))


def fmt_s(sec):
    sec = int(round(sec))
    return f"{sec // 60}m{sec % 60:02d}s"


def route_length(trail):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(trail, trail[1:]))


def format_stats(stats):
    """keys ending in _s are times -> '3m25s (205.0 s)'"""
    lines = []
    for k, v in stats.items():
        if k.endswith("_s"):
            lines.append(f"{k[:-2]}: {fmt_s(v)} ({v:.1f} s)")
        elif isinstance(v, float):
            lines.append(f"{k}: {v:.2f}")
        else:
            lines.append(f"{k}: {v}")
    return lines


def save_map_files(m, trail, save_dir, prefix, stats):
    """<save_dir>/<prefix>_<date>_<time>/: map.pgm + map.yaml (ROS / Nav2 format), map_color.png,
    map_color_path.png (+ route) and stats.txt (times, route length, area). Returns the folder."""
    res, h, w = m.info.resolution, m.info.height, m.info.width
    ox, oy = m.info.origin.position.x, m.info.origin.position.y
    g = np.asarray(m.data, dtype=np.int8).reshape(h, w)
    folder = os.path.join(os.path.expanduser(save_dir), time.strftime(prefix + "_%Y%m%d_%H%M%S"))
    os.makedirs(folder, exist_ok=True)
    # 1) standard ROS map: grey image (white 254 = free, black 0 = wall, grey 205 = unknown) + yaml
    img = np.full((h, w), 205, np.uint8)
    img[(g >= 0) & (g < 25)] = 254
    img[g >= 65] = 0
    with open(os.path.join(folder, "map.pgm"), "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode())
        f.write(img[::-1].tobytes())                    # image row 0 = top of the map
    with open(os.path.join(folder, "map.yaml"), "w") as f:
        f.write(f"image: map.pgm\nmode: trinary\nresolution: {res}\norigin: [{ox}, {oy}, 0.0]\n"
                f"negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")   # 0.196: grey 205 = unknown (ROS standard)
    # 2) how long it took etc.
    with open(os.path.join(folder, "stats.txt"), "w") as f:
        f.write("\n".join(format_stats(stats)) + "\n")
    # 3) colour pictures
    note = f"time {fmt_s(stats['total_time_s'])}" if "total_time_s" in stats else ""
    FrontierExplorer.draw_color(folder, g, res, ox, oy, trail, note)
    return folder


class FrontierExplorer(Node):
    def __init__(self):
        super().__init__("explore_frontier")
        p = lambda n, d: self.declare_parameter(n, d).value
        self.v = p("speed", 0.15)                 # m/s
        self.w_max = p("turn_speed", 0.9)         # rad/s
        # m: the path never comes closer to a mapped wall than this. 0.13 -> a 45 cm hallway still works for the
        # 20 cm wide car (the live LiDAR check below stops it if it really gets too close)
        self.radius = p("robot_radius", 0.13)
        # also drive through "spotty" unknown cells (far ends of hallways look like a chess board of free/unknown)
        self.through_unknown = p("through_unknown", True)
        self.clearance = p("clearance", 0.35)     # m: closer than this to a wall costs extra (path stays in the middle)
        self.min_frontier = p("min_frontier", 6)  # cells (5 cm each): ignore smaller open edges (counted BEFORE
                                                  # the wall-gap filter, so a 45 cm hallway = 9 cells still counts)
        # open-edge cells right next to a wall are ignored (speckled walls let the LiDAR peek outside -> fake edges):
        # an edge is kept only if at least frontier_min_far of its cells are more than frontier_wall_gap from a wall
        self.edge_wall_gap = p("frontier_wall_gap", 0.10)   # m
        self.min_far = p("frontier_min_far", 2)             # cells
        # stop when the map hardly grows any more: < min_gain m2 of new free space in the last gain_window s
        self.gain_window = p("gain_window", 120.0)
        self.min_gain = p("min_gain", 0.5)
        # no open edge found but the car has driven less than min_route: SLAM only adds a scan after 0.15 m of
        # driving, so the map may still be the first, spotty scan -> drive up to nudge_dist towards open space
        # and look again (at most max_nudges times) instead of stopping right away
        self.min_route = p("min_route", 1.0)      # m
        self.nudge_dist = p("nudge_dist", 0.7)    # m (the goal counts as reached 0.30 m before it)
        self.max_nudges = p("max_nudges", 3)
        self.goal_tol = p("goal_tolerance", 0.30) # m
        self.replan_s = p("replan_period", 4.0)   # s: new path (same goal) on the newest map
        self.lookahead = p("lookahead", 0.35)     # m
        self.return_home = p("return_home", True)
        self.max_time = p("max_time", 900.0)      # s
        self.stall_time = p("stall_time", 1.5)    # s
        self.no_progress_s = p("no_progress_time", 10.0)  # s without getting 10 cm closer -> give up the goal
        # car shape, measured from the wheel axle centre (= base_link): used for the live LiDAR safety check
        self.front = p("car_front", 0.15)         # m: axle -> front bumper
        self.rear = p("car_rear", 0.10)           # m: axle -> rear
        self.half_w = p("car_half_width", 0.10)   # m (car is < 20 cm wide)
        self.margin = p("safety_margin", 0.04)    # m
        self.base_frame = p("base_frame", "base_link")
        self.escape = (0.0, (0.0, 0.0))           # (until when, (v, w)) of the current escape move
        # at DONE (or Ctrl-C) the map is saved to <save_dir>/room_<date>_<time>/  (default: final project/experiments)
        self.save_dir = p("save_dir", EXPERIMENTS_DIR)

        self.pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.path_pub = self.create_publisher(Path, "explore_path", 2)
        self.mark_pub = self.create_publisher(Marker, "frontiers", 2)
        self.goal_pub = self.create_publisher(Marker, "explore_goal", 2)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, "map", self.on_map, map_qos)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "odom", self.on_odom, 20)
        self.create_subscription(Path, "trail", self.on_trail, 2)          # car_bridge: where the car has been
        self.tfb = Buffer()
        TransformListener(self.tfb, self)

        self.trail_msg = None
        self.area_hist = []           # (time, free m2) at every plan -> stop when the map stops growing
        self.free_area = 0.0
        self.own_trail = []           # our own record of the route (used if /trail is missing)
        self.saved = False
        self.map = None
        self.scan = None
        self.t_scan = -1.0
        self.laser = None             # (x, y, yaw) of the LiDAR on the car
        self.meas_v = 0.0
        self.cmd_v = 0.0
        self.start = None             # where we started (map frame) -> return home
        self.goal = None              # (x, y) current goal
        self.goal_is_home = False
        self.path = []                # [(x, y), ...] every ~10 cm
        self.path_cum = [0.0]         # length along the path up to each point
        self.goal_cluster = []        # points of the goal's open edge (blacklisted together on give-up)
        self.goal_budget = 30.0
        self.t_plan = -1e9
        self.t_goal = 0.0
        self.best_d = 1e9             # closest we got to the goal so far
        self.t_progress = 0.0
        self.unreachable, self.skipped = [], []
        self.blacklist = []           # goals we gave up on / visited
        self.slow_since = None
        self.blocked_since = None
        self.backup_until = 0.0
        self.done = False
        self.spin_left = 2 * math.pi  # turn once on the spot first, so slam sees all around
        self.spin_started = None
        self.spin_backups = 0
        self.prev_th = None
        self.retries = 0
        self.nudges = 0               # "drive a bit so SLAM updates" moves done (see min_route)
        self.nudging = False          # the current goal is such a move, not an open edge
        self.n_clusters = 0
        self.t0 = self.now()          # timer: from program start ...
        self.t_home = None            # ... exploration done, driving back to the start
        self.t_end = None             # ... DONE (or Ctrl-C)
        self.end_reason = ""
        self.create_timer(0.1, self.step)
        self.get_logger().info("frontier explorer v2 started (waiting for /map)")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---------- inputs ----------
    def on_map(self, m):
        self.map = m

    def on_scan(self, m):
        if self.laser is None:
            try:
                tf = self.tfb.lookup_transform(self.base_frame, m.header.frame_id, rclpy.time.Time()).transform
                self.laser = (tf.translation.x, tf.translation.y, yaw_of(tf.rotation))
            except Exception:
                return
        self.scan, self.t_scan = m, self.now()

    def on_odom(self, m):
        self.meas_v = m.twist.twist.linear.x

    def on_trail(self, m):
        self.trail_msg = m

    def pose(self):
        try:
            t = self.tfb.lookup_transform("map", self.base_frame, rclpy.time.Time()).transform
        except Exception:
            return None
        return t.translation.x, t.translation.y, yaw_of(t.rotation)

    # ---------- live LiDAR safety (car frame: x forward, y left) ----------
    def scan_points(self):
        m, (lx, ly, lyaw) = self.scan, self.laser
        pts = []
        for i, r in enumerate(m.ranges):
            if m.range_min < r < 0.7:                 # only what is close matters here
                a = m.angle_min + i * m.angle_increment + lyaw
                pts.append((lx + r * math.cos(a), ly + r * math.sin(a)))
        return pts

    def clear_at(self, pts, x, y, th):
        """smallest gap (m) between the car body, moved to (x, y, th) in its own frame, and any LiDAR point"""
        c, s = math.cos(th), math.sin(th)
        best = 9.0
        for px, py in pts:
            qx, qy = px - x, py - y
            lx, ly = c * qx + s * qy, -s * qx + c * qy
            d = math.hypot(max(-self.rear - lx, 0.0, lx - self.front), max(abs(ly) - self.half_w, 0.0))
            if d < best:
                best = d
        return best

    def motion_ok(self, pts, v, w, horizon=0.6, steps=6):
        """drive (v, w) for `horizon` s: the gap must stay >= safety_margin, or, if we are already closer than
        that (e.g. squeezed next to a wall), it must at least not shrink (sliding along / moving away is fine)"""
        now = self.clear_at(pts, 0.0, 0.0, 0.0)
        need = min(self.margin, now - 0.005)
        x = y = th = 0.0
        dt = horizon / steps
        for _ in range(steps):
            th += w * dt
            x += v * dt * math.cos(th)
            y += v * dt * math.sin(th)
            d = self.clear_at(pts, x, y, th)
            if d < need or d <= 0.003:
                return False
        return True

    def escape_cmd(self, pts, prefer_forward=True):
        """small move to get out of a tight spot: never closer than 6 mm to anything during 1 s,
        and ending as far from obstacles as possible (None = every move would touch something)"""
        best = None
        for v, w in ((0.08, 0.0), (-0.08, 0.0), (0.08, 0.3), (0.08, -0.3), (-0.08, 0.3), (-0.08, -0.3),
                     (0.06, 0.8), (0.06, -0.8), (-0.06, 0.8), (-0.06, -0.8), (0.0, 0.6), (0.0, -0.6)):
            x = y = th = 0.0
            low = 9.0
            for _ in range(10):                               # 1 s in 0.1 s steps
                th += w * 0.1
                x += v * 0.1 * math.cos(th)
                y += v * 0.1 * math.sin(th)
                low = min(low, self.clear_at(pts, x, y, th))
            if low < 0.006:
                continue
            score = self.clear_at(pts, x, y, th) + (0.005 if (v > 0) == prefer_forward else 0.0)
            if best is None or score > best[0]:
                best = (score, (v, w))
        return None if best is None else best[1]

    def drive(self, v, w):
        self.cmd_v = float(v)
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.pub.publish(t)

    # ---------- planning on the SLAM map ----------
    def plan(self, x, y, th=0.0, home=False):
        """returns (goal_xy, path) or None.  home=True: route to the start point instead of a frontier."""
        m = self.map
        res, h, w = m.info.resolution, m.info.height, m.info.width
        ox, oy = m.info.origin.position.x, m.info.origin.position.y
        g = np.asarray(m.data, dtype=np.int8).reshape(h, w)
        unknown = g < 0
        occ = g >= 50
        free = ~unknown & ~occ
        # cells CLOSER than robot_radius to a wall are blocked (floor, not ceil: ceil made 0.17 m act like 0.20 m
        # and closed a 45 cm hallway)
        rh = max(1, int(self.radius / res + 1e-6))
        rs = max(rh + 1, int(round(self.clearance / res)))
        lvl = clearance_levels(occ, rs)
        passable = free & (lvl > rh)
        # 1 far from walls ... 5 right at robot_radius: the path prefers the middle of the free space
        penalty = 1.0 + 4.0 * np.clip((rs + 1 - lvl) / float(rs + 1 - rh), 0.0, 1.0)
        if self.through_unknown:
            # unknown cells with >= 3 free neighbours (chess-board areas seen from far away) may be driven
            # through too, at a higher cost; holes in walls stay blocked because they are next to wall cells
            nfree = np.zeros((h, w), np.int8)
            fi = free.astype(np.int8)
            for dr, dc, _ in NB8:
                nfree[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)] += \
                    fi[max(0, dr):h - max(0, -dr), max(0, dc):w - max(0, -dc)]
            spotty = unknown & (nfree >= 3) & (lvl > rh)
            passable = passable | spotty
            penalty = penalty + 2.0 * spotty
        to_cell = lambda px, py: (int((py - oy) / res), int((px - ox) / res))
        to_world = lambda r, c: (ox + (c + 0.5) * res, oy + (r + 0.5) * res)
        inside = lambda r, c: 0 <= r < h and 0 <= c < w

        # start cell: the car may stand inside the grown-wall zone -> use the nearest passable cell
        sr, sc = to_cell(x, y)
        start = None
        for rad in range(0, 9):
            best = None
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    r, c = sr + dr, sc + dc
                    if max(abs(dr), abs(dc)) == rad and inside(r, c) and passable[r, c]:
                        d = dr * dr + dc * dc
                        if best is None or d < best[0]:
                            best = (d, (r, c))
            if best:
                start = best[1]
                break
        if start is None:
            self.get_logger().warn("car is not on free map space (too close to a wall?)", throttle_duration_sec=3.0)
            return None

        # breadth-first search: which cells can be reached, and roughly how far
        dist = np.full((h, w), -1, np.int32)
        dist[start] = 0
        q = deque([start])
        while q:
            r, c = q.popleft()
            d = dist[r, c] + 1
            for dr, dc, _ in NB8:
                rr, cc = r + dr, c + dc
                if 0 <= rr < h and 0 <= cc < w and dist[rr, cc] < 0 and passable[rr, cc]:
                    dist[rr, cc] = d
                    q.append((rr, cc))

        # score of a goal cell: path steps + 3 per cell closer than `clearance` to a wall (avoid door frames / corners)
        score = np.where(dist >= 0, dist + 3 * np.clip(rs + 1 - lvl, 0, None), 1 << 30)

        def nearest_reachable(cells, win=4):
            best = None
            for r, c in cells:
                r0, r1, c0, c1 = max(0, r - win), min(h, r + win + 1), max(0, c - win), min(w, c + win + 1)
                sub = score[r0:r1, c0:c1]
                k = np.argmin(sub)
                if sub.flat[k] < (1 << 30):
                    rr, cc = r0 + k // sub.shape[1], c0 + k % sub.shape[1]
                    if best is None or score[rr, cc] < score[best]:
                        best = (rr, cc)
            return best

        # frontier cells = free cells touching unknown cells, grouped (8-connected)
        un = np.zeros_like(unknown)
        un[1:, :] |= unknown[:-1, :]
        un[:-1, :] |= unknown[1:, :]
        un[:, 1:] |= unknown[:, :-1]
        un[:, :-1] |= unknown[:, 1:]
        # group the RAW edge first, then judge it: big enough (min_frontier, counted with the cells next to walls,
        # so narrow hallways count) AND at least min_far cells away from walls (fake edges along speckled walls
        # have none). Only the cells away from walls are used as goals.
        # (before 2026-11-30 the wall filter came first, which threw away every opening narrower than ~55 cm)
        raw_fr = free & un
        far = lvl > int(round(self.edge_wall_gap / res))
        fr = np.zeros_like(raw_fr)                       # usable edge cells (for "is my goal still open?")
        self.free_area = float(free.sum()) * res * res
        self.area_hist.append((self.now(), self.free_area))
        seen = np.zeros_like(raw_fr)
        clusters = []
        for r0, c0 in np.argwhere(raw_fr):
            if seen[r0, c0]:
                continue
            cl, qq = [], deque([(r0, c0)])
            seen[r0, c0] = True
            while qq:
                r, c = qq.popleft()
                cl.append((r, c))
                for dr, dc, _ in NB8:
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w and raw_fr[rr, cc] and not seen[rr, cc]:
                        seen[rr, cc] = True
                        qq.append((rr, cc))
            if len(cl) < self.min_frontier:
                continue
            good = [(r, c) for r, c in cl if far[r, c]]
            if len(good) >= self.min_far:
                clusters.append(good)
                for r, c in good:
                    fr[r, c] = True
        self.n_clusters = len(clusters)

        target = None
        if home:
            target = nearest_reachable([to_cell(*self.start)], win=6)
        else:
            # keep the current goal while its open edge still exists and we can still get there
            if self.goal is not None and not self.goal_is_home:
                gr, gc = to_cell(*self.goal)
                win = max(2, int(0.5 / res))
                still_open = inside(gr, gc) and fr[max(0, gr - win):gr + win + 1, max(0, gc - win):gc + win + 1].any()
                if still_open:
                    target = nearest_reachable([(gr, gc)])
                if target is None:
                    if still_open:
                        self.blacklist.append(self.goal)
                    self.get_logger().info("goal " + ("has no way there any more" if still_open else "area is explored")
                                           + " -> next open edge")
                    self.goal = None
            # rate every open edge we have not given up on:
            #   cost (m) = route length (+ extra near walls)  + up to 0.4 for turning around  - up to 0.3 for a big edge
            self.unreachable, self.skipped = [], []
            best = None                                       # (cost, cell, cluster)
            for cl in clusters:
                cell = nearest_reachable(cl[::2])
                if cell is None:
                    self.unreachable.append(cl)              # purple in rviz: no way there (too narrow?)
                    continue
                gx, gy = to_world(*cell)
                if any(math.hypot(gx - bx, gy - by) < 0.4 for bx, by in self.blacklist):
                    self.skipped.append(cl)                  # grey in rviz: given up / already visited
                    continue
                turn = abs(wrap(math.atan2(gy - y, gx - x) - th)) / math.pi
                cost = score[cell] * res + 0.4 * turn - 0.3 * min(len(cl) * res, 1.5)
                if best is None or cost < best[0]:
                    best = (cost, cell, cl)
            if target is not None and best is not None and best[1] != target:
                # on the way to a far goal, a new open edge showed up close by -> do that one first
                if dist[best[1]] * res < 1.0 and dist[best[1]] < 0.5 * dist[target]:
                    self.get_logger().info("a closer open edge showed up on the way -> do that one first")
                    target = None
                    self.goal = None
            if target is None and best is not None:
                target = best[1]
                self.goal_cluster = [to_world(r, c) for r, c in best[2][::3]]   # whole edge, for give-up
        self.show(clusters, to_world, target)
        if target is None:
            return None

        cells = astar(passable, penalty, start, target)
        if cells is None:
            return None
        cells = shortcut(passable & (lvl > rh + 1), cells)
        path = [to_world(*cells[0])]
        for a, b in zip(cells, cells[1:]):                  # a point every ~10 cm for the path follower
            (xa, ya), (xb, yb) = to_world(*a), to_world(*b)
            n = max(1, int(math.hypot(xb - xa, yb - ya) / 0.10))
            path += [(xa + (xb - xa) * i / n, ya + (yb - ya) * i / n) for i in range(1, n + 1)]
        return to_world(*target), path

    def show(self, clusters, to_world, target):
        """frontiers: yellow = can go there, purple = no way there, grey = given up / visited"""
        stamp = self.get_clock().now().to_msg()
        bad = {id(c) for c in self.unreachable}
        skip = {id(c) for c in self.skipped}
        mk = Marker()
        mk.header.frame_id, mk.header.stamp = "map", stamp
        mk.ns, mk.id, mk.type, mk.action = "frontiers", 0, Marker.POINTS, Marker.ADD
        mk.scale.x = mk.scale.y = 0.05
        mk.color.a = 1.0
        mk.pose.orientation.w = 1.0
        for cl in clusters:      # purple = no way there (red is already used by the LiDAR scan in rviz)
            col = (0.65, 0.2, 0.95) if id(cl) in bad else (0.6, 0.6, 0.6) if id(cl) in skip else (1.0, 0.85, 0.1)
            for r, c in cl:
                x, y = to_world(r, c)
                mk.points.append(Point(x=x, y=y, z=0.02))
                mk.colors.append(ColorRGBA(r=col[0], g=col[1], b=col[2], a=1.0))
        self.mark_pub.publish(mk)
        g = Marker()
        g.header.frame_id, g.header.stamp = "map", stamp
        g.ns, g.id, g.type = "goal", 0, Marker.SPHERE
        g.action = Marker.ADD if target is not None else Marker.DELETE
        g.scale.x = g.scale.y = g.scale.z = 0.15
        g.color.r, g.color.g, g.color.b, g.color.a = 1.0, 0.2, 0.8, 0.9
        g.pose.orientation.w = 1.0
        if target is not None:
            g.pose.position.x, g.pose.position.y = to_world(*target)
        self.goal_pub.publish(g)

    def publish_path(self):
        msg = Path()
        msg.header.frame_id, msg.header.stamp = "map", self.get_clock().now().to_msg()
        for x, y in self.path:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = x, y
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    # ---------- saving the map ----------
    def save_map(self):
        """<save_dir>/room_<date>_<time>/: map.pgm + map.yaml, map_color.png, map_color_path.png, stats.txt"""
        self.saved = True
        if self.map is None:
            return
        try:
            if self.trail_msg is not None and self.trail_msg.header.frame_id == "map" and self.trail_msg.poses:
                trail = [(p.pose.position.x, p.pose.position.y) for p in self.trail_msg.poses]
            else:
                trail = self.own_trail
            if self.t_end is None:                          # Ctrl-C before DONE
                self.t_end, self.end_reason = self.now(), "stopped by Ctrl-C"
                self.get_logger().info("TIME  " + ",  ".join(format_stats(self.stats(trail))))
            folder = save_map_files(self.map, trail, self.save_dir, "room", self.stats(trail))
            self.get_logger().info(f"map saved in {folder}  (map.pgm/.yaml, map_color.png, map_color_path.png, "
                                   f"stats.txt)")
        except Exception as e:
            self.get_logger().error(f"saving the map failed: {e}")

    def stats(self, trail):
        """times from program start: total, exploring, driving back to the start"""
        end = self.t_end if self.t_end is not None else self.now()
        s = {"result": self.end_reason or "running", "total_time_s": end - self.t0}
        if self.t_home is not None:
            s["explore_time_s"] = self.t_home - self.t0
            s["return_home_time_s"] = end - self.t_home
        s["route_m"] = float(route_length(trail))
        s["free_area_m2"] = float(self.free_area)
        return s

    @staticmethod
    def draw_color(folder, g, res, ox, oy, trail, note=""):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        cls = np.zeros(g.shape, np.uint8)                       # 0 unknown, 1 free, 2 wall
        cls[(g >= 0) & (g < 50)] = 1
        cls[g >= 50] = 2
        known = np.argwhere(cls > 0)
        if len(known) == 0:
            return
        pad = int(0.3 / res)
        r0, c0 = np.maximum(known.min(0) - pad, 0)
        r1, c1 = np.minimum(known.max(0) + pad + 1, g.shape)
        sub = cls[r0:r1, c0:c1]
        ext = (ox + c0 * res, ox + c1 * res, oy + r0 * res, oy + r1 * res)
        cmap = ListedColormap(["#cfd5df", "#fbf7ee", "#22314f"])
        area = (cls == 1).sum() * res * res
        plen = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(trail, trail[1:]))
        wid, hei = ext[1] - ext[0], ext[3] - ext[2]
        size = (10.0, max(3.0, 10.0 * hei / wid)) if wid >= hei else (max(3.0, 10.0 * wid / hei), 10.0)
        for with_path, name in ((False, "map_color.png"), (True, "map_color_path.png")):
            fig, ax = plt.subplots(figsize=size)
            ax.imshow(sub, cmap=cmap, vmin=0, vmax=2, origin="lower", extent=ext, interpolation="nearest")
            handles = [Patch(color="#fbf7ee", label="free"), Patch(color="#22314f", label="wall / obstacle"),
                       Patch(color="#cfd5df", label="unknown")]
            title = f"Room map  {time.strftime('%Y-%m-%d %H:%M')}  -  {area:.1f} m2 free"
            if note:
                title += f"  -  {note}"
            if with_path and len(trail) > 1:
                ax.plot([p[0] for p in trail], [p[1] for p in trail], color="#e4572e", lw=2, zorder=3)
                ax.plot(*trail[0], "o", color="#2a9d4b", ms=10, zorder=4)
                ax.plot(*trail[-1], "s", color="#e4572e", ms=9, zorder=4)
                handles += [Line2D([], [], color="#e4572e", lw=2, label=f"route ({plen:.1f} m)"),
                            Line2D([], [], marker="o", color="#2a9d4b", ls="", label="start"),
                            Line2D([], [], marker="s", color="#e4572e", ls="", label="end")]
            ax.set_xticks(np.arange(math.floor(ext[0]), math.ceil(ext[1]) + 1, 1.0))
            ax.set_yticks(np.arange(math.floor(ext[2]), math.ceil(ext[3]) + 1, 1.0))
            ax.set_xlim(ext[0], ext[1])                          # (set_xticks may widen the view)
            ax.set_ylim(ext[2], ext[3])
            ax.grid(color="#8a94a6", lw=0.4, alpha=0.5)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_title(title)
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
            fig.savefig(os.path.join(folder, name), dpi=150, bbox_inches="tight")
            plt.close(fig)

    def give_up_goal(self, why, t, pts=None):
        """blacklist the goal AND its whole open edge (so we don't try the spot next to it), back up 1 s"""
        if self.goal is not None and not self.goal_is_home:
            self.blacklist.append(self.goal)
            self.blacklist += self.goal_cluster
        self.get_logger().warn(f"{why} -> give up this goal")
        self.goal, self.path, self.t_plan = None, [], -1e9
        if pts is not None and self.motion_ok(pts, -0.08, 0.0):
            self.backup_until = t + 1.0

    def map_stopped_growing(self, t):
        """True if the free area grew less than min_gain m2 during the last gain_window seconds"""
        old = [a for ts, a in self.area_hist if ts <= t - self.gain_window]
        if not old or not self.area_hist:
            return False
        gain = self.area_hist[-1][1] - old[-1]
        if gain < self.min_gain:
            self.get_logger().info(f"the map grew only {gain:.2f} m2 in the last {self.gain_window:.0f} s "
                                   f"({self.free_area:.1f} m2 free in total) -> exploration done")
            return True
        return False

    def try_nudge(self, x, y, th, t):
        """No open edge left, but the car has hardly moved. slam_toolbox adds a scan to the map only after
        0.15 m of driving (turning on the spot does not count), so the map can still be the very first scan,
        which is spotty far away (its open edges are too small to count). Drive up to nudge_dist towards the
        most open direction, then look again. Returns True if such a move was started."""
        moved = route_length(self.own_trail)
        if moved >= self.min_route or self.nudges >= self.max_nudges or self.scan is None or self.laser is None:
            return False
        m, (lx, ly, lyaw) = self.scan, self.laser
        pts = []                                          # (angle, distance) of every LiDAR hit, car frame
        for i, r in enumerate(m.ranges):
            if math.isfinite(r) and m.range_min < r < m.range_max:
                a = m.angle_min + i * m.angle_increment + lyaw
                px, py = lx + r * math.cos(a), ly + r * math.sin(a)
                pts.append((math.atan2(py, px), math.hypot(px, py)))
        best = None
        for deg in range(0, 360, 30):                     # 12 directions; free room = nearest hit within +-20 deg
            h = wrap(math.radians(deg))
            near = [d for a, d in pts if abs(wrap(a - h)) < math.radians(20)]
            room = min(min(near) if near else 2.0, 2.0)
            score = room - 0.1 * abs(h)                   # slight preference for straight ahead (no turn)
            if best is None or score > best[0]:
                best = (score, h, room)
        _, h, room = best
        dist = min(self.nudge_dist, room - 0.30)
        if dist < 0.45:                                   # would not drive the 0.15 m SLAM needs -> pointless
            return False
        self.nudges += 1
        self.nudging = True
        gx, gy = x + dist * math.cos(th + h), y + dist * math.sin(th + h)
        n = max(2, int(dist / 0.1) + 1)
        self.path = [(x + (gx - x) * k / (n - 1), y + (gy - y) * k / (n - 1)) for k in range(n)]
        self.path_cum = [0.0]
        for a, b in zip(self.path, self.path[1:]):
            self.path_cum.append(self.path_cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        self.goal, self.goal_cluster = (gx, gy), []
        self.t_goal, self.best_d, self.t_progress, self.t_plan = t, 1e9, t, t
        self.goal_budget = 30.0
        self.get_logger().info(f"no open edge, but the car has driven only {moved:.2f} m (the map may still be the "
                               f"first spotty scan) -> drive {dist:.2f} m towards open space "
                               f"({math.degrees(h):+.0f} deg) so SLAM updates the map, then look again "
                               f"({self.nudges}/{self.max_nudges})")
        self.publish_path()
        return True

    def replan(self, x, y, th, t):
        if not self.goal_is_home and self.map_stopped_growing(t):
            self.goal, self.path = None, []
            if not self.return_home:
                self.done = True
                return
            self.goal_is_home = True
        home = self.goal_is_home
        nudge_goal = self.goal if self.nudging else None   # plan() drops goals that are not open edges
        res = self.plan(x, y, th, home=home)
        if self.nudging:
            if res is None and nudge_goal is not None and not home:
                self.goal = nudge_goal            # still no open edge: keep driving the nudge
                self.t_plan = t
                return
            self.nudging = False                  # an open edge appeared, or the nudge is over
        n_bad, n_grey = len(self.unreachable), len(self.skipped)
        if res is None and not home and n_bad > 0 and self.retries < 2:
            self.retries += 1
            self.get_logger().info(f"{n_bad} open edge(s) with no way there yet (purple) "
                                   f"-> turn once on the spot and look again ({self.retries}/2)")
            self.spin_left = 2 * math.pi
            self.goal, self.path = None, []
            return
        if res is not None:
            self.retries = 0
        if res is None and not home:
            if self.try_nudge(x, y, th, t):
                return
            if n_bad or n_grey:
                self.get_logger().info(f"open edges left: {n_bad} with no way there (purple), "
                                       f"{n_grey} already visited / given up (grey)")
            if self.return_home and self.start is not None and math.hypot(x - self.start[0], y - self.start[1]) > 0.4:
                self.get_logger().info("exploration done -> driving back to the start")
                self.goal_is_home = True
                self.goal = None
                res = self.plan(x, y, th, home=True)
            if res is None:
                self.get_logger().info("no more open edges -> DONE (save the map now)")
                self.done = True
                return
        if res is None:
            self.get_logger().info("cannot find a way back to the start -> DONE (save the map now)")
            self.done = True
            return
        goal, self.path = res
        # cumulative length along the path -> "how much route is left" (progress = this gets shorter)
        self.path_cum = [0.0]
        for a, b in zip(self.path, self.path[1:]):
            self.path_cum.append(self.path_cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        plen = self.path_cum[-1]
        if self.goal is None or math.hypot(goal[0] - self.goal[0], goal[1] - self.goal[1]) > 0.3:
            self.t_goal, self.best_d, self.t_progress = t, 1e9, t
            self.goal_budget = max(30.0, 4.0 * plen / max(self.v, 0.05))   # total time allowed for this goal
            what = "start" if self.goal_is_home else "open edge"
            self.get_logger().info(f"new goal: {what} at ({goal[0]:+.2f}, {goal[1]:+.2f}), path {plen:.1f} m")
        elif plen > self.best_d + 0.3:
            # the new map made the route longer (a detour): measure progress from here, not from before
            self.best_d, self.t_progress = plen, t
        self.goal = goal
        self.t_plan = t
        self.publish_path()

    # ---------- the behaviour, 10 times a second ----------
    def step(self):
        t = self.now()
        if self.done:
            self.drive(0, 0)
            if self.t_end is None:
                self.t_end = t
                self.end_reason = self.end_reason or "finished"
                self.get_logger().info("TIME  " + ",  ".join(format_stats(self.stats(self.own_trail))))
            if not self.saved:
                self.save_map()
            return
        if self.map is None or self.scan is None or self.laser is None or t - self.t_scan > 0.5:
            self.drive(0, 0)
            return
        pose = self.pose()
        if pose is None:
            self.drive(0, 0)
            return
        x, y, th = pose
        if self.start is None:
            self.start = (x, y)
        if self.goal_is_home and self.t_home is None:
            self.t_home = t
            self.get_logger().info(f"exploring took {fmt_s(t - self.t0)}")
        if not self.own_trail or math.hypot(x - self.own_trail[-1][0], y - self.own_trail[-1][1]) > 0.03:
            self.own_trail.append((x, y))
        if t - self.t0 > self.max_time:
            self.get_logger().info("max_time reached -> DONE")
            self.end_reason = "max_time reached"
            self.done = True
            return
        pts = self.scan_points()

        # turning once on the spot (at the start, and before giving up) - only if the corners can't hit anything
        if self.prev_th is not None and self.spin_left > 0:
            self.spin_left -= abs(wrap(th - self.prev_th))
        self.prev_th = th
        if self.spin_left > 0:
            if self.spin_started is None:
                self.spin_started = t
                self.spin_backups = 0
                self.get_logger().info("turning once on the spot so the map sees all around")
            if t < self.backup_until and self.motion_ok(pts, -0.08, 0.0):
                self.drive(-0.08, 0.0)                 # making room for the turn
                return
            if not self.motion_ok(pts, 0.0, self.w_max):
                if self.spin_backups < 2 and self.motion_ok(pts, -0.08, 0.0):
                    self.spin_backups += 1
                    self.backup_until = t + 0.8
                    self.get_logger().info("too close to something to turn on the spot -> back up a little first")
                    self.drive(-0.08, 0.0)
                    return
                self.get_logger().info("still too close to turn on the spot -> skip the turn")
                self.spin_left = 0.0
            elif t - self.spin_started < 40.0:
                self.drive(0.0, self.w_max)
                return
            self.spin_left = 0.0
        self.spin_started = None

        # backing up (after a problem, or to get room to turn)
        if t < self.backup_until:
            if not self.motion_ok(pts, -0.08, 0.0):
                self.backup_until = 0.0
            else:
                self.drive(-0.08, 0.0)
                return
        # doing an escape move (keep it for 0.5 s unless it stops being safe)
        if t < self.escape[0]:
            v_e, w_e = self.escape[1]
            x_e, y_e, th_e = v_e * 0.1, 0.0, w_e * 0.1         # next 0.1 s still clear of everything?
            if self.clear_at(pts, x_e, y_e, th_e) >= 0.006:
                self.drive(v_e, w_e)
                return
            self.escape = (0.0, (0.0, 0.0))

        # wheels blocked (something the LiDAR cannot see)?
        if self.cmd_v > 0.05 and abs(self.meas_v) < 0.02:
            if self.slow_since is None:
                self.slow_since = t
            elif t - self.slow_since > self.stall_time:
                self.slow_since = None
                self.give_up_goal("wheels blocked", t, pts)
                return
        else:
            self.slow_since = None

        # (re)plan: new goal when needed, new path to the same goal every few seconds
        if self.goal is None or t - self.t_plan > self.replan_s:
            self.replan(x, y, th, t)
            if self.done or not self.path:
                self.drive(0, 0)
                return

        d_goal = math.hypot(self.goal[0] - x, self.goal[1] - y)
        if d_goal < self.goal_tol:
            if self.goal_is_home:
                self.get_logger().info("back at the start -> DONE (save the map now)")
                self.done = True
                self.drive(0, 0)
                return
            self.blacklist.append(self.goal)     # visited: do not pick this exact spot again
            self.goal, self.path = None, []
            self.drive(0, 0)
            return
        # getting closer?  measured along the ROUTE (a detour around a wall first goes away from the goal),
        # no 10 cm less route in no_progress_time -> give up (e.g. stuck at a corner); plus a total time limit
        i = min(range(len(self.path)), key=lambda k: math.hypot(self.path[k][0] - x, self.path[k][1] - y))
        left = math.hypot(self.path[i][0] - x, self.path[i][1] - y) + self.path_cum[-1] - self.path_cum[i]
        if left < self.best_d - 0.10:
            self.best_d, self.t_progress = left, t
        elif t - self.t_progress > self.no_progress_s:
            self.give_up_goal(f"no progress for {self.no_progress_s:.0f} s ({left:.1f} m of route left)", t, pts)
            return
        if t - self.t_goal > self.goal_budget:
            self.give_up_goal(f"goal took longer than {self.goal_budget:.0f} s", t, pts)
            return

        # follow the path: aim at the first path point at least `lookahead` away
        tx, ty = self.path[-1]
        for px, py in self.path[i:]:
            if math.hypot(px - x, py - y) >= self.lookahead:
                tx, ty = px, py
                break
        a = wrap(math.atan2(ty - y, tx - x) - th)
        # facing the wrong way -> turn on the spot.  Close to the goal be stricter (35 deg): driving a tight curve
        # at low speed makes the car circle around the goal (the slow wheel does not move at low PWM)
        if abs(a) > math.radians(60) or (d_goal < 0.6 and abs(a) > math.radians(35)):
            v, w = 0.0, math.copysign(self.w_max, a)
        else:
            v = self.v * max(0.25, math.cos(a))
            v = min(v, 0.4 * d_goal + 0.05)        # slow down near the goal
            w = max(-self.w_max, min(self.w_max, 1.5 * a))

        # live LiDAR safety: simulate the car (a rectangle) along the next 0.6 s of this motion
        cmd = None
        for cv, cw in ((v, w), (0.0, w), (0.5 * v, w), (v, 0.0)):
            if (cv or cw) and self.motion_ok(pts, cv, cw):
                cmd = (cv, cw)
                break
        if cmd is None:
            # the planned motion would hit something: do the escape move that gets us furthest from it
            cmd = self.escape_cmd(pts, prefer_forward=abs(a) < math.pi / 2)
            if cmd is not None:
                self.escape = (t + 0.5, cmd)
                self.get_logger().info(f"too close to something -> moving away (v {cmd[0]:+.2f}, w {cmd[1]:+.1f})",
                                       throttle_duration_sec=2.0)
        if cmd is None:
            if self.blocked_since is None:
                self.blocked_since = t
            elif t - self.blocked_since > 3.0:
                self.blocked_since = None
                self.give_up_goal("blocked (no safe way to move)", t, pts)
                return
            self.drive(0.0, 0.0)
            return
        self.blocked_since = None
        self.drive(*cmd)


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = FrontierExplorer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for _ in range(3):
            node.drive(0, 0)
        if not node.saved:                     # Ctrl-C before DONE: still keep the map
            node.save_map()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
