#!/usr/bin/env python3
"""
car_agent.py - a simple API so a program or an AI agent can read where the car is / the map, and drive it.

Needs mapping.launch.py running (car_bridge + slam_toolbox).
Do NOT run explore_frontier.py / explore_wall.py at the same time (they also send driving commands).

1) From Python
    from car_agent import CarAgent
    car = CarAgent()
    car.get_pose()            # {'x':.., 'y':.., 'yaw_deg':.., 'frame': 'map'}
    m = car.get_map()         # m['grid']: numpy int8 [row = y, col = x]: -1 unknown, 0 free, 100 wall
    car.get_scan()            # [(angle_deg, distance_m), ...]  car frame: 0 = front, +90 = left
    car.move(0.5)             # drive 50 cm forward (negative = backward), stops for obstacles
    car.turn(90)              # turn 90 deg left on the spot (negative = right)
    car.go_to(1.0, 0.5)       # drive to map point (1.0, 0.5), planning around walls on the SLAM map
    car.set_velocity(0.1, 0.0, duration=2.0)   # low level: v m/s, w rad/s
    car.stop()
    car.close()

2) As an HTTP server (any language / an LLM tool can call it)
    python3 car_agent.py --serve            (port 8765)
    curl localhost:8765/help
    curl localhost:8765/pose
    curl -X POST localhost:8765/move -d '{"distance": 0.5}'
"""
import json
import math
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import LaserScan, Imu
from tf2_ros import Buffer, TransformListener

from explore_frontier import (astar, shortcut, clearance_levels, wrap, yaw_of,
                              save_map_files, route_length, format_stats, EXPERIMENTS_DIR)

FRONT, REAR, HALF_W = 0.15, 0.10, 0.10      # car shape from the wheel axle centre (m)


class CarAgent:
    def __init__(self, max_speed=0.25, max_turn=1.2, stop_dist=0.15):
        """stop_dist: stop driving when something is this close in front of the bumper (or behind when reversing)"""
        self.max_v, self.max_w, self.stop_dist = max_speed, max_turn, stop_dist
        if not rclpy.ok():
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # Ctrl-C -> we can still send "stop"
        self.node = Node("car_agent")
        n = self.node
        self.pub = n.create_publisher(Twist, "cmd_vel", 10)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self._map = self._scan = self._odom = self._imu = self._trail = None
        self._t = {}
        self.t0 = time.time()                  # timer: from start (or start_timer()) to close()/save_map()
        self.driven_m, self.moving_s = 0.0, 0.0
        self._last_odom = None                 # (x, y, time) for the distance / moving-time counters
        self._job_t0 = time.time()
        n.create_subscription(OccupancyGrid, "map", lambda m: self._keep("map", m), map_qos)
        n.create_subscription(LaserScan, "scan", lambda m: self._keep("scan", m), qos_profile_sensor_data)
        n.create_subscription(Odometry, "odom", lambda m: self._keep("odom", m), 20)
        n.create_subscription(Imu, "imu", lambda m: self._keep("imu", m), qos_profile_sensor_data)
        n.create_subscription(Path, "trail", lambda m: self._keep("trail", m), 2)
        self.tfb = Buffer()
        self._tfl = TransformListener(self.tfb, n)
        self._lock = threading.Lock()
        self._cmd = (0.0, 0.0)
        self._until = 0.0                      # velocity command valid until (0 = until changed)
        self._active = False
        self._blocked = ""
        self._job = 0                          # every new motion cancels the previous one
        n.create_timer(0.1, self._tick)        # send the command 10x per second (the car stops after 0.5 s without)
        self._ex = MultiThreadedExecutor()
        self._ex.add_node(n)
        threading.Thread(target=self._ex.spin, daemon=True).start()
        self._laser_yaw = None
        self._wait_for_data()

    # ---------------- internals ----------------
    def _keep(self, name, msg):
        setattr(self, "_" + name, msg)
        now = time.time()
        self._t[name] = now
        if name == "odom":                     # count distance driven and time actually moving
            p, tw = msg.pose.pose.position, msg.twist.twist
            if self._last_odom is not None:
                lx, ly, lt = self._last_odom
                d = math.hypot(p.x - lx, p.y - ly)
                if d < 0.5:
                    self.driven_m += d
                if abs(tw.linear.x) > 0.01 or abs(tw.angular.z) > 0.05:
                    self.moving_s += min(now - lt, 0.5)
            self._last_odom = (p.x, p.y, now)

    def _wait_for_data(self, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self._scan is not None and self._odom is not None:
                return
            time.sleep(0.1)
        print("car_agent: warning - no /scan or /odom yet (is mapping.launch.py running?)", file=sys.stderr)

    def _tf(self, parent, child="base_link"):
        try:
            t = self.tfb.lookup_transform(parent, child, rclpy.time.Time()).transform
            return t.translation.x, t.translation.y, yaw_of(t.rotation)
        except Exception:
            return None

    def _points(self, max_r=1.0):
        """LiDAR points in the car frame (x forward, y left); max_r=None -> all"""
        s = self._scan
        if s is None:
            return []
        if max_r is None:
            max_r = s.range_max
        if self._laser_yaw is None:
            tf = self._tf("base_link", s.header.frame_id)
            if tf is None:
                return []
            self._laser_yaw = tf
        lx, ly, lyaw = self._laser_yaw
        out = []
        for i, r in enumerate(s.ranges):
            if s.range_min < r < max_r:
                a = s.angle_min + i * s.angle_increment + lyaw
                out.append((lx + r * math.cos(a), ly + r * math.sin(a)))
        return out

    def _blocked_for(self, v):
        """something within stop_dist in front (v > 0) or behind (v < 0) of the car body?"""
        if v == 0:
            return False
        for x, y in self._points():
            if abs(y) < HALF_W + 0.02:
                if v > 0 and 0 < x - FRONT < self.stop_dist:
                    return True
                if v < 0 and 0 < -REAR - x < self.stop_dist:
                    return True
        return False

    def _tick(self):
        with self._lock:
            if not self._active:
                return
            v, w = self._cmd
            if self._until and time.time() > self._until:      # timed command finished -> one last "stop"
                self._cmd, self._until, self._active = (0.0, 0.0), 0.0, False
                v = w = 0.0
            elif v and self._blocked_for(v):
                self._blocked = "obstacle in front" if v > 0 else "obstacle behind"
                v = 0.0
        self._send(v, w)

    def _send(self, v, w):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.pub.publish(t)

    def _set(self, v, w, duration=None, job=None):
        v = max(-self.max_v, min(self.max_v, float(v)))
        w = max(-self.max_w, min(self.max_w, float(w)))
        with self._lock:
            if job is not None and job != self._job:      # this motion was cancelled meanwhile
                return v, w
            self._cmd = (v, w)
            self._until = time.time() + duration if duration else 0.0
            self._active, self._blocked = True, ""
        return v, w

    def _halt(self):
        """stop the wheels (end of a motion; does not cancel anything)"""
        with self._lock:
            self._cmd, self._until, self._active = (0.0, 0.0), 0.0, False
        for _ in range(3):
            self._send(0.0, 0.0)

    def _new_job(self):
        self._job += 1
        self._job_t0 = time.time()
        return self._job

    def _odom_pose(self):
        o = self._odom
        if o is None:
            return None
        p = o.pose.pose
        return p.position.x, p.position.y, yaw_of(p.orientation)

    def _fresh(self, max_age=1.0):
        now = time.time()
        return now - self._t.get("scan", 0) < max_age and now - self._t.get("odom", 0) < max_age

    def _wait_fresh(self, job, wait=4.0):
        """data stale (Wi-Fi hiccup): stop and wait up to `wait` s. Returns seconds paused, or None = gave up"""
        self._halt()
        t = time.time()
        while time.time() - t < wait:
            if job != self._job:
                return None
            if self._fresh():
                return time.time() - t
            time.sleep(0.1)
        return None

    def _free_dist(self, forward=True):
        """free space (m) in front of the bumper / behind the rear inside the car's width"""
        best = 9.9
        for x, y in self._points(3.0):
            if abs(y) < HALF_W + 0.02:
                d = x - FRONT if forward else -REAR - x
                if 0 < d < best:
                    best = d
        return round(best, 3)

    # ================= reading =================
    def get_pose(self):
        """car position. frame 'map' = SLAM map (same as rviz); falls back to 'odom' (wheels+gyro) without a map"""
        for frame in ("map", "odom"):
            p = self._tf(frame)
            if p is not None:
                break
        else:
            p, frame = self._odom_pose(), "odom"
        if p is None:
            return {"error": "no pose yet (is mapping.launch.py running?)"}
        return {"x": round(p[0], 3), "y": round(p[1], 3), "yaw_deg": round(math.degrees(p[2]), 1), "frame": frame}

    def get_map(self):
        """SLAM map. grid[row, col]: row = y, col = x; -1 unknown, 0 free, 100 wall.
        cell (row, col) centre = (origin_x + (col+0.5)*res, origin_y + (row+0.5)*res)"""
        m = self._map
        if m is None:
            return None
        i = m.info
        g = np.asarray(m.data, dtype=np.int8).reshape(i.height, i.width)
        return {"grid": g, "resolution": i.resolution, "origin_x": i.origin.position.x,
                "origin_y": i.origin.position.y, "width": i.width, "height": i.height,
                "free_area_m2": round(float(np.count_nonzero((g >= 0) & (g < 50))) * i.resolution ** 2, 2)}

    def get_map_text(self, step=2):
        """small text version of the map for an LLM: '#' wall, '.' free, '?' unknown, 'R' robot.
        Cropped to the known area; the FIRST line is the TOP of the map (largest y), like rviz."""
        m = self.get_map()
        if m is None:
            return {"error": "no map yet"}
        g, res, step = m["grid"], m["resolution"], max(1, int(step))
        known = np.argwhere(g >= 0)
        if len(known) == 0:
            return {"error": "map is empty"}
        r0, c0 = np.maximum(known.min(0) - 2, 0)
        r1, c1 = np.minimum(known.max(0) + 3, g.shape)
        g = g[r0:r1, c0:c1]
        rows = []
        for r in range(0, g.shape[0], step):
            line = []
            for c in range(0, g.shape[1], step):
                b = g[r:r + step, c:c + step]
                line.append("#" if (b >= 50).any() else "." if (b >= 0).any() else "?")
            rows.append(line)
        cell = res * step
        ox, oy = m["origin_x"] + c0 * res, m["origin_y"] + r0 * res
        p = self.get_pose()
        if "x" in p and p["frame"] == "map":
            rr, cc = int((p["y"] - oy) / cell), int((p["x"] - ox) / cell)
            if 0 <= rr < len(rows) and 0 <= cc < len(rows[0]):
                rows[rr][cc] = "R"
        text = "\n".join("".join(l) for l in reversed(rows))
        return {"text": text, "cell_m": round(cell, 3),
                "bottom_left_x": round(ox, 3), "bottom_left_y": round(oy, 3),
                "note": "char at column i, line j counted from the BOTTOM line covers x = bottom_left_x + i*cell_m, "
                        "y = bottom_left_y + j*cell_m", "robot": p, "free_area_m2": m["free_area_m2"]}

    def get_scan(self, step=1):
        """LiDAR in the car frame: [(angle_deg, distance_m)], 0 = front, +90 = left, -90 = right.
        step > 1: one value per `step` degrees = the CLOSEST distance in that sector"""
        bins = {}
        step = max(1, int(step))
        for x, y in self._points(None):
            a = math.degrees(math.atan2(y, x))
            k = int(round(a / step) * step)
            k = k - 360 if k >= 180 else k
            d = math.hypot(x, y)
            if k not in bins or d < bins[k]:
                bins[k] = d
        return [(k, round(bins[k], 3)) for k in sorted(bins)]

    def get_status(self):
        now = time.time()
        o, imu = self._odom, self._imu
        with self._lock:
            (v, w), active, blocked = self._cmd, self._active, self._blocked
        return {
            "speed_mps": round(o.twist.twist.linear.x, 3) if o else None,
            "turn_rate_dps": round(math.degrees(o.twist.twist.angular.z), 1) if o else None,
            "gyro_z_dps": round(math.degrees(imu.angular_velocity.z), 1) if imu else None,
            "command": {"v": v, "w": w, "active": active},
            "blocked": blocked,
            "free_ahead_m": self._free_dist(True), "free_behind_m": self._free_dist(False),
            "data_age_s": {k: round(now - t, 2) for k, t in self._t.items()},
            "has_map": self._map is not None,
            "timer": {k: round(v, 2) if isinstance(v, float) else v for k, v in self.timer_stats().items()},
        }

    # ================= timer =================
    def start_timer(self):
        """restart the timer and the distance counter"""
        self.t0, self.driven_m, self.moving_s = time.time(), 0.0, 0.0
        return {"ok": True}

    def timer_stats(self):
        m = self._map
        area = 0.0
        if m is not None:
            g = np.asarray(m.data, dtype=np.int8)
            area = float(np.count_nonzero((g >= 0) & (g < 50))) * m.info.resolution ** 2
        return {"total_time_s": time.time() - self.t0, "moving_time_s": self.moving_s,
                "route_m": self.driven_m, "free_area_m2": area}

    def save_map(self, save_dir=EXPERIMENTS_DIR):
        """save like explore_frontier: <save_dir>/agent_<date>_<time>/ map.pgm/.yaml, map_color.png,
        map_color_path.png, stats.txt (time since start, moving time, metres driven, free area)"""
        if self._map is None:
            return {"ok": False, "reason": "no map yet"}
        tr = self._trail
        trail = [(p.pose.position.x, p.pose.position.y) for p in tr.poses] \
            if tr is not None and tr.header.frame_id == "map" else []
        stats = {"result": "saved by car_agent"}
        stats.update(self.timer_stats())
        if trail:
            stats["trail_m"] = float(route_length(trail))
        folder = save_map_files(self._map, trail, save_dir, "agent", stats)
        return {"ok": True, "folder": folder, "stats": format_stats(stats)}

    # ================= driving =================
    def set_velocity(self, v, w=0.0, duration=None):
        """v: m/s (+ forward), w: rad/s (+ left). duration: seconds, None = until the next command / stop().
        Cancels move/turn/go_to. Forward/backward speed is set to 0 when an obstacle is within stop_dist."""
        self._new_job()
        v, w = self._set(v, w, duration)
        return {"ok": True, "v": v, "w": w, "duration": duration}

    def stop(self):
        """stop now and cancel any running move/turn/go_to"""
        self._new_job()
        self._halt()
        return {"ok": True, "pose": self.get_pose()}

    def _done(self, ok, reason="", **extra):
        if not ok and reason != "cancelled":        # cancelled = a newer command already owns the wheels
            self._halt()
        r = {"ok": ok, "reason": reason, "pose": self.get_pose()}
        if reason != "cancelled":
            r["time_s"] = round(time.time() - self._job_t0, 1)    # how long this command took
        r.update(extra)
        return r

    def move(self, distance, speed=0.12, timeout=None):
        """drive straight `distance` m (negative = backward), holding the heading. Blocks until done."""
        job = self._new_job()
        start = self._odom_pose()
        if start is None:
            return self._done(False, "no odometry")
        x0, y0, th0 = start
        sgn = 1.0 if distance >= 0 else -1.0
        speed = max(0.05, min(abs(speed), self.max_v))
        timeout = timeout or abs(distance) / speed * 2.0 + 3.0
        t0, done = time.time(), 0.0
        while True:
            if job != self._job:
                return self._done(False, "cancelled", moved_m=round(done, 3))
            p = self._odom_pose()
            done = sgn * ((p[0] - x0) * math.cos(th0) + (p[1] - y0) * math.sin(th0))
            left = abs(distance) - done
            if left <= 0.01:
                break
            if time.time() - t0 > timeout:
                return self._done(False, "timeout (wheels stuck?)", moved_m=round(done, 3))
            if not self._fresh():
                paused = self._wait_fresh(job)
                if paused is None:
                    return self._done(False, "no LiDAR/odometry data (Wi-Fi?)", moved_m=round(done, 3))
                t0 += paused
                continue
            if self._blocked_for(sgn):
                why = "obstacle in front" if sgn > 0 else "obstacle behind"
                return self._done(False, why, moved_m=round(done, 3))
            v = sgn * min(speed, 0.8 * left + 0.05)            # slow down for the last few cm
            w = 2.0 * wrap(th0 - p[2])                         # keep the start heading
            self._set(v, w, job=job)
            time.sleep(0.05)
        self._halt()
        return self._done(True, moved_m=round(done, 3))

    def turn(self, angle_deg, speed=0.6, timeout=None):
        """turn on the spot by angle_deg (+ left / counter-clockwise, - right). speed in rad/s. Blocks until done.
        (with PI off the car really turns ~2.5x faster than commanded, so stop early by the measured turn rate)"""
        job = self._new_job()
        p = self._odom_pose()
        if p is None:
            return self._done(False, "no odometry")
        target, turned, last = math.radians(angle_deg), 0.0, p[2]
        speed = max(0.3, min(abs(speed), self.max_w))
        timeout = timeout or abs(target) / speed * 2.0 + 3.0
        t0 = time.time()
        while True:
            if job != self._job:
                return self._done(False, "cancelled", turned_deg=round(math.degrees(turned), 1))
            p = self._odom_pose()
            turned += wrap(p[2] - last)                        # adds up, so 360 or 720 deg also work
            last = p[2]
            left = target - turned
            rate = abs(self._odom.twist.twist.angular.z)
            if abs(left) < max(math.radians(2), 0.2 * rate):   # it keeps turning ~0.2 s after "stop"
                break
            if time.time() - t0 > timeout:
                return self._done(False, "timeout (wheels stuck?)", turned_deg=round(math.degrees(turned), 1))
            if not self._fresh():
                paused = self._wait_fresh(job)
                if paused is None:
                    return self._done(False, "no LiDAR/odometry data (Wi-Fi?)",
                                      turned_deg=round(math.degrees(turned), 1))
                t0 += paused
                continue
            self._set(0.0, math.copysign(min(speed, max(0.3, 1.0 * abs(left))), left), job=job)
            time.sleep(0.05)
        self._halt()
        time.sleep(0.4)                                        # let it settle, then report the real angle
        p = self._odom_pose()
        turned += wrap(p[2] - last)
        return self._done(True, turned_deg=round(math.degrees(turned), 1))

    def plan_path(self, x, y, radius=0.13, clearance=0.35):
        """A* route on the SLAM map from the car to (x, y) (same planner as explore_frontier).
        Returns (list of (x, y) waypoints, "") or (None, reason)."""
        m, p = self._map, self._tf("map")
        if m is None or p is None:
            return None, "no map / no map pose yet"
        res, h, w = m.info.resolution, m.info.height, m.info.width
        ox, oy = m.info.origin.position.x, m.info.origin.position.y
        g = np.asarray(m.data, dtype=np.int8).reshape(h, w)
        occ = g >= 50
        free = (g >= 0) & ~occ
        rh = max(1, int(radius / res + 1e-6))
        rs = max(rh + 1, int(round(clearance / res)))
        lvl = clearance_levels(occ, rs)
        ok = free & (lvl > rh)
        penalty = 1.0 + 4.0 * np.clip((rs + 1 - lvl) / float(rs + 1 - rh), 0.0, 1.0)
        cell = lambda px, py: (int((py - oy) / res), int((px - ox) / res))
        start = nearest_ok(ok, cell(p[0], p[1]), 8)
        goal = nearest_ok(ok, cell(x, y), max(1, int(0.3 / res)))
        if start is None:
            return None, "the car is too close to a wall on the map"
        if goal is None:
            return None, "goal is not free space on the map (wall, unknown or < %.2f m from a wall)" % radius
        cells = astar(ok, penalty, start, goal)
        if cells is None:
            return None, "no route to the goal on the map"
        cells = shortcut(ok, cells)
        pts = [(ox + (c + 0.5) * res, oy + (r + 0.5) * res) for r, c in cells[1:]]
        if not pts:
            pts = [(x, y)]
        if goal == cell(x, y):
            pts[-1] = (x, y)
        return pts, ""

    def go_to(self, x, y, speed=0.15, tolerance=0.15, plan=True, timeout=None):
        """drive to the map point (x, y). plan=True: route around walls on the SLAM map; False: straight line.
        Stops (ok=False) when something is in front of the bumper - call it again or move/turn first."""
        job = self._new_job()
        if plan:
            pts, why = self.plan_path(x, y)
            if pts is None:
                return self._done(False, why)
        else:
            pts = [(float(x), float(y))]
        p = self._tf("map")
        if p is None:
            return self._done(False, "no map pose yet")
        length = sum(math.dist(a, b) for a, b in zip([p[:2]] + pts[:-1], pts))
        speed = max(0.05, min(speed, self.max_v))
        timeout = timeout or length / speed * 2.5 + 10.0
        t0, i, rotating = time.time(), 0, False
        while True:
            if job != self._job:
                return self._done(False, "cancelled")
            p = self._tf("map")
            if p is None or not self._fresh():
                paused = self._wait_fresh(job)
                if paused is None:
                    return self._done(False, "no pose / LiDAR data (Wi-Fi?)")
                t0 += paused
                continue
            px, py, th = p
            tx, ty = pts[i]
            d = math.hypot(tx - px, ty - py)
            last = i == len(pts) - 1
            if not last and d < 0.15:
                i += 1
                continue
            if last and d < tolerance:
                break
            if time.time() - t0 > timeout:
                return self._done(False, "timeout", goal_dist_m=round(math.dist((px, py), pts[-1]), 2))
            a = wrap(math.atan2(ty - py, tx - px) - th)
            # > 40 deg off: turn on the spot until < 15 deg (hysteresis; gains are low because the real turn
            # rate is ~2.5x the command with PI off - higher gains made it swing left/right)
            if abs(a) > 0.7:
                rotating = True
            elif abs(a) < 0.25:
                rotating = False
            if rotating:
                v, w = 0.0, math.copysign(min(0.6, max(0.3, 1.0 * abs(a))), a)
            else:
                v = speed * max(0.3, math.cos(a))
                if last:
                    v = min(v, 0.5 * d + 0.05)
                w = max(-0.6, min(0.6, 0.8 * a))
                if self._blocked_for(v):
                    return self._done(False, "obstacle in front",
                                      goal_dist_m=round(math.dist((px, py), pts[-1]), 2))
            self._set(v, w, job=job)
            time.sleep(0.05)
        self._halt()
        return self._done(True, waypoints=len(pts), path_m=round(length, 2))

    # ================= picture / shutdown =================
    def map_png(self, scale=3):
        """PNG bytes of the map (cropped): white free, black wall, grey unknown, green route so far, red car"""
        m = self.get_map()
        if m is None:
            return None
        g, res, s = m["grid"], m["resolution"], max(1, int(scale))
        known = np.argwhere(g >= 0)
        r0, c0 = np.maximum(known.min(0) - 5, 0) if len(known) else (0, 0)
        r1, c1 = np.minimum(known.max(0) + 6, g.shape) if len(known) else g.shape
        g = g[r0:r1, c0:c1]
        img = np.full(g.shape + (3,), 160, np.uint8)
        img[(g >= 0) & (g < 50)] = 255
        img[g >= 50] = 0
        ox, oy = m["origin_x"] + c0 * res, m["origin_y"] + r0 * res
        to_rc = lambda x, y: (int((y - oy) / res), int((x - ox) / res))
        inside = lambda r, c: 0 <= r < g.shape[0] and 0 <= c < g.shape[1]
        tr = self._trail
        if tr is not None:
            for ps in tr.poses:
                r, c = to_rc(ps.pose.position.x, ps.pose.position.y)
                if inside(r, c):
                    img[r, c] = (0, 170, 0)
        p = self._tf("map")
        if p is not None:
            rad = max(1, int(0.08 / res))
            pr, pc = to_rc(p[0], p[1])
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    if dr * dr + dc * dc <= rad * rad and inside(pr + dr, pc + dc):
                        img[pr + dr, pc + dc] = (220, 0, 0)
            for k in range(int(0.25 / res)):                   # heading line (blue)
                r, c = to_rc(p[0] + k * res * math.cos(p[2]), p[1] + k * res * math.sin(p[2]))
                if inside(r, c):
                    img[r, c] = (0, 0, 255)
        img = np.repeat(np.repeat(img[::-1], s, 0), s, 1)      # flip: top of the picture = largest y
        return png_bytes(img)

    def close(self):
        try:
            self.stop()
            print("car_agent TIME  " + ",  ".join(format_stats(self.timer_stats())))
        finally:
            self._ex.shutdown()
            self.node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


def nearest_ok(ok, rc, max_rad):
    """nearest True cell of `ok` around rc (ring search), or None"""
    h, w = ok.shape
    r0, c0 = rc
    for rad in range(0, max_rad + 1):
        best = None
        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                r, c = r0 + dr, c0 + dc
                if max(abs(dr), abs(dc)) == rad and 0 <= r < h and 0 <= c < w and ok[r, c]:
                    d = dr * dr + dc * dc
                    if best is None or d < best[0]:
                        best = (d, (r, c))
        if best:
            return best[1]
    return None


def png_bytes(rgb):
    """tiny PNG encoder (no extra library)"""
    import struct
    import zlib
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


# ================= HTTP server =================
HELP = {
    "GET /pose": "car position {x, y (m), yaw_deg (0 = +x of the map, + = counter-clockwise), frame}",
    "GET /status": "speed, turn rate, free_ahead_m / free_behind_m, blocked reason, data ages",
    "GET /scan?step=10": "LiDAR [[angle_deg, distance_m]], car frame: 0 front, +90 left, -90 right, 180 back",
    "GET /map?step=2": "text map: '#' wall '.' free '?' unknown 'R' robot; first line = top (largest y)",
    "GET /map.png?scale=3": "picture of the map with route (green), car (red) and heading (blue)",
    "POST /move {distance, speed=0.12}": "drive straight (m, negative = backward)",
    "POST /turn {angle_deg, speed=0.8}": "turn on the spot (+ left, - right; speed rad/s)",
    "POST /goto {x, y, speed=0.15}": "drive to a map point, planning around walls",
    "POST /velocity {v, w, duration=1}": "raw speed command v m/s, w rad/s for duration s (max 5)",
    "POST /stop": "stop now, cancel any motion",
    "POST /save": "save the map to <final project>/experiments/agent_<date>_<time>/ (pictures + stats.txt)",
    "POST /timer/start": "restart the timer and the distance counter (GET /status shows them under 'timer')",
    "note": "move/turn/goto wait until finished and return {ok, reason, pose}; add \"wait\": false to return at once",
}


def serve(car, host="127.0.0.1", port=8765):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlparse, parse_qs

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _reply(self, obj, code=200, ctype="application/json"):
            body = obj if isinstance(obj, bytes) else json.dumps(obj, indent=1).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/help"):
                    return self._reply(HELP)
                if u.path == "/pose":
                    return self._reply(car.get_pose())
                if u.path == "/status":
                    return self._reply(car.get_status())
                if u.path == "/scan":
                    return self._reply(car.get_scan(int(q.get("step", 1))))
                if u.path == "/map":
                    return self._reply(car.get_map_text(int(q.get("step", 2))))
                if u.path == "/map.png":
                    png = car.map_png(int(q.get("scale", 3)))
                    return self._reply(png, ctype="image/png") if png else self._reply({"error": "no map yet"}, 503)
                self._reply({"error": "unknown path, see /help"}, 404)
            except Exception as e:
                self._reply({"error": repr(e)}, 500)

        def do_POST(self):
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                b = json.loads(self.rfile.read(n) or b"{}") if n else {}
                wait = b.pop("wait", True)
                job = None
                if u.path == "/stop":
                    return self._reply(car.stop())
                if u.path == "/save":
                    return self._reply(car.save_map())
                if u.path == "/timer/start":
                    return self._reply(car.start_timer())
                if u.path == "/velocity":
                    dur = max(0.05, min(5.0, float(b.get("duration", 1.0))))
                    return self._reply(car.set_velocity(float(b.get("v", 0)), float(b.get("w", 0)), dur))
                if u.path == "/move":
                    job = lambda: car.move(float(b["distance"]), float(b.get("speed", 0.12)))
                elif u.path == "/turn":
                    job = lambda: car.turn(float(b["angle_deg"]), float(b.get("speed", 0.6)))
                elif u.path == "/goto":
                    job = lambda: car.go_to(float(b["x"]), float(b["y"]), speed=float(b.get("speed", 0.15)),
                                            plan=bool(b.get("plan", True)))
                else:
                    return self._reply({"error": "unknown path, see /help"}, 404)
                if wait:
                    return self._reply(job())
                threading.Thread(target=job, daemon=True).start()
                self._reply({"ok": True, "started": u.path[1:]})
            except KeyError as e:
                self._reply({"error": "missing field %s" % e}, 400)
            except Exception as e:
                self._reply({"error": repr(e)}, 500)

    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    print("car_agent: HTTP on http://%s:%d  (try /help)   Ctrl-C = stop the car and quit" % (host, port))
    srv.serve_forever()


def main():
    import argparse
    ap = argparse.ArgumentParser(description="read pose/map and drive the car (for programs / AI agents)")
    ap.add_argument("--serve", action="store_true", help="run the HTTP server")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = also reachable from other computers")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--max-speed", type=float, default=0.25, help="m/s limit for every command")
    ap.add_argument("--no-save", action="store_true", help="--serve: do not save the map when quitting")
    a = ap.parse_args()
    car = CarAgent(max_speed=a.max_speed)
    try:
        if a.serve:
            serve(car, a.host, a.port)
        else:
            print(json.dumps({"pose": car.get_pose(), "status": car.get_status()}, indent=1))
            print(car.get_map_text(4).get("text", "(no map yet)"))
    except KeyboardInterrupt:
        pass
    finally:
        car.stop()
        if a.serve and not a.no_save:              # like explore_frontier: keep the map + times at the end
            try:
                r = car.save_map()
                print("map saved in %s" % r["folder"] if r.get("ok") else "map not saved: %s" % r.get("reason"))
            except Exception as e:
                print("saving the map failed: %r" % e)
        car.close()


if __name__ == "__main__":
    main()
