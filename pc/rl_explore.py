#!/usr/bin/env python3
"""
rl_explore.py - explore the rooms with the trained RL policy (PPO + U-Net, model/) on the real car.

The policy only decides WHERE to go next (one cell of the 128 x 128 robot-centred map, like in the simulator);
driving there is explore_frontier's (this class INHERITS FrontierExplorer): path planning on the live SLAM map,
pure pursuit, the live LiDAR safety check, escape moves, give-up. One RL step = drive to the chosen cell for at
most macro_s (10 s, as in the simulator), then ask the policy again.

The observation is built exactly like rl/room_env.py (_obs, _plan_graph, _window): 5 x 128 x 128, 0.25 m cells,
robot-centred, north-up (map frame); channels wall / free fraction / unknown fraction / trail / reachable; scalars
sin(heading), cos(heading), coverage, time fraction; mask = reachable cells minus the robot's own cell.
NOT available on the real car: the true free area. The simulator gave the policy coverage = seen / TRUE free area
and time / (120 + 8 x TRUE area); here they are estimated with area_m2 (the free floor area you expect, default 23).

The policy does not decide when the rooms are done (the simulator stopped at 95 % of the true area), so the stop
rules are explore_frontier's: no reachable open edge left, the map stopped growing, or the time limit.

Run (mapping.launch.py running, nothing else driving the car):
    python3 rl_explore.py
    python3 rl_explore.py --ros-args -p area_m2:=30.0 -p ckpt:=/path/to/ckpt.pt -p sample:=true
Output like explore_frontier: final project/experiments/rl_explore_<date>_<time>/ (map, pictures, stats.txt)
+ rl_steps.csv (every decision: time, pose, chosen cell, goal, value, estimated coverage).
    python3 rl_explore.py --obs-test <experiments/room_... folder>    # offline: observation + choice on a saved map
"""
import csv
import glob
import math
import os
import sys
import time

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(ROOT, "train_ppo_exploration", "model"))

# ---- simulator constants (rl/room_env.py) - the policy was trained with exactly these
G, COARSE, HALF = 128, 5, 64
SIM_ROBOT_RADIUS = 0.11           # room_env DEFAULTS robot_radius (the "reachable" channel / mask)


def default_ckpt():
    c = sorted(glob.glob(os.path.join(ROOT, "model_checkpoints", "*.pt")), key=os.path.getmtime)
    return c[-1] if c else ""


# ===================================================================================================  observation
def build_obs(g, res, ox, oy, x, y, th, trail_pts, coverage, tfrac):
    """g: int8 occupancy [rows, cols] (row 0 = y = oy, like nav_msgs/OccupancyGrid). Returns
    (maps float32 [5, G, G], scalars float32 [4], mask bool [G, G], win_origin (r0, c0), reach bool [rows, cols])"""
    h, w = g.shape
    occ = g >= 50
    free = (g >= 0) & (g < 50)
    unk = g < 0
    # reachable = room_env._plan_graph: free cells further than robot_radius from a known wall, plus "spotty"
    # unknown cells (>= 3 free neighbours, 3x3 incl. itself), connected to the robot (Dijkstra there = connectivity)
    rh = max(1, int(SIM_ROBOT_RADIUS / res + 1e-6))
    lvl = ndimage.distance_transform_edt(~occ)
    passable = free & (lvl > rh)
    nfree = ndimage.convolve(free.astype(np.int8), np.ones((3, 3), np.int8), mode="constant")
    passable |= unk & (nfree >= 3) & (lvl > rh)
    r0, c0 = int((y - oy) / res), int((x - ox) / res)
    start = None
    for rad in range(0, 9):
        rr0, rr1, cc0, cc1 = max(0, r0 - rad), min(h, r0 + rad + 1), max(0, c0 - rad), min(w, c0 + rad + 1)
        sub = np.argwhere(passable[rr0:rr1, cc0:cc1])
        if len(sub):
            d = (sub[:, 0] + rr0 - r0) ** 2 + (sub[:, 1] + cc0 - c0) ** 2
            k = int(np.argmin(d))
            start = (int(sub[k, 0] + rr0), int(sub[k, 1] + cc0))
            break
    reach = np.zeros_like(passable)
    if start is not None:
        lab, _ = ndimage.label(passable, structure=np.ones((3, 3)))
        reach = lab == lab[start]
    # trail: 3 x 3 fine cells around every recorded pose (room_env._mark_trail)
    trail = np.zeros((h, w), bool)
    for px, py in trail_pts:
        r, c = int((py - oy) / res), int((px - ox) / res)
        trail[max(0, r - 1):max(0, r + 2), max(0, c - 1):max(0, c + 2)] = True
    # robot-centred window (room_env._window)
    n = G * COARSE
    wr0 = r0 - HALF * COARSE - COARSE // 2
    wc0 = c0 - HALF * COARSE - COARSE // 2

    def window(a, fill):
        out = np.full((n, n), fill, dtype=a.dtype)
        sr0, sr1 = max(0, wr0), min(h, wr0 + n)
        sc0, sc1 = max(0, wc0), min(w, wc0 + n)
        if sr1 > sr0 and sc1 > sc0:
            out[sr0 - wr0:sr1 - wr0, sc0 - wc0:sc1 - wc0] = a[sr0:sr1, sc0:sc1]
        return out.reshape(G, COARSE, G, COARSE)

    wall = window(occ, False).any(axis=(1, 3))
    frf = window(free, False).mean(axis=(1, 3))
    unf = window(unk, True).mean(axis=(1, 3))
    trl = window(trail, False).any(axis=(1, 3))
    rch = window(reach, False).any(axis=(1, 3))
    rch[HALF, HALF] = False
    maps = np.stack([wall, frf, unf, trl, rch]).astype(np.float32)
    scalars = np.array([math.sin(th), math.cos(th), coverage, min(1.0, tfrac)], np.float32)
    return maps, scalars, rch.copy(), (wr0, wc0), reach


def goal_of_action(a, win_origin, reach, res, ox, oy):
    """room_env._goal_fine_cell: the reachable fine cell inside the chosen coarse cell closest to its centre"""
    r, c = divmod(int(a), G)
    fr0, fc0 = win_origin[0] + r * COARSE, win_origin[1] + c * COARSE
    h, w = reach.shape
    best, bd = None, 1e9
    for i in range(COARSE):
        for j in range(COARSE):
            fr, fc = fr0 + i, fc0 + j
            if 0 <= fr < h and 0 <= fc < w and reach[fr, fc]:
                d = (i - COARSE // 2) ** 2 + (j - COARSE // 2) ** 2
                if d < bd:
                    best, bd = (fr, fc), d
    if best is None:
        return None
    return ox + (best[1] + 0.5) * res, oy + (best[0] + 0.5) * res


class Policy:
    def __init__(self, ckpt, sample=False, threads=4):
        import torch
        from unet import UNetPolicy
        self.torch = torch
        torch.set_num_threads(threads)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.net = UNetPolicy(widths=tuple(ck["widths"]), blocks=ck["blocks"]).eval()
        self.net.load_state_dict(ck["model"])
        self.sample = sample
        self.info = f"{os.path.basename(ckpt)} ({ck.get('steps', '?')} training steps)"

    def __call__(self, maps, scalars, mask, banned=None):
        t = self.torch
        m = mask.copy()
        if banned is not None:
            m &= ~banned
        if not m.any():
            return None, float("nan")
        with t.no_grad():
            logits, v = self.net(t.from_numpy(maps)[None], t.from_numpy(scalars)[None], t.from_numpy(m)[None])
        if self.sample:
            a = int(t.multinomial(t.softmax(logits, -1), 1).item())
        else:
            a = int(logits.argmax(-1).item())
        return a, float(v.item())


# ===================================================================================================  robot node
def make_rl_class():
    import explore_frontier as ef

    class RLExplorer(ef.FrontierExplorer):
        def __init__(self):
            super().__init__()                         # explore_frontier's driving parameters all still work
            p = lambda n, d: self.declare_parameter(n, d).value
            ckpt = p("ckpt", default_ckpt())
            self.area_m2 = p("area_m2", 23.0)          # expected free floor area (for coverage / time inputs)
            self.macro_s = p("macro_s", 10.0)          # s: one RL step drives at most this long (simulator: 10)
            # quicker end in RL mode: once est. coverage >= end_cov, stop if the free area grew < end_gain m2
            # in the last end_window s (the policy was trained only up to 95 % coverage)
            self.end_cov = p("end_cov", 0.95)
            self.end_window = p("end_window", 10.0)
            self.end_gain = p("end_gain", 0.05)
            self.cov_est = 0.0
            sample = p("sample", False)                # false = always the best cell (argmax)
            self.bump_accel = 1e9                      # IMU bump detection off (threshold not tuned yet)
            if not ckpt or not os.path.exists(ckpt):
                raise SystemExit(f"checkpoint not found: '{ckpt}' (set -p ckpt:=...)")
            self.policy = Policy(ckpt, sample)
            self.max_time_sim = 120.0 + 8.0 * self.area_m2
            self.t_rl0 = None
            self.t_decision = -1e9
            self.n_steps = 0
            self.failed = []                           # goals that could not be reached (banned for a while)
            self.steps_log = []
            self.get_logger().info(f"RL explorer: policy {self.policy.info}, area_m2 {self.area_m2:.0f}, "
                                   f"{'sampling' if sample else 'argmax'}")

        # ---------- one RL decision
        def decide(self, x, y, th, t):
            mm = self.map
            res, h, w = mm.info.resolution, mm.info.height, mm.info.width
            ox, oy = mm.info.origin.position.x, mm.info.origin.position.y
            g = np.asarray(mm.data, np.int8).reshape(h, w)
            if self.t_rl0 is None:
                self.t_rl0 = t
            known_free = float(((g >= 0) & (g < 50)).sum()) * res * res
            coverage = min(0.99, known_free / max(self.area_m2, 1.0))
            self.cov_est = coverage
            tfrac = (t - self.t_rl0) / self.max_time_sim
            maps, sc, mask, win, reach = build_obs(g, res, ox, oy, x, y, th, self.own_trail, coverage, tfrac)
            banned = np.zeros((G, G), bool)            # cells of goals that failed recently
            for fx, fy, ft in self.failed:
                if t - ft < 60.0:
                    c = int(math.floor((fx - x) / (COARSE * res) + HALF))
                    r = int(math.floor((fy - y) / (COARSE * res) + HALF))
                    banned[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = True
            a, v = self.policy(maps, sc, mask, banned)
            if a is None:
                return None
            goal = goal_of_action(a, win, reach, res, ox, oy)
            self.n_steps += 1
            r, c = divmod(a, G)
            row = {"step": self.n_steps, "t_s": round(t - self.t_rl0, 1), "x": round(x, 2), "y": round(y, 2),
                   "cell_r": r, "cell_c": c, "goal_x": round(goal[0], 2) if goal else "",
                   "goal_y": round(goal[1], 2) if goal else "", "value": round(v, 3),
                   "coverage_est": round(coverage, 3), "known_free_m2": round(known_free, 1)}
            self.steps_log.append(row)
            if goal is not None:
                self.get_logger().info(f"RL step {self.n_steps}: cell ({r - HALF:+d}, {c - HALF:+d}) -> goal "
                                       f"({goal[0]:+.2f}, {goal[1]:+.2f}), {math.hypot(goal[0] - x, goal[1] - y):.1f}"
                                       f" m away; V {v:+.2f}, est. coverage {coverage:.2f}")
            return goal

        # ---------- explore_frontier hooks
        def replan(self, x, y, th, t):
            # stop rules (explore_frontier's): no reachable open edge left / map stopped growing
            if self.goal is None or t - self.t_decision > self.macro_s:
                if self.cov_est >= self.end_cov and self.map_still(t):
                    self.end_reason = f"est. coverage {self.cov_est:.2f} and the map stopped growing"
                    self.done = True
                    return
                if self.map_stopped_growing(t):
                    self.end_reason = "map stopped growing"
                    self.done = True
                    return
                saved_goal, self.goal = self.goal, None
                edges = self.plan(x, y, th)            # frontier search only (also feeds map_stopped_growing)
                self.goal = saved_goal
                if edges is None and route_ok(self, t):
                    self.get_logger().info("no reachable open edge left -> DONE")
                    self.end_reason = "finished"
                    self.done = True
                    return
                goal = self.decide(x, y, th, t)
                if goal is None:
                    self.get_logger().warn("the policy has no legal cell (car not on free map space?) - waiting")
                    return
                self.goal, self.goal_cluster = goal, []
                self.t_decision, self.t_goal, self.best_d, self.t_progress = t, t, 1e9, t
                self.bumps_this_goal = 0
            # path to the policy's goal (explore_frontier's planner, "route home" with the goal as home)
            saved = self.start
            self.start = self.goal
            try:
                res = self.plan(x, y, th, home=True)
            finally:
                self.start = saved
            if res is None:
                self.get_logger().warn("no path to the policy's goal -> ask the policy again (goal banned 60 s)")
                self.failed.append((self.goal[0], self.goal[1], t))
                self.goal, self.path, self.t_decision = None, [], -1e9
                return
            goal, self.path = res
            self.path_cum = [0.0]
            for a_, b_ in zip(self.path, self.path[1:]):
                self.path_cum.append(self.path_cum[-1] + math.hypot(b_[0] - a_[0], b_[1] - a_[1]))
            self.goal_budget = max(30.0, 4.0 * self.path_cum[-1] / max(self.v, 0.05))
            self.goal = goal
            self.t_plan = t
            self.publish_path()

        def map_still(self, t):
            """True if the free area grew less than end_gain m2 during the last end_window s"""
            old = [a for ts, a in self.area_hist if ts <= t - self.end_window]
            if not old or not self.area_hist:
                return False
            gain = self.area_hist[-1][1] - old[-1]
            if gain < self.end_gain:
                self.get_logger().info(f"est. coverage {self.cov_est:.2f} >= {self.end_cov:.2f} and the map grew only "
                                       f"{gain:.2f} m2 in the last {self.end_window:.0f} s -> DONE")
                return True
            return False

        def give_up_goal(self, why, t, pts=None):
            if self.goal is not None:
                self.failed.append((self.goal[0], self.goal[1], t))
            super().give_up_goal(why, t, pts)
            self.t_decision = -1e9

        def save_map(self):
            self.saved = True
            if self.map is None:
                return
            try:
                trail = self.own_trail
                if self.trail_msg is not None and self.trail_msg.header.frame_id == "map" and self.trail_msg.poses:
                    trail = [(q.pose.position.x, q.pose.position.y) for q in self.trail_msg.poses]
                if self.t_end is None:
                    self.t_end, self.end_reason = self.now(), "stopped by Ctrl-C"
                    self.get_logger().info("TIME  " + ",  ".join(ef.format_stats(self.stats(trail))))
                folder = ef.save_map_files(self.map, trail, self.save_dir, "rl_explore", self.stats(trail))
                with open(os.path.join(folder, "rl_steps.csv"), "w", newline="") as f:
                    if self.steps_log:
                        wr = csv.DictWriter(f, fieldnames=list(self.steps_log[0]))
                        wr.writeheader()
                        wr.writerows(self.steps_log)
                with open(os.path.join(folder, "stats.txt"), "a") as f:
                    f.write(f"policy: {self.policy.info}\nrl_steps: {self.n_steps}\narea_m2 (assumed): "
                            f"{self.area_m2}\n")
                self.get_logger().info(f"map saved in {folder}")
            except Exception as e:
                self.get_logger().error(f"saving the map failed: {e}")
            self.finished = True

    def route_ok(node, t):
        """do not stop in the first seconds: SLAM adds a scan only after 0.15 m of driving (spotty first map)"""
        return ef.route_length(node.own_trail) >= 1.0 or t - (node.t_rl0 or t) > 60.0

    return RLExplorer


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(args=sys.argv, signal_handler_options=SignalHandlerOptions.NO)
    node = make_rl_class()()
    node.finished = False
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.05)
    except (KeyboardInterrupt, ExternalShutdownException, RuntimeError):
        pass
    finally:
        for _ in range(3):
            node.drive(0, 0)
        if not node.saved:
            node.save_map()
        node.destroy_node()
        rclpy.try_shutdown()


# ===================================================================================================  offline test
def obs_test(folder, ckpt=None, area=23.0):
    """observation + the policy's choice on a saved map (no ROS, no car); writes obs_test.png into the folder"""
    sys.path.insert(0, os.path.join(ROOT, "train_ppo_exploration", "rl"))
    from load_maps import load_map
    m = load_map(os.path.join(folder, "map.yaml"))
    g, res, (ox, oy, _) = m["grid"], m["resolution"], m["origin"]
    free = np.argwhere(g == 0)
    pol = Policy(ckpt or default_ckpt())
    print("policy:", pol.info)
    rng = np.random.default_rng(0)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.5))
    for k in range(4):
        r, c = free[rng.integers(len(free))]
        x, y, th = ox + (c + 0.5) * res, oy + (r + 0.5) * res, float(rng.uniform(-math.pi, math.pi))
        known = float((g == 0).sum()) * res * res
        t0 = time.time()
        maps, sc, mask, win, reach = build_obs(g, res, ox, oy, x, y, th, [(x, y)], min(0.99, known / area), 0.3)
        t1 = time.time()
        a, v = pol(maps, sc, mask)
        t2 = time.time()
        goal = goal_of_action(a, win, reach, res, ox, oy)
        print(f"pose ({x:+.2f},{y:+.2f}): {int(mask.sum())} legal cells, obs {1000*(t1-t0):.0f} ms, policy "
              f"{1000*(t2-t1):.0f} ms -> cell {divmod(a, G)}, goal ({goal[0]:+.2f},{goal[1]:+.2f}), "
              f"{math.hypot(goal[0]-x, goal[1]-y):.1f} m away, V {v:+.2f}, reachable at goal: "
              f"{bool(reach[int((goal[1]-oy)/res), int((goal[0]-ox)/res)])}")
        if k == 0:
            names = ["wall", "free fraction", "unknown fraction", "trail", "reachable"]
            for i in range(5):
                ax = axs.flat[i]
                ax.imshow(maps[i], origin="lower", cmap="Greys" if i != 4 else "Blues", vmin=0, vmax=1)
                ax.set_title(names[i])
                ax.plot(HALF, HALF, "o", color="#e4572e", ms=5)
                ax.plot(a % G, a // G, "x", color="#e4572e", ms=9, mew=2)
            axs.flat[5].axis("off")
            axs.flat[5].text(0, 0.5, f"robot = dot, chosen cell = x\nV {v:+.2f}\nscalars {np.round(sc, 2)}",
                             fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "obs_test.png"), dpi=110)
    print("picture:", os.path.join(folder, "obs_test.png"))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--obs-test":
        obs_test(sys.argv[2])
    else:
        main()
