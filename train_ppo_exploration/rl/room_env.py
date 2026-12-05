#!/usr/bin/env python3
"""
room_env.py - gym-style simulator for HIGH-LEVEL room exploration (see ../RL_design.md).

One RL step = pick a goal cell on the robot-centred global map -> the built-in planner drives there
(Dijkstra on the robot's OWN map, like explore_frontier.py) while a simulated LD19 LiDAR builds the map.

    from room_env import RoomExploreEnv
    env = RoomExploreEnv(seed=0)
    obs, info = env.reset()
    while True:
        a = some_policy(obs)                 # int in [0, 128*128), must satisfy obs["mask"].flat[a]
        obs, r, terminated, truncated, info = env.step(a)
        if terminated or truncated: break

Observation (dict)
    "map"     float32 [5, 128, 128]  robot-centred, north-up, 0.25 m per cell (robot in cell (64, 64)):
              0 wall (any known wall in the 5x5 fine cells), 1 known-free fraction, 2 unknown fraction,
              3 trail (robot drove there), 4 reachable (the planner can drive there)
    "scalars" float32 [4]   sin(heading), cos(heading), coverage, time / max_time
    "mask"    bool [128, 128]  = channel 4: the only legal actions
    row index = +y (north), column = +x (east); obs arrays are [row, col] with row 0 = south edge.

Action: int a = r * 128 + c  ->  goal (x, y) = robot + ((c - 64 + 0.5) * 0.25, (r - 64 + 0.5) * 0.25)
Reward: r = (-dt + k * (gamma**dt * cov' - cov)) * reward_scale     (time + potential shaping)
        coverage = fraction of the true free space SEEN; episode ends at 95 % (terminated) or at max_time
        (truncated; default 120 s + 8 s per m2 of free space)
info:   dt (s), discount = gamma**dt (use it in GAE / TD targets: semi-MDP), coverage, time, blocked, ...

Everything is plain numpy + scipy. If gymnasium is installed the class is also a gymnasium.Env.
"""
import math

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

try:
    import gymnasium as _gym
    from gymnasium import spaces as _spaces
    _Base = _gym.Env
except Exception:          # gymnasium not installed: same API, no inheritance
    _gym, _spaces, _Base = None, None, object

RES = 0.05                 # m per fine cell (= slam_toolbox)
COARSE = 5                 # fine cells per observation cell -> 0.25 m
G = 128                    # observation size (cells)
HALF = G // 2
CHANNELS = ("wall", "free", "unknown", "trail", "reachable")
NB8 = [(-1, -1, 1.414), (-1, 0, 1.0), (-1, 1, 1.414), (0, -1, 1.0),
       (0, 1, 1.0), (1, -1, 1.414), (1, 0, 1.0), (1, 1, 1.414)]

DEFAULTS = dict(
    # --- episode
    max_time="auto",          # s: truncation; "auto" = 120 s + 8 s per m2 of free space (big offices need > 10 min)
    coverage_goal=0.95,       # terminate when this fraction of the true free space has been SEEN (known free or wall)
    macro_timeout=10.0,       # s: one RL step drives at most this long
    invalid_wait=1.0,         # s: time charged for an illegal action / a goal where the robot already is
    blocked_wait=1.0,         # s: extra time when the robot bumps into something it had not mapped (backing up)
    # --- reward
    k_shaping=100.0, gamma_per_s=0.995, reward_scale=0.01,
    # --- robot / planner (same numbers as explore_frontier.py)
    speed=0.15, turn_speed=1.0, robot_radius=0.11, collide_radius=0.10,
    clearance=0.35, through_unknown=True,
    # --- SLAM-like mapping
    slam_travel=0.15,         # m: integrate a scan only after driving this far (slam.yaml)
    update_on_rotation=False, # real car: turning on the spot did not update the map
    l_hit=0.85, l_miss=-0.4, l_max=5.0, occ_thresh=0.5, free_thresh=-0.2,
    # --- LiDAR (measured on the real car 2026-11-30, RL_design.md 2.2)
    beams=360, range_min=0.12, range_max=12.0,
    drop_dist=((0.12, 0.10), (2.0, 0.10), (4.0, 0.17), (4.5, 0.40), (6.0, 0.45), (8.0, 0.50), (12.0, 0.60)),
    drop_inc_max=0.04,        # extra drop at >= 60 deg incidence (random 0..this per episode)
    dark_frac=0.02, dark_p=0.9, partly_frac=0.07, partly_p=(0.3, 0.8), surface_tile=0.5,
    noise_sigma0=0.02, noise_sigma_k=0.01,
    randomize=0.5,            # +-50 % domain randomisation of the drop rates / surface fractions per episode
    # --- maps
    map_source="generate",    # "generate" (gen_maps.py, new map every reset) or "folder" (e.g. the 50 test maps)
    layouts=None,             # generate: subset of ("single_room","apartment","office","l_shape","hall")
    map_folder=None,          # folder: path with index.json + map_XXX.yaml/.pgm (load_maps.py format)
)


# ============================================================ helpers
def _shortcut(ok, cells, max_jump=60):
    """replace a jagged grid path by straight segments that stay in `ok` cells"""
    def clear(a, b):
        (r0, c0), (r1, c1) = a, b
        n = max(abs(r1 - r0), abs(c1 - c0))
        for i in range(1, n + 1):
            if not ok[round(r0 + (r1 - r0) * i / n), round(c0 + (c1 - c0) * i / n)]:
                return False
        return True
    if len(cells) < 3:
        return cells
    out, i = [cells[0]], 0
    while i < len(cells) - 1:
        j = min(len(cells) - 1, i + max_jump)
        while j > i + 1 and not clear(cells[i], cells[j]):
            j -= 1
        out.append(cells[j])
        i = j
    return out


def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


class RoomExploreEnv(_Base):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, seed=None, *, record_trajectory=False, **cfg):
        unknown = set(cfg) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown option(s): {sorted(unknown)}")
        self.cfg = dict(DEFAULTS, **cfg)
        self.rng = np.random.default_rng(seed)
        self._folder_maps = None
        self.record_trajectory = record_trajectory
        if _spaces is not None:
            self.observation_space = _spaces.Dict({
                "map": _spaces.Box(0.0, 1.0, (len(CHANNELS), G, G), np.float32),
                "scalars": _spaces.Box(-1.0, 1.0, (4,), np.float32),
                "mask": _spaces.MultiBinary((G, G)),
            })
            self.action_space = _spaces.Discrete(G * G)
        self.n_actions = G * G

    # ------------------------------------------------------------------ maps
    def _load_map(self):
        c = self.cfg
        if c["map_source"] == "folder":
            if self._folder_maps is None:
                from load_maps import load_all
                self._folder_maps = load_all(c["map_folder"])
            if self._map_index is not None:
                m = self._folder_maps[self._map_index % len(self._folder_maps)]
            else:
                m = self._folder_maps[int(self.rng.integers(len(self._folder_maps)))]
            g = m["grid"]
            occ, free = g == 100, g == 0
            sx, sy, syaw = m["start"]
            name = m["name"]
        else:
            import gen_maps
            idxs = [i for i, f in enumerate(gen_maps.LAYOUTS)
                    if c["layouts"] is None or f.__name__.replace("make_", "").replace("single", "single_room")
                    .replace("lshape", "l_shape") in c["layouts"]]
            idx = int(idxs[int(self.rng.integers(len(idxs)))])
            seed = int(self.rng.integers(1 << 31))
            p, kind = gen_maps.generate(idx, seed)
            occ, free = p.g == gen_maps.WALL, p.g == gen_maps.FREE
            sx, sy, syaw = gen_maps.pick_start(p, np.random.default_rng(seed + 1))
            name = f"gen_{kind}_{seed}"
        return occ, free, (float(sx), float(sy), float(syaw)), name

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        self._map_index = options.get("map_index")
        c = self.cfg
        self.gt_occ, self.gt_free, start, self.map_name = self._load_map()
        self.h, self.w = self.gt_occ.shape
        self.n_free = int(self.gt_free.sum())
        mt = c["max_time"]
        self.max_time = float(120.0 + 8.0 * self.n_free * RES * RES) if mt == "auto" else float(mt)
        # wall normals (for the incidence angle) and per-surface reflectivity
        sm = ndimage.gaussian_filter(self.gt_occ.astype(np.float32), 1.2)
        gy, gx = np.gradient(sm)
        nrm = np.hypot(gx, gy) + 1e-9
        self.nx, self.ny = (-gx / nrm).astype(np.float32), (-gy / nrm).astype(np.float32)
        self._episode_lidar()
        # robot + map state
        self.x, self.y, self.th = start
        self.L = np.zeros((self.h, self.w), np.float32)          # log-odds
        self.trail = np.zeros((self.h, self.w), bool)
        self.t = 0.0
        if self.record_trajectory:
            self.trajectory = [(self.t, self.x, self.y, self.th, 0)]
            self._trajectory_pose = self.trajectory[0][:4]
            self._trajectory_sample = 1
            self._trajectory_action = 0
        self.travel_since_scan = 0.0
        self.rot_since_scan = 0.0
        self.n_scans = 0
        self._mark_trail()
        self._scan()
        self.coverage = self._coverage()
        self.path_world = []
        return self._obs(), self._info(0.0, blocked=False, invalid=False)

    def _episode_lidar(self):
        """domain randomisation + persistent dark / partly dark surfaces (tiles of the true walls)"""
        c, rng = self.cfg, self.rng
        rnd = lambda: 1.0 + rng.uniform(-c["randomize"], c["randomize"])
        d = np.array(c["drop_dist"], np.float64)
        self.drop_d, self.drop_p = d[:, 0], np.clip(d[:, 1] * rnd(), 0.0, 0.95)
        self.drop_inc = rng.uniform(0.0, c["drop_inc_max"])
        tile = max(1, int(round(c["surface_tile"] / RES)))
        th, tw = -(-self.h // tile), -(-self.w // tile)
        u = rng.random((th, tw))
        pt = np.zeros((th, tw), np.float32)
        dark_f, part_f = c["dark_frac"] * rnd(), c["partly_frac"] * rnd()
        pt[u < dark_f] = c["dark_p"]
        part = (u >= dark_f) & (u < dark_f + part_f)
        pt[part] = rng.uniform(*c["partly_p"], size=int(part.sum()))
        self.surf_p = np.kron(pt, np.ones((tile, tile), np.float32))[:self.h, :self.w]
        self.sigma0, self.sigma_k = c["noise_sigma0"], c["noise_sigma_k"]

    # ------------------------------------------------------------------ LiDAR + mapping
    def _scan(self):
        c = self.cfg
        n = c["beams"]
        ang = self.th + np.arange(n) * (2 * math.pi / n)
        dx, dy = np.cos(ang), np.sin(ang)
        step = RES * 0.3                                   # 1.5 cm: does not jump over 5 cm chair legs
        s = np.arange(step, c["range_max"] + step, step)
        px = self.x + dx[:, None] * s[None, :]
        py = self.y + dy[:, None] * s[None, :]
        ci = np.floor(px / RES).astype(np.int32)
        ri = np.floor(py / RES).astype(np.int32)
        inside = (ci >= 0) & (ci < self.w) & (ri >= 0) & (ri < self.h)
        cc, rr = np.clip(ci, 0, self.w - 1), np.clip(ri, 0, self.h - 1)
        hit = self.gt_occ[rr, cc] & inside
        has = hit.any(1)
        k = np.where(has, hit.argmax(1), len(s) - 1)
        idx = np.arange(n)
        r_true = np.where(has, s[k], np.inf)
        # drop probability: distance table + incidence + surface
        hr, hc = rr[idx, k], cc[idx, k]
        cos_i = -(self.nx[hr, hc] * dx + self.ny[hr, hc] * dy)
        inc = np.degrees(np.arccos(np.clip(cos_i, -1, 1)))
        p = np.interp(r_true, self.drop_d, self.drop_p) + self.drop_inc * np.clip(inc / 60.0, 0, 1)
        p = 1.0 - (1.0 - np.clip(p, 0, 1)) * (1.0 - self.surf_p[hr, hc])
        ok = has & (r_true >= c["range_min"]) & (self.rng.random(n) >= p)
        r_fin = np.where(has, r_true, 0.0)
        r_meas = r_fin + self.rng.normal(0, 1, n) * (self.sigma0 + self.sigma_k * r_fin)
        r_meas = np.where(ok, np.clip(r_meas, c["range_min"], c["range_max"]), np.nan)
        # free cells: samples before the measured hit; hit cell: the measured end point
        free_s = (s[None, :] < (r_meas[:, None] - RES * 0.5)) & inside
        free_ids = np.unique((ri * self.w + ci)[free_s])
        okr = np.isfinite(r_meas)
        ex = self.x + dx[okr] * r_meas[okr]
        ey = self.y + dy[okr] * r_meas[okr]
        ec, er = np.floor(ex / RES).astype(np.int64), np.floor(ey / RES).astype(np.int64)
        good = (ec >= 0) & (ec < self.w) & (er >= 0) & (er < self.h)
        hit_ids = np.unique(er[good] * self.w + ec[good])
        free_ids = np.setdiff1d(free_ids, hit_ids, assume_unique=True)
        Lf = self.L.ravel()
        Lf[free_ids] = np.maximum(Lf[free_ids] + c["l_miss"], -c["l_max"])
        Lf[hit_ids] = np.minimum(Lf[hit_ids] + c["l_hit"], c["l_max"])
        self.touched_dirty = True
        self.n_scans += 1

    def _known(self):
        c = self.cfg
        occ = self.L > c["occ_thresh"]
        free = self.L < c["free_thresh"]
        return occ, free, ~(occ | free)

    def _coverage(self):
        """fraction of the true free space that has been SEEN (mapped as free, or as wall because of range
        noise right next to a wall) - the usual "explored area" definition"""
        _, _, unk = self._known()
        return float((~unk & self.gt_free).sum()) / max(1, self.n_free)

    # ------------------------------------------------------------------ planning on the robot's own map
    def _plan_graph(self):
        """Dijkstra from the robot over passable cells of the KNOWN map (like explore_frontier.plan)."""
        c = self.cfg
        occ, free, unk = self._known()
        rh = max(1, int(c["robot_radius"] / RES + 1e-6))
        rs = max(rh + 1, int(round(c["clearance"] / RES)))
        lvl = ndimage.distance_transform_edt(~occ)            # cells to the nearest known wall
        passable = free & (lvl > rh)
        penalty = 1.0 + 4.0 * np.clip((rs + 1 - lvl) / float(rs + 1 - rh), 0.0, 1.0)
        if c["through_unknown"]:
            nfree = ndimage.convolve(free.astype(np.int8), np.ones((3, 3), np.int8), mode="constant")
            spotty = unk & (nfree >= 3) & (lvl > rh)
            passable |= spotty
            penalty = penalty + 2.0 * spotty
        h, w = passable.shape
        r0, c0 = int(self.y / RES), int(self.x / RES)
        start = None
        for rad in range(0, 9):                                 # robot may stand in the grown-wall zone
            rr0, rr1, cc0, cc1 = max(0, r0 - rad), min(h, r0 + rad + 1), max(0, c0 - rad), min(w, c0 + rad + 1)
            sub = np.argwhere(passable[rr0:rr1, cc0:cc1])
            if len(sub):
                d = (sub[:, 0] + rr0 - r0) ** 2 + (sub[:, 1] + cc0 - c0) ** 2
                start = (int(sub[np.argmin(d), 0] + rr0), int(sub[np.argmin(d), 1] + cc0))
                break
        self.passable, self.lvl = passable, lvl
        self.dist = np.full(h * w, np.inf)
        self.pred = np.full(h * w, -9999, np.int64)
        if start is None:
            return
        ids = np.flatnonzero(passable.ravel())
        node = np.full(h * w, -1, np.int64)
        node[ids] = np.arange(len(ids))
        rows, cols, data = [], [], []
        pr, pc = np.divmod(ids, w)
        for dr, dc, stp in NB8:
            qr, qc = pr + dr, pc + dc
            m = (qr >= 0) & (qr < h) & (qc >= 0) & (qc < w)
            q = np.where(m, qr * w + qc, 0)
            m &= passable.ravel()[q]
            rows.append(node[ids[m]]); cols.append(node[q[m]])
            data.append(stp * penalty.ravel()[q[m]])
        A = csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(len(ids), len(ids)))
        s_node = node[start[0] * w + start[1]]
        d, p = dijkstra(A, directed=True, indices=s_node, return_predecessors=True)
        self.dist[ids] = d
        valid = p >= 0
        self.pred[ids[valid]] = ids[p[valid]]
        self.start_cell = start

    def _path_to(self, gid):
        cells, k = [], int(gid)
        while k >= 0:
            cells.append(divmod(k, self.w))
            k = int(self.pred[k])
        return cells[::-1]

    # ------------------------------------------------------------------ observation
    def _window(self, a, fill):
        """fine array -> robot-centred window of (G*COARSE)^2 fine cells, robot in coarse cell (HALF, HALF)"""
        n = G * COARSE
        r0 = int(self.y / RES) - HALF * COARSE - COARSE // 2
        c0 = int(self.x / RES) - HALF * COARSE - COARSE // 2
        out = np.full((n, n), fill, dtype=a.dtype)
        sr0, sr1 = max(0, r0), min(self.h, r0 + n)
        sc0, sc1 = max(0, c0), min(self.w, c0 + n)
        if sr1 > sr0 and sc1 > sc0:
            out[sr0 - r0:sr1 - r0, sc0 - c0:sc1 - c0] = a[sr0:sr1, sc0:sc1]
        self._win_origin = (r0, c0)
        return out.reshape(G, COARSE, G, COARSE)

    def _obs(self):
        self._plan_graph()
        occ, free, unk = self._known()
        reach = np.isfinite(self.dist).reshape(self.h, self.w)
        wall = self._window(occ, False).any(axis=(1, 3))
        frf = self._window(free, False).mean(axis=(1, 3))
        unf = self._window(unk, True).mean(axis=(1, 3))
        trl = self._window(self.trail, False).any(axis=(1, 3))
        rch = self._window(reach, False).any(axis=(1, 3))
        rch[HALF, HALF] = False                                 # "stay here" is not an action
        self.mask = rch
        m = np.stack([wall, frf, unf, trl, rch]).astype(np.float32)
        sc = np.array([math.sin(self.th), math.cos(self.th), self.coverage,
                       min(1.0, self.t / self.max_time)], np.float32)
        return {"map": m, "scalars": sc, "mask": rch.copy()}

    def action_to_world(self, a):
        r, c = divmod(int(a), G)
        return self.x + (c - HALF + 0.5) * COARSE * RES, self.y + (r - HALF + 0.5) * COARSE * RES

    def world_to_action(self, x, y):
        c = int(math.floor((x - self.x) / (COARSE * RES) + HALF))
        r = int(math.floor((y - self.y) / (COARSE * RES) + HALF))
        if 0 <= r < G and 0 <= c < G:
            return r * G + c
        return None

    def _goal_fine_cell(self, a):
        """reachable fine cell inside the chosen coarse cell, closest to its centre"""
        r, c = divmod(int(a), G)
        wr0, wc0 = self._win_origin
        fr0, fc0 = wr0 + r * COARSE, wc0 + c * COARSE
        best, bd = None, 1e9
        for i in range(COARSE):
            for j in range(COARSE):
                fr, fc = fr0 + i, fc0 + j
                if 0 <= fr < self.h and 0 <= fc < self.w and np.isfinite(self.dist[fr * self.w + fc]):
                    d = (i - COARSE // 2) ** 2 + (j - COARSE // 2) ** 2
                    if d < bd:
                        best, bd = fr * self.w + fc, d
        return best

    def _goal_fine_cell_xy(self, x, y, max_d=0.30):
        """reachable fine cell closest to the world point (x, y), at most max_d m away (replay of saved goals)"""
        r0, c0 = int(y / RES), int(x / RES)
        k = int(math.ceil(max_d / RES))
        best, bd = None, (max_d / RES) ** 2 + 1e-9
        for fr in range(max(0, r0 - k), min(self.h, r0 + k + 1)):
            for fc in range(max(0, c0 - k), min(self.w, c0 + k + 1)):
                if np.isfinite(self.dist[fr * self.w + fc]):
                    d = (fr - r0) ** 2 + (fc - c0) ** 2
                    if d < bd:
                        best, bd = fr * self.w + fc, d
        return best

    # ------------------------------------------------------------------ step
    def step(self, action, goal_xy=None):
        """goal_xy (optional, for replaying saved runs): drive to this exact world point (the closest reachable
        fine cell within 0.3 m) instead of the centre of the action's 0.25 m cell. Training never uses it."""
        c = self.cfg
        if self.record_trajectory:
            self._trajectory_action += 1
        cov0, t0 = self.coverage, self.t
        gid = self._goal_fine_cell(action) if 0 <= int(action) < G * G and self.mask.flat[int(action)] else None
        if gid is not None and goal_xy is not None:
            gid = self._goal_fine_cell_xy(*goal_xy) or gid
        blocked = invalid = False
        self.path_world = []
        if gid is None:
            invalid = True
            self.t += c["invalid_wait"]
        else:
            cells = _shortcut(self.passable, self._path_to(gid))
            pts = [((cc + 0.5) * RES, (rr + 0.5) * RES) for rr, cc in cells]
            self.path_world = pts
            blocked = self._drive(pts)
            if blocked:                                         # the real car stops, looks and backs up a bit
                self._scan()
                self.travel_since_scan = 0.0
                self.t += c["blocked_wait"]
            if self.t - t0 < 1e-6:                              # goal = where we already are
                self.t += c["invalid_wait"]
        if self.record_trajectory:
            self._record_motion()
            endpoint = (self.t, self.x, self.y, self.th, self._trajectory_action)
            if abs(self.trajectory[-1][0] - self.t) <= 1e-9:
                self.trajectory[-1] = endpoint
            else:
                self.trajectory.append(endpoint)
        self.coverage = self._coverage()
        dt = self.t - t0
        g = c["gamma_per_s"] ** dt
        reward = (-dt + c["k_shaping"] * (g * self.coverage - cov0)) * c["reward_scale"]
        terminated = self.coverage >= c["coverage_goal"]
        truncated = (not terminated) and self.t >= self.max_time
        obs = self._obs()
        if not terminated and not truncated and not self.mask.any():
            truncated = True                                    # nowhere to go (should not happen)
        return obs, float(reward), bool(terminated), bool(truncated), self._info(dt, blocked, invalid)

    def _collides(self, x, y):
        r = self.cfg["collide_radius"]
        k = int(math.ceil(r / RES))
        cr, cc = int(y / RES), int(x / RES)
        r0, r1, c0, c1 = cr - k, cr + k + 1, cc - k, cc + k + 1
        if r0 < 0 or c0 < 0 or r1 > self.h or c1 > self.w:
            return True
        yy, xx = np.mgrid[r0:r1, c0:c1]
        near = (((xx + 0.5) * RES - x) ** 2 + ((yy + 0.5) * RES - y) ** 2) <= r * r
        return bool((self.gt_occ[r0:r1, c0:c1] & near).any())

    def _drive(self, pts):
        """follow the path: turn on the spot, then drive straight; scan like slam_toolbox. Returns blocked."""
        c = self.cfg
        t_end = self.t + c["macro_timeout"]
        step = 0.05
        path_ids = None
        for tx, ty in pts[1:]:
            # turn
            dth = (math.atan2(ty - self.y, tx - self.x) - self.th + math.pi) % (2 * math.pi) - math.pi
            if abs(dth) > 0.05:
                self.t += abs(dth) / c["turn_speed"]
                self.th = (self.th + dth + math.pi) % (2 * math.pi) - math.pi
                if self.record_trajectory:
                    self._record_motion()
                self.rot_since_scan += abs(dth)
                if c["update_on_rotation"] and self.rot_since_scan >= 0.5:
                    self._scan(); self.rot_since_scan = 0.0
            # drive
            d = math.hypot(tx - self.x, ty - self.y)
            nst = max(1, int(math.ceil(d / step)))
            ux, uy = (tx - self.x) / nst, (ty - self.y) / nst
            for _ in range(nst):
                nx, ny = self.x + ux, self.y + uy
                if self._collides(nx, ny):
                    return True                                  # would hit something real: stop here
                self.x, self.y = nx, ny
                ds = math.hypot(ux, uy)
                self.t += ds / c["speed"]
                if self.record_trajectory:
                    self._record_motion()
                self.travel_since_scan += ds
                self._mark_trail()
                if self.travel_since_scan >= c["slam_travel"]:
                    self._scan()
                    self.travel_since_scan = self.rot_since_scan = 0.0
                    # a new wall on the remaining path -> stop, the agent re-decides
                    occ, _, _ = self._known()
                    if path_ids is None:
                        path_ids = self._path_cells(pts)
                    if occ.ravel()[path_ids].any():
                        return True
                if self.t >= t_end:
                    return False
        return False

    def _record_motion(self):
        """Sample the executed segment at 0.2 s intervals in simulation time."""
        t0, x0, y0, heading0 = self._trajectory_pose
        if self.t > t0:
            d_heading = (self.th - heading0 + math.pi) % (2 * math.pi) - math.pi
            while (sample_time := self._trajectory_sample / 5) <= self.t:
                fraction = (sample_time - t0) / (self.t - t0)
                heading = heading0
                if d_heading:
                    heading = (heading0 + fraction * d_heading + math.pi) % (2 * math.pi) - math.pi
                self.trajectory.append((sample_time, x0 + fraction * (self.x - x0),
                                        y0 + fraction * (self.y - y0), heading, self._trajectory_action))
                self._trajectory_sample += 1
        self._trajectory_pose = (self.t, self.x, self.y, self.th)

    def _path_cells(self, pts):
        ids = []
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            n = max(1, int(math.hypot(bx - ax, by - ay) / RES))
            for i in range(n + 1):
                x, y = ax + (bx - ax) * i / n, ay + (by - ay) * i / n
                ids.append(int(y / RES) * self.w + int(x / RES))
        return np.unique(np.array(ids, np.int64))

    def _mark_trail(self):
        r, c = int(self.y / RES), int(self.x / RES)
        self.trail[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = True

    def _info(self, dt, blocked, invalid):
        return {"dt": dt, "discount": self.cfg["gamma_per_s"] ** dt, "coverage": self.coverage, "time": self.t,
                "blocked": blocked, "invalid": invalid, "n_scans": self.n_scans, "map": self.map_name,
                "max_time": self.max_time,
                "pose": (self.x, self.y, self.th)}

    # ------------------------------------------------------------------ rendering
    def render(self):
        """RGB image of the true map (faint), the robot's map, trail, last path and the robot."""
        occ, free, unk = self._known()
        img = np.full((self.h, self.w, 3), 0.55, np.float32)
        img[self.gt_occ] = (0.42, 0.42, 0.46)
        img[self.gt_free & unk] = (0.70, 0.72, 0.76)
        img[free] = (0.98, 0.97, 0.93)
        img[occ] = (0.10, 0.15, 0.30)
        img[self.trail] = (0.2, 0.7, 0.3)
        for (ax, ay), (bx, by) in zip(self.path_world, self.path_world[1:]):
            n = max(1, int(math.hypot(bx - ax, by - ay) / RES))
            for i in range(n + 1):
                r, c = int((ay + (by - ay) * i / n) / RES), int((ax + (bx - ax) * i / n) / RES)
                if 0 <= r < self.h and 0 <= c < self.w:
                    img[r, c] = (0.2, 0.4, 1.0)
        rr, cc = int(self.y / RES), int(self.x / RES)
        yy, xx = np.ogrid[:self.h, :self.w]
        img[(yy - rr) ** 2 + (xx - cc) ** 2 <= 9] = (0.9, 0.1, 0.1)
        for i in range(8):
            r, c = int((self.y + i * RES * math.sin(self.th)) / RES), int((self.x + i * RES * math.cos(self.th)) / RES)
            if 0 <= r < self.h and 0 <= c < self.w:
                img[r, c] = (1.0, 0.8, 0.0)
        return (img[::-1] * 255).astype(np.uint8)               # row 0 = top (north) for image viewers
