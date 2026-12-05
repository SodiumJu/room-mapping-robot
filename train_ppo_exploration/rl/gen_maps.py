#!/usr/bin/env python3
"""
Procedural indoor floor-plan generator -> ROS map_server format (map.pgm + map.yaml) + PNG preview with scale bar.

Ground-truth maps (fully known): free = 254, wall/obstacle = 0, outside the building = 205 (unknown).
Resolution 0.05 m / cell (same as slam_toolbox on the real car). Origin = bottom-left corner (0, 0).

Layouts: single room, apartment (BSP split into rooms + doors), office (corridor + rooms), L-shaped home,
open hall / warehouse with many obstacles. Furniture is drawn the way a LiDAR ~10 cm above the floor sees it:
solid blocks (beds, sofas, cabinets, boxes) and *legs only* for tables and chairs.
Every map is checked: a robot of radius ROBOT_R can reach all free space (doors never blocked).
"""
import json
import math
import os
import sys

import numpy as np
from scipy import ndimage

RES = 0.05            # m per cell
ROBOT_R = 0.15        # m, navigability check (real car: 20 cm wide)
UNKNOWN, FREE, WALL = 0, 1, 2


def m2c(m):
    return max(1, int(round(m / RES)))


class Plan:
    def __init__(self, Wm, Hm, rng):
        self.rng = rng
        self.pad = m2c(0.5)
        self.w = m2c(Wm) + 2 * self.pad
        self.h = m2c(Hm) + 2 * self.pad
        self.g = np.full((self.h, self.w), UNKNOWN, np.uint8)     # row 0 = y = 0 (bottom)
        self.t = m2c(rng.choice([0.10, 0.15]))                    # wall thickness (cells)
        self.doors = []          # door rectangles (r0, r1, c0, c1)
        self.rooms = []          # room interior rectangles (r0, r1, c0, c1)
        self.keepout = np.zeros_like(self.g, bool)

    # ----- drawing -----
    def rect(self, r0, r1, c0, c1, v):
        self.g[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)] = v

    def building(self, mask):
        """mask: True = inside the building (including outer walls)"""
        self.g[mask] = FREE
        inner = ndimage.binary_erosion(mask, iterations=self.t, border_value=0)
        self.g[mask & ~inner] = WALL
        self.inside = inner

    def door_ok(self, r0, r1, c0, c1):
        for d in self.doors:
            if r0 < d[1] + 4 and d[0] - 4 < r1 and c0 < d[3] + 4 and d[2] - 4 < c1:
                return False
        return True

    def add_door(self, r0, r1, c0, c1):
        self.rect(r0, r1, c0, c1, FREE)
        self.doors.append((r0, r1, c0, c1))
        k = m2c(0.6)
        self.keepout[max(r0 - k, 0):r1 + k, max(c0 - k, 0):c1 + k] = True

    def wall_with_door(self, axis, s, a0, a1, door=True):
        """axis 'v': vertical wall at column s spanning rows a0..a1; 'h': horizontal wall at row s, cols a0..a1"""
        t = self.t
        if axis == "v":
            self.rect(a0, a1, s, s + t, WALL)
        else:
            self.rect(s, s + t, a0, a1, WALL)
        if not door:
            return
        dw = m2c(self.rng.uniform(0.7, 1.0))
        lo, hi = a0 + m2c(0.15), a1 - m2c(0.15) - dw
        if hi <= lo:
            lo, hi = a0, max(a0 + 1, a1 - dw)
        p = int(self.rng.integers(lo, hi + 1))
        if axis == "v":
            self.add_door(p, p + dw, s, s + t)
        else:
            self.add_door(s, s + t, p, p + dw)

    # ----- layouts -----
    def bsp(self, r0, r1, c0, c1, min_room, depth=0, max_depth=4, stop_p=0.25):
        """split the interior rectangle into rooms with walls + doors"""
        hgt, wid = r1 - r0, c1 - c0
        can_v = wid >= 2 * min_room + self.t
        can_h = hgt >= 2 * min_room + self.t
        if depth >= max_depth or not (can_v or can_h) or (depth > 0 and self.rng.random() < stop_p):
            self.rooms.append((r0, r1, c0, c1))
            return
        axis = "v" if (can_v and (not can_h or wid > hgt or (wid == hgt and self.rng.random() < 0.5))) else "h"
        for _ in range(20):
            if axis == "v":
                s = int(self.rng.integers(c0 + min_room, c1 - min_room - self.t + 1))
                if self.door_ok(r0, r1, s, s + self.t):
                    break
            else:
                s = int(self.rng.integers(r0 + min_room, r1 - min_room - self.t + 1))
                if self.door_ok(s, s + self.t, c0, c1):
                    break
        else:
            self.rooms.append((r0, r1, c0, c1))
            return
        if axis == "v":
            self.wall_with_door("v", s, r0, r1)
            self.bsp(r0, r1, c0, s, min_room, depth + 1, max_depth, stop_p)
            self.bsp(r0, r1, s + self.t, c1, min_room, depth + 1, max_depth, stop_p)
        else:
            self.wall_with_door("h", s, c0, c1)
            self.bsp(r0, s, c0, c1, min_room, depth + 1, max_depth, stop_p)
            self.bsp(s + self.t, r1, c0, c1, min_room, depth + 1, max_depth, stop_p)

    def interior_rect(self):
        rs, cs = np.where(self.inside)
        return rs.min(), rs.max() + 1, cs.min(), cs.max() + 1

    # ----- furniture -----
    def nav_components(self):
        occ = self.g != FREE
        inflated = ndimage.binary_dilation(occ, structure=disk(m2c(ROBOT_R)))
        nav = (self.g == FREE) & ~inflated
        lab, n = ndimage.label(nav, structure=np.ones((3, 3)))
        return lab, n, nav

    def try_place(self, cells, solid=True):
        """cells: list of (r0, r1, c0, c1) drawn as WALL; rejected if it hits walls/keepout or splits the free space"""
        for r0, r1, c0, c1 in cells:
            if r0 < 0 or c0 < 0 or r1 > self.h or c1 > self.w:
                return False
            if (self.g[r0:r1, c0:c1] != FREE).any() or self.keepout[r0:r1, c0:c1].any():
                return False
        backup = self.g.copy()
        for r0, r1, c0, c1 in cells:
            self.g[r0:r1, c0:c1] = WALL
        lab, n, nav = self.nav_components()
        if n != 1:
            sizes = ndimage.sum(nav, lab, range(1, n + 1))
            if (sizes > 30).sum() > 1 or n == 0:
                self.g = backup
                return False
        return True

    def furnish(self, room, density):
        r0, r1, c0, c1 = room
        rng = self.rng
        area = (r1 - r0) * (c1 - c0) * RES * RES
        short = min(r1 - r0, c1 - c0) * RES
        long_ = max(r1 - r0, c1 - c0) * RES
        budget = area * rng.uniform(0.08, 0.25)        # m2 of floor covered by solid furniture (real homes ~10-25 %)
        used = 0.0
        n_items = int(rng.poisson(density * area)) + 1
        for _ in range(n_items):
            kind = rng.choice(["wall_block", "wall_block", "table_legs", "chair", "box", "column", "sofa_mid"],
                              p=[0.25, 0.15, 0.15, 0.15, 0.15, 0.05, 0.10])
            if kind in ("wall_block", "box", "column", "sofa_mid") and used >= budget:
                continue
            for _attempt in range(15):
                if kind == "wall_block":            # bed / cabinet / shelf / desk against a wall
                    a = m2c(rng.uniform(0.35, max(0.4, min(1.6, 0.35 * short))))
                    b = m2c(rng.uniform(0.6, max(0.7, min(2.1, 0.5 * long_))))
                    side = rng.integers(4)
                    if side == 0:
                        rr, cc = r0, int(rng.integers(c0, max(c0 + 1, c1 - b)))
                        cells = [(rr, rr + a, cc, cc + b)]
                    elif side == 1:
                        rr, cc = r1 - a, int(rng.integers(c0, max(c0 + 1, c1 - b)))
                        cells = [(rr, rr + a, cc, cc + b)]
                    elif side == 2:
                        rr, cc = int(rng.integers(r0, max(r0 + 1, r1 - b))), c0
                        cells = [(rr, rr + b, cc, cc + a)]
                    else:
                        rr, cc = int(rng.integers(r0, max(r0 + 1, r1 - b))), c1 - a
                        cells = [(rr, rr + b, cc, cc + a)]
                elif kind == "table_legs":          # table seen as 4 legs (+ maybe chairs)
                    a, b = m2c(rng.uniform(0.7, 1.8)), m2c(rng.uniform(0.6, 1.0))
                    if rng.random() < 0.5:
                        a, b = b, a
                    rr = int(rng.integers(r0 + 2, max(r0 + 3, r1 - a - 2)))
                    cc = int(rng.integers(c0 + 2, max(c0 + 3, c1 - b - 2)))
                    L = m2c(0.05)
                    cells = [(rr, rr + L, cc, cc + L), (rr, rr + L, cc + b - L, cc + b),
                             (rr + a - L, rr + a, cc, cc + L), (rr + a - L, rr + a, cc + b - L, cc + b)]
                elif kind == "chair":               # chair = 4 legs on a 0.4 m square
                    s, L = m2c(0.4), 1
                    rr = int(rng.integers(r0 + 1, max(r0 + 2, r1 - s - 1)))
                    cc = int(rng.integers(c0 + 1, max(c0 + 2, c1 - s - 1)))
                    cells = [(rr, rr + L, cc, cc + L), (rr, rr + L, cc + s - L, cc + s),
                             (rr + s - L, rr + s, cc, cc + L), (rr + s - L, rr + s, cc + s - L, cc + s)]
                elif kind == "box":
                    a, b = m2c(rng.uniform(0.2, 0.7)), m2c(rng.uniform(0.2, 0.7))
                    rr = int(rng.integers(r0, max(r0 + 1, r1 - a)))
                    cc = int(rng.integers(c0, max(c0 + 1, c1 - b)))
                    cells = [(rr, rr + a, cc, cc + b)]
                elif kind == "column":
                    a = m2c(rng.uniform(0.2, 0.45))
                    rr = int(rng.integers(r0 + 4, max(r0 + 5, r1 - a - 4)))
                    cc = int(rng.integers(c0 + 4, max(c0 + 5, c1 - a - 4)))
                    cells = [(rr, rr + a, cc, cc + a)]
                else:                               # sofa / island in the middle of the room
                    a = m2c(rng.uniform(0.6, 1.0))
                    b = m2c(rng.uniform(1.0, max(1.1, min(2.2, 0.4 * long_))))
                    if rng.random() < 0.5:
                        a, b = b, a
                    rr = int(rng.integers(r0 + 8, max(r0 + 9, r1 - a - 8)))
                    cc = int(rng.integers(c0 + 8, max(c0 + 9, c1 - b - 8)))
                    cells = [(rr, rr + a, cc, cc + b)]
                if self.try_place(cells):
                    if kind in ("wall_block", "box", "column", "sofa_mid"):
                        used += sum((q[1] - q[0]) * (q[3] - q[2]) for q in cells) * RES * RES
                    break


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


# ---------------------------------------------------------------- layouts
def make_single(rng):
    W, H = rng.uniform(3.0, 7.0), rng.uniform(3.0, 6.0)
    p = Plan(W, H, rng)
    m = np.zeros_like(p.g, bool)
    m[p.pad:p.h - p.pad, p.pad:p.w - p.pad] = True
    p.building(m)
    p.rooms.append(p.interior_rect())
    return p, "single_room", 0.45


def make_apartment(rng):
    W, H = rng.uniform(6.0, 14.0), rng.uniform(5.0, 11.0)
    p = Plan(W, H, rng)
    m = np.zeros_like(p.g, bool)
    m[p.pad:p.h - p.pad, p.pad:p.w - p.pad] = True
    p.building(m)
    r0, r1, c0, c1 = p.interior_rect()
    p.bsp(r0, r1, c0, c1, m2c(rng.uniform(2.0, 2.8)), max_depth=int(rng.integers(2, 5)))
    return p, "apartment", 0.30


def make_office(rng):
    W, H = rng.uniform(10.0, 20.0), rng.uniform(7.0, 14.0)
    p = Plan(W, H, rng)
    m = np.zeros_like(p.g, bool)
    m[p.pad:p.h - p.pad, p.pad:p.w - p.pad] = True
    p.building(m)
    r0, r1, c0, c1 = p.interior_rect()
    cw = m2c(rng.uniform(1.0, 1.8))                       # corridor width
    cr = int(rng.integers(r0 + (r1 - r0) // 3, r0 + 2 * (r1 - r0) // 3 - cw))
    t = p.t
    # walls along the corridor (doors are added per room below)
    p.rect(cr - t, cr, c0, c1, WALL)
    p.rect(cr + cw, cr + cw + t, c0, c1, WALL)
    p.rooms.append((cr, cr + cw, c0, c1))
    for (a0, a1, wall_row) in ((r0, cr - t, cr - t), (cr + cw + t, r1, cr + cw)):
        c = c0
        while c < c1:
            rw = m2c(rng.uniform(2.5, 5.0))
            ce = min(c1, c + rw)
            if c1 - ce < m2c(2.0):
                ce = c1
            # door from the room to the corridor
            dw = m2c(rng.uniform(0.8, 1.0))
            dp = int(rng.integers(c + 2, max(c + 3, ce - dw - 2)))
            p.add_door(wall_row, wall_row + t, dp, dp + dw)
            p.rooms.append((a0, a1, c, ce))
            if ce < c1:
                p.rect(a0, a1, ce, ce + t, WALL)
                ce += t
            c = ce
    return p, "office", 0.35


def make_lshape(rng):
    W, H = rng.uniform(7.0, 13.0), rng.uniform(6.0, 11.0)
    p = Plan(W, H, rng)
    m = np.zeros_like(p.g, bool)
    m[p.pad:p.h - p.pad, p.pad:p.w - p.pad] = True
    cut_w, cut_h = int((p.w - 2 * p.pad) * rng.uniform(0.3, 0.55)), int((p.h - 2 * p.pad) * rng.uniform(0.3, 0.55))
    corner = rng.integers(4)
    rs = slice(p.pad, p.pad + cut_h) if corner < 2 else slice(p.h - p.pad - cut_h, p.h - p.pad)
    cs = slice(p.pad, p.pad + cut_w) if corner % 2 == 0 else slice(p.w - p.pad - cut_w, p.w - p.pad)
    m[rs, cs] = False
    p.building(m)
    r0, r1, c0, c1 = p.interior_rect()
    p.bsp(r0, r1, c0, c1, m2c(rng.uniform(2.2, 3.0)), max_depth=3)
    # BSP rooms that fall into the cut corner: keep the parts inside the building only
    p.g[~m] = UNKNOWN
    p.g[m & ~p.inside & (p.g == FREE)] = WALL
    return p, "l_shape", 0.30


def make_hall(rng):
    W, H = rng.uniform(8.0, 18.0), rng.uniform(6.0, 14.0)
    p = Plan(W, H, rng)
    m = np.zeros_like(p.g, bool)
    m[p.pad:p.h - p.pad, p.pad:p.w - p.pad] = True
    p.building(m)
    r0, r1, c0, c1 = p.interior_rect()
    # shelf rows (warehouse aisles) with gaps
    if rng.random() < 0.7:
        aisle = m2c(rng.uniform(1.0, 1.6))
        depth = m2c(rng.uniform(0.4, 0.8))
        r = r0 + m2c(1.5)
        while r + depth < r1 - m2c(1.5):
            c = c0 + m2c(rng.uniform(1.0, 2.0))
            while c < c1 - m2c(1.5):
                ln = m2c(rng.uniform(2.0, 5.0))
                ce = min(c + ln, c1 - m2c(1.2))
                p.try_place([(r, r + depth, c, ce)])
                c = ce + m2c(rng.uniform(1.0, 1.8))
            r += depth + aisle
    p.rooms.append((r0, r1, c0, c1))
    return p, "hall", 0.20


LAYOUTS = [make_single] * 10 + [make_apartment] * 15 + [make_office] * 10 + [make_lshape] * 9 + [make_hall] * 6


def generate(idx, seed):
    rng = np.random.default_rng(seed)
    for attempt in range(50):
        p, kind, density = LAYOUTS[idx](rng)
        lab, n, nav = p.nav_components()
        if n != 1:
            continue                                    # a door too narrow etc. -> try again
        for room in p.rooms:
            p.furnish(room, density)
        lab, n, nav = p.nav_components()
        sizes = ndimage.sum(nav, lab, range(1, n + 1))
        if (sizes > 30).sum() != 1:
            continue
        # free space the robot can never get near (slivers between walls, pockets behind furniture) -> wall,
        # so every free cell can be seen from close by and 100 % coverage is possible
        main = lab == (np.argmax(sizes) + 1)
        near = ndimage.binary_dilation(main, structure=disk(m2c(ROBOT_R + 0.12)))
        p.g[(p.g == FREE) & ~near] = WALL
        return p, kind
    raise RuntimeError(f"map {idx}: could not generate")


def pick_start(p, rng):
    _, _, nav = p.nav_components()
    clear = ndimage.distance_transform_edt(p.g == FREE) * RES
    ok = nav & (clear >= 0.45)
    if not ok.any():
        ok = nav
    rs, cs = np.where(ok)
    i = int(rng.integers(len(rs)))
    return (cs[i] + 0.5) * RES, (rs[i] + 0.5) * RES, float(rng.uniform(-math.pi, math.pi))


# ---------------------------------------------------------------- output
def save(p, kind, name, out, start):
    g = p.g
    img = np.full(g.shape, 205, np.uint8)
    img[g == FREE] = 254
    img[g == WALL] = 0
    with open(os.path.join(out, name + ".pgm"), "wb") as f:
        f.write(f"P5\n{g.shape[1]} {g.shape[0]}\n255\n".encode())
        f.write(img[::-1].tobytes())                    # PGM row 0 = top of the map
    with open(os.path.join(out, name + ".yaml"), "w") as f:
        f.write(f"image: {name}.pgm\nmode: trinary\nresolution: {RES}\norigin: [0.0, 0.0, 0.0]\n"
                f"negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
    rs, cs = np.where(g != UNKNOWN)
    info = {
        "name": name, "layout": kind,
        "width_m": round(g.shape[1] * RES, 2), "height_m": round(g.shape[0] * RES, 2),
        "building_w_m": round((cs.max() - cs.min() + 1) * RES, 2),
        "building_h_m": round((rs.max() - rs.min() + 1) * RES, 2),
        "free_area_m2": round(float((g == FREE).sum()) * RES * RES, 2),
        "rooms": len(p.rooms), "doors": len(p.doors),
        "start_x": round(start[0], 3), "start_y": round(start[1], 3), "start_yaw": round(start[2], 3),
    }
    draw_png(g, info, os.path.join(out, name + ".png"))
    return info


def draw_png(g, info, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    import matplotlib.font_manager as fm
    H, W = g.shape[0] * RES, g.shape[1] * RES
    cmap = ListedColormap(["#cfd5df", "#fbf7ee", "#22314f"])
    size = (9.0, max(3.5, 9.0 * H / W)) if W >= H else (max(3.5, 9.0 * W / H), 9.0)
    fig, ax = plt.subplots(figsize=size)
    ax.imshow(g, cmap=cmap, vmin=0, vmax=2, origin="lower", extent=(0, W, 0, H), interpolation="nearest")
    sx, sy, syaw = info["start_x"], info["start_y"], info["start_yaw"]
    ax.plot(sx, sy, "o", color="#2a9d4b", ms=8, zorder=4)
    ax.annotate("", xy=(sx + 0.5 * math.cos(syaw), sy + 0.5 * math.sin(syaw)), xytext=(sx, sy),
                arrowprops=dict(arrowstyle="->", color="#2a9d4b", lw=2), zorder=4)
    bar = 1.0 if max(W, H) < 12 else 2.0
    sb = AnchoredSizeBar(ax.transData, bar, f"{bar:.0f} m", "lower right", pad=0.4, color="#e4572e",
                         frameon=True, size_vertical=bar * 0.06, fontproperties=fm.FontProperties(size=11))
    sb.patch.set_alpha(0.85)
    ax.add_artist(sb)
    ax.set_xticks(np.arange(0, W + 1e-6, 1.0 if W < 12 else 2.0))
    ax.set_yticks(np.arange(0, H + 1e-6, 1.0 if H < 12 else 2.0))
    ax.grid(color="#8a94a6", lw=0.3, alpha=0.5)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"{info['name']}  ({info['layout']})   building {info['building_w_m']:.1f} x "
                 f"{info['building_h_m']:.1f} m   free {info['free_area_m2']:.1f} m²   rooms {info['rooms']}",
                 fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "maps"
    os.makedirs(out, exist_ok=True)
    order = np.random.default_rng(2026).permutation(len(LAYOUTS))
    infos = []
    for k, idx in enumerate(order):
        name = f"map_{k:03d}"
        p, kind = generate(idx, seed=1000 + k)
        start = pick_start(p, np.random.default_rng(5000 + k))
        info = save(p, kind, name, out, start)
        infos.append(info)
        print(name, kind, info["building_w_m"], "x", info["building_h_m"], "m", info["free_area_m2"], "m2",
              "rooms", info["rooms"], flush=True)
    with open(os.path.join(out, "index.json"), "w") as f:
        json.dump(infos, f, indent=1)
    with open(os.path.join(out, "index.csv"), "w") as f:
        keys = list(infos[0].keys())
        f.write(",".join(keys) + "\n")
        for i in infos:
            f.write(",".join(str(i[k]) for k in keys) + "\n")


if __name__ == "__main__":
    main()
