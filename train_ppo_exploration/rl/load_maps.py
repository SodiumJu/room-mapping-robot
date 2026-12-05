#!/usr/bin/env python3
"""
Load the room-map dataset (ROS map_server format) as numpy arrays for RL.

    from load_maps import load_map, load_all
    m = load_map("maps/map_000.yaml")
    m["grid"]        # int8 [rows, cols], row 0 = y = 0 (bottom):  -1 unknown, 0 free, 100 occupied
    m["resolution"]  # m per cell (0.05)
    m["origin"]      # (x, y, yaw) of cell (row 0, col 0)
    m["start"]       # suggested start pose (x, y, yaw) from index.json

    maps = load_all("maps")    # list of the dicts above, in index order
cell (r, c) centre in metres: x = origin_x + (c + 0.5) * res,  y = origin_y + (r + 0.5) * res
"""
import json
import os

import numpy as np


def read_pgm(path):
    with open(path, "rb") as f:
        data = f.read()
    # header: P5 <w> <h> <maxval> (whitespace / comments allowed)
    tokens, i = [], 0
    while len(tokens) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while data[i:i + 1] not in (b"\n", b""):
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        tokens.append(data[i:j])
        i = j
    assert tokens[0] == b"P5", "only binary PGM (P5) is supported"
    w, h = int(tokens[1]), int(tokens[2])
    img = np.frombuffer(data[i + 1:i + 1 + w * h], np.uint8).reshape(h, w)
    return img


def read_yaml(path):
    """tiny parser for the map_server yaml (no PyYAML needed)"""
    out = {}
    for line in open(path):
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    origin = [float(x) for x in out["origin"].strip("[]").split(",")]
    return {"image": out["image"], "resolution": float(out["resolution"]), "origin": tuple(origin),
            "negate": int(out.get("negate", 0)), "occupied_thresh": float(out.get("occupied_thresh", 0.65)),
            "free_thresh": float(out.get("free_thresh", 0.196))}


def load_map(yaml_path, start=None):
    y = read_yaml(yaml_path)
    img = read_pgm(os.path.join(os.path.dirname(yaml_path), y["image"]))
    p = img.astype(np.float32) / 255.0
    occ_prob = p if y["negate"] else 1.0 - p
    grid = np.full(img.shape, -1, np.int8)
    grid[occ_prob > y["occupied_thresh"]] = 100
    grid[occ_prob < y["free_thresh"]] = 0
    grid = grid[::-1].copy()                       # PGM row 0 is the TOP -> make row 0 = y = 0
    return {"name": os.path.splitext(os.path.basename(yaml_path))[0], "grid": grid,
            "resolution": y["resolution"], "origin": y["origin"], "start": start}


def load_all(folder):
    index = json.load(open(os.path.join(folder, "index.json")))
    return [load_map(os.path.join(folder, i["name"] + ".yaml"),
                     start=(i["start_x"], i["start_y"], i["start_yaw"])) | {"info": i} for i in index]


if __name__ == "__main__":
    import sys
    maps = load_all(sys.argv[1] if len(sys.argv) > 1 else ".")
    for m in maps[:5]:
        g = m["grid"]
        print(m["name"], g.shape, "free", int((g == 0).sum()), "occ", int((g == 100).sum()), "start", m["start"])
    print(len(maps), "maps")
