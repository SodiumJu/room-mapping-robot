#!/usr/bin/env python3
"""test_env.py - quick self-test of RoomExploreEnv (a few seconds).   python3 test_env.py"""
import numpy as np

from room_env import RoomExploreEnv, G, CHANNELS
from baselines import FrontierPolicy


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    return cond


def main():
    good = True
    env = RoomExploreEnv(seed=0)
    obs, info = env.reset()
    good &= check(obs["map"].shape == (len(CHANNELS), G, G) and obs["map"].dtype == np.float32, "observation shape / dtype")
    good &= check(obs["mask"].shape == (G, G) and obs["mask"].any(), "mask has legal actions")
    good &= check(not obs["mask"][G // 2, G // 2], "robot's own cell is not a legal action")
    good &= check(0.0 <= obs["map"].min() and obs["map"].max() <= 1.0, "map values in [0, 1]")

    # determinism: same seed -> same map, same first scan
    a1, _ = RoomExploreEnv(seed=7).reset()
    a2, _ = RoomExploreEnv(seed=7).reset()
    good &= check(np.array_equal(a1["map"], a2["map"]), "same seed gives the same episode")

    # an illegal action costs time and does not move the robot
    illegal = int(np.flatnonzero(~obs["mask"])[0])
    p0 = info["pose"]
    obs2, r, te, tr, info2 = env.step(illegal)
    good &= check(info2["invalid"] and info2["dt"] > 0 and info2["pose"] == p0, "illegal action: waits, no move")

    # a full frontier episode terminates with coverage >= 95 % or is truncated
    env = RoomExploreEnv(seed=3, layouts=("single_room",))
    obs, info = env.reset()
    pol = FrontierPolicy(seed=0); pol.reset()
    steps, discounts = 0, []
    while True:
        obs, r, te, tr, info = env.step(pol(env, obs)); pol.observe(info)
        steps += 1
        discounts.append(info["discount"])
        if te or tr:
            break
    good &= check(te and info["coverage"] >= 0.95, f"single room explored: coverage {info['coverage']:.2f} "
                                                    f"in {info['time']:.0f} s, {steps} steps")
    good &= check(all(0 < d <= 1 for d in discounts), "discount = gamma**dt in (0, 1]")
    print("\nALL OK" if good else "\nSOME CHECKS FAILED")


if __name__ == "__main__":
    main()
