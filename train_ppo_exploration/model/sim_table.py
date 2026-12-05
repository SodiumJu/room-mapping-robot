#!/usr/bin/env python3
"""
sim_table.py - the simulation numbers of the report (Table 2): RL checkpoint vs. frontier baseline on the 50 test maps.

    python3 sim_table.py <eval_ckpt.json from evaluate.py> [--baseline ../rl/frontier_test_maps.json]

Coverage and "maps reaching 90 / 95 %" use all maps. t90 / t95 (mean +- std) only use the maps where BOTH methods
reached that coverage, so the two columns are compared on the same maps. The time ratio is RL / frontier per map
(t90), median over those maps. std = sample standard deviation (ddof 1). Only numpy.
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_json")
    ap.add_argument("--baseline", default=os.path.join(HERE, "..", "rl", "frontier_test_maps.json"))
    a = ap.parse_args()
    rl = {r["map"]: r for r in json.load(open(a.eval_json))}
    fr = {r["map"]: r for r in json.load(open(a.baseline))}
    maps = sorted(set(rl) & set(fr))
    pm = lambda v: f"{np.mean(v):.3f} +- {np.std(v, ddof=1):.3f}" if max(v) <= 1 else f"{np.mean(v):.1f} +- {np.std(v, ddof=1):.1f}"
    print(f"maps in both files: {len(maps)}")
    print(f"{'':28s}{'RL planner (PPO)':>22s}{'Frontier':>22s}")
    print(f"{'final coverage':28s}{pm([rl[m]['coverage'] for m in maps]):>22s}{pm([fr[m]['coverage'] for m in maps]):>22s}")
    for k in ("t90", "t95"):
        n_rl = sum(rl[m][k] is not None for m in maps)
        n_fr = sum(fr[m][k] is not None for m in maps)
        print(f"{'maps reaching ' + k[1:] + ' %':28s}{f'{n_rl}/{len(maps)}':>22s}{f'{n_fr}/{len(maps)}':>22s}")
    for k in ("t90", "t95"):
        both = [m for m in maps if rl[m][k] is not None and fr[m][k] is not None]
        print(f"{k + ' (s), ' + str(len(both)) + ' maps both reach':28s}"
              f"{pm([rl[m][k] for m in both]):>22s}{pm([fr[m][k] for m in both]):>22s}")
    both = [m for m in maps if rl[m]["t90"] is not None and fr[m]["t90"] is not None]
    ratio = np.array([rl[m]["t90"] / fr[m]["t90"] for m in both])
    print(f"\nt90 ratio RL / frontier: median {np.median(ratio):.2f}, RL faster on {int((ratio < 1).sum())}/{len(both)} maps")


if __name__ == "__main__":
    main()
