"""
vec_env.py - run N RoomExploreEnv copies in parallel processes (the simulator is CPU-bound, ~25 steps/s/core).

    venv = SubprocVecEnv(n=32, seed=0, rl_dir="../rl", env_kwargs={})
    obs = venv.reset()                      # list of encoded obs dicts (see ppo_utils.encode_obs)
    obs, rew, term, trunc, infos = venv.step(actions)   # auto-reset: obs is the NEW episode's obs when done
    infos[i]["final_obs"]   encoded last obs of the finished episode (for bootstrapping on truncation)
    infos[i]["episode"]     {"return", "length", "coverage", "time", "success", "map"} when an episode ended
    venv.set(layouts=("single_room",))     # change env options; used from the next reset of each env
    venv.close()
Uses the "spawn" start method so the workers never inherit CUDA state from the trainer.
"""
import multiprocessing as mp
import os
import sys

import numpy as np


def _worker(remote, seed, rl_dir, env_kwargs):
    sys.path.insert(0, os.path.abspath(rl_dir))
    from room_env import RoomExploreEnv
    from ppo_utils import encode_obs
    env = RoomExploreEnv(seed=seed, **env_kwargs)
    ep_ret, ep_len = 0.0, 0
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                obs, _ = env.reset()
                ep_ret, ep_len = 0.0, 0
                remote.send(encode_obs(obs))
            elif cmd == "step":
                obs, r, te, tr, info = env.step(int(data))
                ep_ret += r
                ep_len += 1
                info = {k: info[k] for k in ("dt", "discount", "coverage", "time", "blocked", "invalid")}
                if te or tr:
                    info["final_obs"] = encode_obs(obs)
                    info["episode"] = {"return": ep_ret, "length": ep_len, "coverage": env.coverage,
                                       "time": env.t, "success": bool(te), "map": env.map_name,
                                       "free_m2": env.n_free * 0.0025}
                    obs, _ = env.reset()
                    ep_ret, ep_len = 0.0, 0
                remote.send((encode_obs(obs), r, te, tr, info))
            elif cmd == "set":
                for k, v in data.items():
                    if k not in env.cfg:
                        raise ValueError(f"unknown env option {k}")
                    env.cfg[k] = v
                remote.send(True)
            elif cmd == "close":
                break
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        remote.close()


class SubprocVecEnv:
    def __init__(self, n, seed=0, rl_dir="../rl", env_kwargs=None):
        ctx = mp.get_context("spawn")
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        self.n = n
        self.remotes, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, seed + 1000 * i, rl_dir, env_kwargs or {}), daemon=True)
            p.start()
            b.close()
            self.remotes.append(a)
            self.procs.append(p)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return [r.recv() for r in self.remotes]

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", int(a)))
        out = [r.recv() for r in self.remotes]
        obs, rew, te, tr, infos = zip(*out)
        return list(obs), np.array(rew, np.float32), np.array(te), np.array(tr), list(infos)

    def set(self, **kwargs):
        for r in self.remotes:
            r.send(("set", kwargs))
        for r in self.remotes:
            r.recv()

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
