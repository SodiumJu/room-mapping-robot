#!/usr/bin/env python3
"""
train_ppo.py - PPO with the U-Net policy on RoomExploreEnv (RL_design.md 5 + 6.1).

    # 1) quick check that everything runs (CPU or GPU, < 1 min):
    python3 train_ppo.py --smoke
    # 2) real run on a GPU server (use about as many envs as CPU cores):
    python3 train_ppo.py --n-envs 32 --total-steps 3000000 --device cuda --amp
    # resume:
    python3 train_ppo.py --resume runs/<name>/ckpt_latest.pt

Outputs go to runs/<date>_<time>/ : progress.csv (one line per update), episodes.csv (every finished
episode), config.json, ckpt_latest.pt and ckpt_XXXXXXX.pt every --save-every updates.

PPO details
  * one RL step = one goal (semi-MDP): the env returns info["discount"] = gamma**dt, used in GAE
  * truncated episodes (time limit) are bootstrapped with V(final obs); terminated ones are not
  * masked categorical over 128x128 cells (illegal cells get -inf logits)
  * curriculum: --curriculum "single_room:300000,single_room+apartment:1000000,all"
    (layouts used until that many env steps, then the next stage)
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from unet import UNetPolicy, masked_entropy                      # noqa: E402
from vec_env import SubprocVecEnv                                 # noqa: E402
from ppo_utils import (G, decode_map, gae, action_permutation,    # noqa: E402
                       transform_heading, parse_curriculum, stage_at)


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rl-dir", default=os.path.join(HERE, "..", "rl"), help="folder with room_env.py")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--name", default=None, help="run name (default: date_time)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true", help="bfloat16 autocast on GPU (faster, less memory)")
    # rollout
    ap.add_argument("--n-envs", type=int, default=32)
    ap.add_argument("--n-steps", type=int, default=64, help="RL steps per env per update")
    ap.add_argument("--total-steps", type=float, default=3e6, help="total env (RL) steps")
    ap.add_argument("--curriculum", default="single_room:300000,single_room+apartment:1000000,all")
    # PPO
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lam", type=float, default=0.95, help="GAE lambda (per RL step)")
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=64)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--target-kl", type=float, default=0.03, help="stop the epoch loop early above this KL")
    ap.add_argument("--augment", action="store_true",
                    help="random 90-degree rotations / mirror of each minibatch (map, mask, action, heading)")
    # network
    ap.add_argument("--widths", default="32,64,96,128,192")
    ap.add_argument("--blocks", type=int, default=1, help="residual blocks per encoder level")
    # bookkeeping
    ap.add_argument("--save-every", type=int, default=50, help="updates between numbered checkpoints")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the code (2 updates)")
    ap.add_argument("--tensorboard", action="store_true", help="write TensorBoard events in the run directory")
    a = ap.parse_args(argv)
    if a.smoke:
        a.n_envs, a.n_steps, a.minibatch, a.epochs = 2, 8, 8, 1
        a.total_steps = 2 * a.n_envs * a.n_steps
        a.curriculum = "single_room"
        a.widths = "16,16,16,16,16"
        a.save_every = 1
    return a


def batch_obs(obs_list, device):
    maps = torch.from_numpy(np.stack([decode_map(o["map"]) for o in obs_list])).to(device)
    sc = torch.from_numpy(np.stack([o["scalars"] for o in obs_list])).to(device)
    mask = torch.from_numpy(np.stack([o["mask"] for o in obs_list])).to(device)
    return maps, sc, mask


def augment(maps, sc, mask, actions, rng):
    """the same random rotation (k * 90 deg clockwise) + optional mirror for the whole minibatch"""
    k, flip = int(rng.integers(4)), bool(rng.integers(2))
    if k == 0 and not flip:
        return maps, sc, mask, actions
    maps = torch.rot90(maps, k, dims=(-2, -1))
    mask = torch.rot90(mask, k, dims=(-2, -1))
    if flip:
        maps, mask = torch.flip(maps, dims=(-1,)), torch.flip(mask, dims=(-1,))
    perm = torch.from_numpy(action_permutation(k, flip)).to(actions.device)
    actions = perm[actions]
    th = torch.atan2(sc[:, 0], sc[:, 1]).cpu().numpy()
    th = np.array([transform_heading(t, k, flip) for t in th], np.float32)
    sc = sc.clone()
    sc[:, 0] = torch.from_numpy(np.sin(th)).to(sc.device)
    sc[:, 1] = torch.from_numpy(np.cos(th)).to(sc.device)
    return maps.contiguous(), sc, mask.contiguous(), actions


def main(argv=None):
    a = get_args(argv)
    if a.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device(a.device)
    use_amp = a.amp and device.type == "cuda"
    stages = parse_curriculum(a.curriculum)

    # ---- network, optimiser, (resume)
    widths = tuple(int(x) for x in a.widths.split(","))
    net = UNetPolicy(widths=widths, blocks=a.blocks).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    start_update, steps_done = 0, 0
    run_dir = None
    if a.resume:
        ck = torch.load(a.resume, map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        start_update, steps_done = ck["update"], ck["steps"]
        run_dir = os.path.dirname(os.path.abspath(a.resume))
        print(f"resumed {a.resume} at update {start_update}, {steps_done} steps")
    if run_dir is None:
        run_dir = os.path.join(a.out, a.name or time.strftime("%Y%m%d_%H%M%S") + ("_smoke" if a.smoke else ""))
        os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(a), f, indent=1)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"run dir {run_dir}\nnetwork {n_params / 1e6:.2f} M parameters on {device}"
          f"{' (bf16 autocast)' if use_amp else ''}")

    # ---- environments
    stage_i, layouts = stage_at(stages, steps_done)
    venv = SubprocVecEnv(a.n_envs, seed=a.seed * 100003 + start_update, rl_dir=a.rl_dir,
                         env_kwargs={"layouts": layouts})
    obs = venv.reset()
    N, T = a.n_envs, a.n_steps
    batch = N * T
    n_updates = int(math.ceil(a.total_steps / batch))

    # ---- logs
    prog_path, ep_path = os.path.join(run_dir, "progress.csv"), os.path.join(run_dir, "episodes.csv")
    prog_f = open(prog_path, "a", newline="")
    ep_f = open(ep_path, "a", newline="")
    prog_w, ep_w = csv.writer(prog_f), csv.writer(ep_f)
    columns = ["update", "steps", "stage", "sps", "episodes", "success_rate", "coverage", "ep_time",
               "ep_return", "pi_loss", "v_loss", "entropy", "approx_kl", "clipfrac", "explained_var",
               "lr", "epochs_done"]
    if os.path.getsize(prog_path) == 0:
        prog_w.writerow(columns)
    if os.path.getsize(ep_path) == 0:
        ep_w.writerow(["steps", "map", "free_m2", "success", "coverage", "time", "return", "length"])
    tb = SummaryWriter(run_dir, purge_step=steps_done + 1 if a.resume else None) if a.tensorboard else None
    tags = {
        "ep_return": "episode/average_reward",
        "success_rate": "episode/success_rate",
        "coverage": "episode/coverage",
        "ep_time": "episode/time",
        "pi_loss": "loss/policy",
        "v_loss": "loss/value",
        "entropy": "ppo/entropy",
        "approx_kl": "ppo/approx_kl",
        "clipfrac": "ppo/clip_fraction",
        "explained_var": "ppo/explained_variance",
        "lr": "ppo/learning_rate",
    }

    # ---- rollout buffers (CPU; maps as uint8 = exact, 82 kB per observation)
    buf_map = np.zeros((T, N, 5, G, G), np.uint8)
    buf_sc = np.zeros((T, N, 4), np.float32)
    buf_mask = np.zeros((T, N, G, G), bool)
    buf_a = np.zeros((T, N), np.int64)
    buf_logp = np.zeros((T, N), np.float32)
    buf_v = np.zeros((T, N), np.float32)
    buf_r = np.zeros((T, N), np.float32)
    buf_disc = np.zeros((T, N), np.float32)
    buf_done = np.zeros((T, N), bool)

    def policy(obs_list):
        maps, sc, mask = batch_obs(obs_list, device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, v = net(maps, sc, mask)
        return logits, v

    t_start = time.time()
    for update in range(start_update, n_updates):
        # curriculum
        new_stage, new_layouts = stage_at(stages, steps_done)
        if new_stage != stage_i:
            stage_i = new_stage
            venv.set(layouts=new_layouts)
            print(f"curriculum stage {stage_i}: layouts {new_layouts or 'all'} (from the next episode of each env)")
        frac = 1.0 - update / n_updates
        for gparam in opt.param_groups:
            gparam["lr"] = a.lr * frac

        # ---------------- rollout
        net.eval()
        episodes = []
        t0 = time.time()
        for t in range(T):
            logits, v = policy(obs)
            dist = torch.distributions.Categorical(logits=logits)
            act = dist.sample()
            logp = dist.log_prob(act)
            act_np = act.cpu().numpy()
            for i, o in enumerate(obs):
                buf_map[t, i], buf_sc[t, i], buf_mask[t, i] = o["map"], o["scalars"], o["mask"]
            buf_a[t], buf_logp[t], buf_v[t] = act_np, logp.cpu().numpy(), v.cpu().numpy()
            obs, rew, term, trunc, infos = venv.step(act_np)
            disc = np.array([inf["discount"] for inf in infos], np.float32)
            # bootstrap truncated episodes with V(final obs) (the obs we got is already the next episode's)
            tr_idx = [i for i in range(N) if trunc[i] and not term[i]]
            if tr_idx:
                _, v_fin = policy([infos[i]["final_obs"] for i in tr_idx])
                for j, i in enumerate(tr_idx):
                    rew[i] += disc[i] * float(v_fin[j])
            buf_r[t], buf_disc[t], buf_done[t] = rew, disc, term | trunc
            for inf in infos:
                if "episode" in inf:
                    episodes.append(inf["episode"])
        _, last_v = policy(obs)
        steps_done += batch
        sps = batch / (time.time() - t0)

        adv, ret = gae(buf_r, buf_v, last_v.cpu().numpy(), buf_disc, buf_done, a.lam)

        # ---------------- update
        net.train()
        f_map = buf_map.reshape(batch, 5, G, G)
        f_sc, f_mask = buf_sc.reshape(batch, 4), buf_mask.reshape(batch, G, G)
        f_a, f_logp = buf_a.reshape(batch), buf_logp.reshape(batch)
        f_adv, f_ret, f_v = adv.reshape(batch), ret.reshape(batch), buf_v.reshape(batch)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        stats = {"pi": [], "v": [], "ent": [], "kl": [], "cf": []}
        epochs_done = 0
        stop = False
        for ep in range(a.epochs):
            perm = rng.permutation(batch)
            for s in range(0, batch, a.minibatch):
                idx = perm[s:s + a.minibatch]
                maps = torch.from_numpy(f_map[idx].astype(np.float32) / 25.0).to(device)
                sc = torch.from_numpy(f_sc[idx]).to(device)
                mask = torch.from_numpy(f_mask[idx]).to(device)
                act = torch.from_numpy(f_a[idx]).to(device)
                if a.augment:
                    maps, sc, mask, act = augment(maps, sc, mask, act, rng)
                old_logp = torch.from_numpy(f_logp[idx]).to(device)
                adv_t = torch.from_numpy(f_adv[idx]).to(device)
                ret_t = torch.from_numpy(f_ret[idx]).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    logits, v = net(maps, sc, mask)
                logp_all = torch.log_softmax(logits, dim=-1)
                logp = logp_all.gather(1, act[:, None]).squeeze(1)
                ratio = torch.exp(logp - old_logp)
                pi_loss = -torch.min(ratio * adv_t, torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv_t).mean()
                v_loss = 0.5 * ((v - ret_t) ** 2).mean()
                ent = masked_entropy(logits).mean()
                loss = pi_loss + a.vf_coef * v_loss - a.ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), a.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - torch.log(ratio)).mean().item()
                    clipfrac = (torch.abs(ratio - 1) > a.clip).float().mean().item()
                for k_, val in (("pi", pi_loss.item()), ("v", v_loss.item()), ("ent", ent.item()),
                                ("kl", approx_kl), ("cf", clipfrac)):
                    stats[k_].append(val)
            epochs_done += 1
            if a.target_kl and np.mean(stats["kl"][-max(1, batch // a.minibatch):]) > a.target_kl:
                stop = True
            if stop:
                break
        ev = 1.0 - np.var(f_ret - f_v) / (np.var(f_ret) + 1e-8)

        # ---------------- logs + checkpoints
        succ = [e["success"] for e in episodes]
        row = [update + 1, steps_done, stage_i, round(sps, 1), len(episodes),
               round(float(np.mean(succ)), 3) if succ else "",
               round(float(np.mean([e["coverage"] for e in episodes])), 3) if episodes else "",
               round(float(np.mean([e["time"] for e in episodes])), 1) if episodes else "",
               round(float(np.mean([e["return"] for e in episodes])), 3) if episodes else "",
               round(float(np.mean(stats["pi"])), 4), round(float(np.mean(stats["v"])), 4),
               round(float(np.mean(stats["ent"])), 3), round(float(np.mean(stats["kl"])), 4),
               round(float(np.mean(stats["cf"])), 3), round(float(ev), 3), round(a.lr * frac, 6), epochs_done]
        prog_w.writerow(row)
        prog_f.flush()
        if tb is not None:
            for column, value in zip(columns, row):
                if column in tags and value != "":
                    tb.add_scalar(tags[column], value, steps_done)
            tb.flush()
        for e in episodes:
            ep_w.writerow([steps_done, e["map"], round(e["free_m2"], 1), int(e["success"]), round(e["coverage"], 3),
                           round(e["time"], 1), round(e["return"], 3), e["length"]])
        ep_f.flush()
        el = time.time() - t_start
        print(f"upd {update + 1}/{n_updates}  steps {steps_done}  stage {stage_i}  sps {sps:.0f}  "
              f"eps {len(episodes)}  succ {row[5]}  cov {row[6]}  t {row[7]}  avg_reward {row[8]}  "
              f"ent {row[11]}  kl {row[12]}  ev {row[14]}  [{el / 60:.1f} min]", flush=True)
        ck = {"model": net.state_dict(), "optim": opt.state_dict(), "update": update + 1, "steps": steps_done,
              "args": vars(a), "widths": widths, "blocks": a.blocks}
        torch.save(ck, os.path.join(run_dir, "ckpt_latest.pt"))
        if (update + 1) % a.save_every == 0 or update + 1 == n_updates:
            torch.save(ck, os.path.join(run_dir, f"ckpt_{steps_done:08d}.pt"))

    venv.close()
    prog_f.close()
    ep_f.close()
    if tb is not None:
        tb.close()
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
