# model/ — PPO + U-Net

The policy picks a **goal cell** on the 128×128 robot-centred map (0.25 m/cell, 32 m × 32 m).
The simulator (`../rl/room_env.py`) drives there with its planner, so one RL step is one goal of up to 10 s.

| file | what it does |
|---|---|
| `unet.py` | U-Net policy/value network (residual blocks, 128→8→128, KataGo global pooling in the middle). About 3.5 M parameters. Outputs 128×128 masked logits and 1 value. |
| `train_ppo.py` | PPO trainer: parallel envs, semi-MDP GAE (discount = γ^dt), bootstraps truncated episodes, curriculum, bf16 autocast, checkpoints, CSV logs. |
| `evaluate.py` | Runs a checkpoint on the 50 fixed test maps and compares it with the frontier baseline. |
| `vec_env.py` | Runs N simulator copies in separate processes. The simulator is CPU-bound, about 22 steps/s per core. |
| `ppo_utils.py` | Torch-free helpers: lossless uint8 obs encoding, GAE, rotation/mirror augmentation, curriculum parsing. |
| `sim_table.py` | Prints the simulation table of the report (RL vs. frontier on the 50 test maps) from an `evaluate.py` JSON. Only numpy. |

`../rl/` must be next to this folder. It holds `room_env.py`, `gen_maps.py`, `load_maps.py`, `test_maps/` and `frontier_test_maps.json`. Change the location with `--rl-dir`.

## On the GPU server

```bash
# copy the whole "final project/train_ppo_exploration" folder (rl/ and model/ side by side), then:
pip install torch --index-url https://download.pytorch.org/whl/cu124    # match your CUDA
pip install numpy scipy matplotlib

cd model
python3 unet.py                          # shape check, prints the parameter count
python3 train_ppo.py --smoke             # 2 tiny updates, checks the whole training loop (< 1 min)

# real run. Use --n-envs close to the number of CPU cores. Run it in tmux / nohup:
nohup python3 train_ppo.py --n-envs 32 --total-steps 3e6 --device cuda --amp > train.log 2>&1 &
tail -f train.log
```

Outputs go to `runs/<date_time>/`:

- `progress.csv`: one row per update. Columns: steps, success rate, coverage, episode time, losses, entropy, KL, clip fraction, explained variance.
- `episodes.csv`: one row per finished episode.
- `ckpt_latest.pt`, plus `ckpt_<steps>.pt` every 50 updates.

Resume with `--resume runs/<name>/ckpt_latest.pt`.

```bash
python3 evaluate.py runs/<name>/ckpt_latest.pt              # 50 test maps, greedy
python3 evaluate.py runs/<name>/ckpt_latest.pt --seeds 3 --render renders/
python3 evaluate.py runs/<name>/ckpt_latest.pt --trajectory-dir traj/   # + one pose CSV per test map
python3 sim_table.py runs/<name>/eval_ckpt_latest.json                  # the report's simulation table
```

The frontier baseline to beat (on the same simulator) reached 95 % on 47 of 50 maps, with t95 median 260.7 s and mean 328.1 s.

## TensorBoard on Slurm (`../run_tid.sh`)

From the `train_ppo_exploration` folder, run `./run_tid.sh setup` once to install TensorBoard in the container's
project-local virtual environment (`.tid/`). Inside a GPU allocation, `./run_tid.sh train` enables event logging
automatically and accepts the trainer's options. If you run `train_ppo.py` directly, pass `--tensorboard`.

On the login node, run `./run_tid.sh dashboard` to view `model/runs`, or `./run_tid.sh dashboard test_model` for smoke
runs. The dashboard uses CPU and listens on port 6006 on localhost. From your workstation, forward the port to the same
login host and open `http://localhost:6006`.

```bash
ssh -N -L 6006:127.0.0.1:6006 USER@LOGIN_HOST
```

`episode/average_reward` is the mean cumulative reward among episodes that ended during each PPO update. The
horizontal axis counts environment steps. Updates without an episode ending have no reward point.

## What to watch in progress.csv

- **success_rate / ep_time** are the real goal. They should rise and fall within each curriculum stage. They drop for a while when a new stage adds bigger layouts.
- **entropy** should fall slowly. A collapse to about 0 early means the policy stopped exploring; raise `--ent-coef`.
- **approx_kl** around 0.005–0.02 is healthy. If it is often above `--target-kl` 0.03, the epoch loop stops early (`epochs_done` < 4); lower `--lr`.
- **explained_var** should climb towards 0.5–0.9. If it stays near 0, the value head is not learning.

## Main options

| option | default | note |
|---|---|---|
| `--n-envs` / `--n-steps` | 32 / 64 | 2048 RL steps per update |
| `--total-steps` | 3e6 | about 1500 updates |
| `--curriculum` | `single_room:300000,single_room+apartment:1000000,all` | layouts: single_room, apartment, office, l_shape, hall |
| `--lr` | 3e-4, linear decay to 0 | |
| `--epochs` / `--minibatch` | 4 / 64 | |
| `--clip` / `--ent-coef` / `--vf-coef` | 0.2 / 0.01 / 0.5 | |
| `--lam` | 0.95 | per RL step; γ comes from the env (0.995 per second) |
| `--augment` | off | random 90° rotation or mirror per minibatch. The map, mask, action index and heading are transformed together |
| `--widths` / `--blocks` | 32,64,96,128,192 / 1 | wider or deeper network |
| `--amp` | off | bf16 autocast (A100/H100/RTX 30xx+) |

Memory: the rollout buffer is about 200 MB of RAM for 32×64 steps, because maps are stored as uint8. GPU memory for minibatch 64 is a few GB.

## Status

- Trained on the GPU server with `../run_tid.sh train` (this folder = the server code, synced 2026-12-04).
  The checkpoint used in the report is `final project/model_checkpoints/ckpt_00921600.pt` (921,600 steps,
  450 updates, still in curriculum stage 2).
- `evaluate.py` and `sim_table.py` reproduce the report's simulation table from that checkpoint.
