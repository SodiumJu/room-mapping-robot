# train_ppo_exploration: RL exploration planner (PPO + U-Net)

This folder has everything needed to **re-train the RL planner** and to **re-run the simulation experiments** of the
final report.

```
train_ppo_exploration/
├── run_tid.sh              start the GPU container on the Slurm server (train / smoke test / TensorBoard / shell)
├── model/                  network + PPO trainer + evaluation          (details: model/README.md)
│   ├── unet.py             U-Net policy / value network (~3.5 M parameters)
│   ├── train_ppo.py        PPO trainer (parallel envs, semi-MDP GAE, curriculum, checkpoints, TensorBoard)
│   ├── evaluate.py         run a checkpoint on the 50 test maps, compare with the frontier baseline
│   ├── sim_table.py        print the report's simulation table from the evaluate.py JSON
│   ├── vec_env.py, ppo_utils.py, requirements.txt
└── rl/                     simulator (numpy + scipy only, no ROS, no GPU)   (details: rl/README.md)
    ├── room_env.py         RoomExploreEnv: maps, LD19 LiDAR model, SLAM-like mapping, planner, reward
    ├── gen_maps.py, load_maps.py      procedural floor plans / map loader
    ├── baselines.py, run_baselines.py frontier + random baselines in the simulator
    ├── replay_trajectory.py           turn a saved test trajectory into a GIF
    ├── test_env.py                    self-test
    ├── test_maps/                     the 50 fixed test maps (never used for training)
    └── frontier_test_maps.json        frontier baseline results on the 50 test maps
```

More details:

- [model/README.md](model/README.md): network, PPO trainer, all training options, what to watch in `progress.csv`,
  TensorBoard
- [rl/README.md](rl/README.md): simulator interface (observation, action, reward), baselines, test maps

Files outside this folder that belong to the experiments:

- `final project/model_checkpoints/ckpt_00921600.pt`: the checkpoint used in the report (921,600 steps).
  Not in git: download it from the [v1.0 release](https://github.com/SodiumJu/room-mapping-robot/releases/tag/v1.0), or from the repo root run
  `gh release download v1.0 -p "ckpt_00921600.pt" -D model_checkpoints`.
- `final project/experiments/eval_held_out_50_maps/`: its test results (`eval_stage1_50maps.json`, one pose CSV and one
  GIF per test map).

## 1. Set up the environment

Pick **one** of the two options. Both give the same Python environment (PyTorch + numpy + scipy + matplotlib);
the rest of this README shows the command for each option where they differ.

### Option A: Slurm GPU server (container, nothing to install)

Copy this whole folder to the server, then from inside it:

```bash
chmod +x run_tid.sh
./run_tid.sh setup                 # once: installs TensorBoard into .tid/ (project-local, inside the container)
./run_tid.sh shell                 # interactive shell in the container (python3 with torch is ready)
```

`run_tid.sh` runs `apptainer exec` with the PyTorch image in `TID_IMAGE`
(default `/opt/apps/containers/oit/jupyter/courses-jupyter-cuda.sif`) and mounts this folder at `/rl_training`.
GPU commands (`smoke`, `train`) must run on a GPU node, e.g. after
`salloc --gres=gpu:1 -c 32 --mem=64G -t 24:00:00` (partition / limits depend on the cluster).

### Option B: your own machine (pip)

Python 3.10+.

```bash
pip install numpy scipy matplotlib pillow tensorboard
pip install torch          # CPU build is enough for evaluation; for training on a GPU install the CUDA build:
                           # pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### Quick checks (either option; in option A run them inside `./run_tid.sh shell`)

```bash
cd rl && python3 test_env.py && cd ..                 # simulator self-test, prints ALL OK (a few seconds)
cd model && python3 unet.py && cd ..                   # network shape check + parameter count
```

## 2. Train

| | Option A: Slurm container | Option B: own machine |
|---|---|---|
| smoke test (2 tiny updates, < 1 min) | `./run_tid.sh smoke` (output in `test_model/`; `smoke-cpu` for CPU) | `cd model && python3 train_ppo.py --smoke` |
| full training | `./run_tid.sh train` | `cd model && python3 train_ppo.py --device cuda --tensorboard` |
| extra options | `./run_tid.sh train --n-envs 32 --name my_run` | `python3 train_ppo.py --device cuda --tensorboard --n-envs 32 --name my_run` |
| TensorBoard | `./run_tid.sh dashboard` on the login node, then on your laptop `ssh -N -L 6006:127.0.0.1:6006 USER@LOGIN_HOST` | `tensorboard --logdir model/runs` |

Training takes hours: start it in `tmux` / `screen`, with `nohup ... > train.log 2>&1 &`, or put the train line in an
`sbatch` script.

The defaults are the settings of the report (Table 1): 32 envs x 64 steps per update, 4 epochs, minibatch 64,
lr 3e-4, clip 0.2, entropy 0.01, value 0.5, GAE lambda 0.95, gamma 0.995 per second, target KL 0.03, curriculum
`single_room:300000,single_room+apartment:1000000,all`, 3 M steps in total. Use `--n-envs` close to the number of
CPU cores (the simulator is CPU-bound, about 22 steps/s per core). `--amp` uses bf16 on newer GPUs.

Outputs go to `model/runs/<date_time>/`: `progress.csv` (one row per update), `episodes.csv`, `ckpt_latest.pt`,
`ckpt_<steps>.pt` every 50 updates, and TensorBoard events. Continue a stopped run with
`--resume model/runs/<name>/ckpt_latest.pt`. What to watch during training: see [model/README.md](model/README.md#what-to-watch-in-progresscsv).

## 3. Simulation test (report Table 2)

All commands from `model/` (option A: inside `./run_tid.sh shell`; evaluation also runs on a CPU). Each method runs once on each of the 50 test maps in `../rl/test_maps`.

```bash
CKPT="../../model_checkpoints/ckpt_00921600.pt"        # or model/runs/<name>/ckpt_latest.pt

# RL planner: greedy actions, one pose CSV per map; writes the per-map JSON
python3 evaluate.py "$CKPT" --trajectory-dir ../../experiments/eval_held_out_50_maps \
                            --out ../../experiments/eval_held_out_50_maps/eval_stage1_50maps.json

# frontier baseline (already in ../rl/frontier_test_maps.json; to run it again, ~2 min):
cd ../rl && python3 run_baselines.py --policy frontier --maps test_maps --out frontier_test_maps.json && cd ../model

# the table: coverage, maps reaching 90 / 95 %, t90 / t95 on the maps both reach, median time ratio
python3 sim_table.py ../../experiments/eval_held_out_50_maps/eval_stage1_50maps.json
```

`sim_table.py` on the report's checkpoint prints (= Table 2):

```
                                  RL planner (PPO)              Frontier
final coverage                      0.948 +- 0.051        0.961 +- 0.022
maps reaching 90 %                           47/50                 49/50
maps reaching 95 %                           39/50                 47/50
t90 (s), 46 maps both reach         226.4 +- 291.1        302.8 +- 288.7
t95 (s), 39 maps both reach         188.5 +- 167.9        252.2 +- 196.8

t90 ratio RL / frontier: median 0.65, RL faster on 37/46 maps
```

Other useful options of `evaluate.py`: `--sample` (sample actions instead of argmax), `--seeds 3` (several runs per
map), `--render <folder>` (PNG of the final map of each run), `--policy random` (check the loop without a model).
Evaluation runs fine on a CPU (a few minutes for 50 maps).

GIF of a test run (the simulator replays the saved goals and draws the map as it is built):

```bash
cd ../rl
python3 replay_trajectory.py ../../experiments/eval_held_out_50_maps/ckpt_00921600_007_0.csv
python3 replay_trajectory.py ../../experiments/eval_held_out_50_maps/          # one GIF per CSV
```

The 50 test maps can be re-created exactly with `python3 gen_maps.py test_maps` (in `rl/`).

## 4. Use a new checkpoint on the real car

Copy the `.pt` file into `final project/model_checkpoints/`. `pc/rl_explore.py` loads the newest `.pt` there
(or give one with `-p ckpt:=/path/to/ckpt.pt`). See the main README for running the car.
