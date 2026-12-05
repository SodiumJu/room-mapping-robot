# rl/ — exploration simulator (gym-style)

Implements the simulator from `../RL_design.md`. Pure Python + numpy + scipy (no ROS, no GPU).
If `gymnasium` is installed, `RoomExploreEnv` is also a `gymnasium.Env`; otherwise it has the same API.

| file | what |
|---|---|
| `room_env.py` | `RoomExploreEnv`: maps, simulated LD19 LiDAR, SLAM-like mapping, planner, observation, reward |
| `baselines.py` | `FrontierPolicy` (same rules as `pc/explore_frontier.py`) and `RandomPolicy` |
| `run_baselines.py` | run a baseline on the test maps or on generated maps, print times |
| `test_env.py` | self-test (a few seconds) |
| `gen_maps.py`, `load_maps.py` | map generator / loader (same as the 50-map dataset) |
| `test_maps/` | the 50 test maps (`python3 gen_maps.py test_maps` recreates them exactly) |

## Quick start (WSL)

```bash
cd "/mnt/c/Users/yj5ju/Desktop/Duke 1st semester/Full-Stack IoT Systems/final project/train_ppo_exploration/rl"
python3 test_env.py                                              # should print ALL OK
python3 run_baselines.py --policy frontier --maps test_maps     # baseline on the 50 test maps (~2 min)
python3 run_baselines.py --policy random --episodes 5 --render runs/   # random policy, saves pictures
```

```python
from room_env import RoomExploreEnv
env = RoomExploreEnv(seed=0)                     # new generated map every reset
obs, info = env.reset()
while True:
    action = my_policy(obs)                      # int in [0, 128*128), obs["mask"].flat[action] must be True
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
```

## Interface

**Observation** (dict), robot-centred, north-up, 0.25 m per cell, robot in cell (64, 64); array index `[row, col]`, row 0 = south:

| key | shape | content |
|---|---|---|
| `map` | float32 [5, 128, 128] | 0 wall, 1 known-free fraction, 2 unknown fraction, 3 trail, 4 reachable |
| `scalars` | float32 [4] | sin(heading), cos(heading), coverage, time / max_time |
| `mask` | bool [128, 128] | legal actions (= reachable, without the robot's own cell) |

**Action**: `a = row * 128 + col` → goal `x = robot_x + (col − 64 + 0.5)·0.25`, `y = robot_y + (row − 64 + 0.5)·0.25`.
The env drives there with Dijkstra on the robot's **own** map (stays away from walls, may cross "spotty" unknown),
for at most 10 s, scanning like slam_toolbox (only after 0.15 m of travel). Helpers: `env.action_to_world(a)`, `env.world_to_action(x, y)`.

**Reward** (semi-MDP): `r = (−dt + 100·(γ^dt·cov' − cov)) · 0.01`, γ = 0.995 per second.
Use `info["discount"]` (= γ^dt) instead of a fixed γ in GAE / TD targets.
- `coverage` = fraction of the true free space that has been **seen**.
- `terminated` at coverage ≥ 0.95; `truncated` at `max_time` (default `120 s + 8 s/m²`) — bootstrap on truncation.
- Illegal action: robot waits 1 s. Bumping into something it never saw (dark wall): stops, scans, +1 s.

**info**: `dt, discount, coverage, time, max_time, blocked, invalid, n_scans, map, pose`.

## Options (`RoomExploreEnv(**options)`)

| option | default | |
|---|---|---|
| `map_source` | `"generate"` | `"generate"` = new random map per reset; `"folder"` = load `map_folder` |
| `map_folder` | – | e.g. `"test_maps"`; pick one with `env.reset(options={"map_index": i})` |
| `layouts` | all | curriculum, e.g. `("single_room",)` → `("single_room","apartment")` → all five |
| `max_time` | `"auto"` | seconds, or `"auto"` = 120 + 8·free m² |
| `macro_timeout` | 10 | s per RL step |
| `speed`, `turn_speed` | 0.15, 1.0 | m/s, rad/s |
| `robot_radius` | 0.11 | m, planner keeps this from known walls |
| `randomize` | 0.5 | ±50 % domain randomisation of the LiDAR drop rates per episode |
| `drop_dist`, `dark_frac`, ... | measured | LiDAR model, numbers from `RL_design.md` 2.2 (real car, 2026-11-30) |

## Simulated LiDAR (from the real-car measurements)
360 beams, 0.12–12 m. Beam drop = distance table (10 % below 2 m → 40 % past 4.5 m → 60 % at 12 m)
+ up to 4 % at steep incidence, combined with persistent per-surface reflectivity (2 % of 0.5 m wall tiles
almost never return, 7 % often miss). Range noise σ = 2 cm + 1 % of the distance. Missed beams leave the map unknown
(no clearing), so far walls look dotted and spotty like on the real car.

## Baseline numbers (frontier policy, 50 test maps, one CPU core)
47 / 50 reach 95 % (the misses: two 180 m² offices and one 72 m² office run out of time).
Time to 95 %: median ≈ 260 s. Simulator speed ≈ 20–35 RL steps/s per core
(run one env per process for PPO). Random policy: 0 / 5 reach 95 %.

## Not modelled (yet)
SLAM pose error, people / moving objects, the real car's turn-rate error (only affects the low level),
LiDAR intensity. On the real car, build the observation from `car_agent.py` `GET /map` + `/pose` with the
same code (`RoomExploreEnv._obs` logic) and send the chosen goal with `POST /goto`.
