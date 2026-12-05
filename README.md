# Room-Mapping Robot

<p align="center">
  <img src="docs/demo_rl_exploration.gif" alt="RL planner exploring the room: the car (left) and the live SLAM map in rviz (right)" width="100%">
  <br>
  <em>RL planner (PPO) exploring the test room (4x speed). Left: the car. Right: the live SLAM map in rviz with the route (green).</em>
</p>

A small 2-wheel robot that explores a room on its own, builds a 2D map with a LiDAR, and measures air quality (VOC) on the map. Three ways of choosing where to explore are compared on the real car and in a simulator:

1. **Frontier exploration**: a classic rule-based baseline.
2. **RL planner**: a PPO policy with a U-Net, trained in our own simulator.
3. **LLM agent**: Claude, driving the car through an HTTP API.

The design rule is **"MCU drives, PC thinks"**:
- The ESP32 only does real-time work: speed control, reading sensors, forwarding LiDAR packets.
- All mapping and decision making runs on a PC with ROS 2.

---

## 1. System overview

<p align="center">
  <img src="docs/system_diagram.png" alt="System overview: ESP32-S3 firmware, AWS EC2 UDP relay, and the ROS 2 software on the PC" width="100%">
</p>

**The AWS EC2 relay is optional.** It is only needed when the car and the PC are on different networks.
If both are on the same 2.4 GHz Wi-Fi, set `USE_RELAY 0` in `car_firmware/main/car_config.h` and the car talks
directly to the PC (`robot_ip:=<car IP>`, port 9000); everything else works the same.
See [6.1](#61-firmware-toolchain-windows) (firmware settings) and [6.4](#64-optional-ec2-udp-relay-car-and-pc-on-different-networks) (relay setup).

**UDP packets** (little-endian; car port 9000, PC port 9001):

| Packet | Direction | Size | Content |
|---|---|---|---|
| `CM` | PC → car, ~20 Hz | 16 B | mode, seq, v (m/s), ω (rad/s) |
| `TM` | car → PC, 50 Hz | 78 B | encoder ticks, wheel speeds, PWM, IMU accel + gyro, flags |
| `LD` | car → PC, ~47 Hz | 4 + 8 × 47 B | 8 raw LD19 packets (12 points each) |
| `VC` | car → PC, 1 Hz | 12 B | SGP40 raw VOC signal (SRAW) |

The car stops on its own if no `CM` packet arrives for 0.5 s (failsafe).

---

## 2. Hardware

| Part | Model |
|---|---|
| MCU | ESP32-S3 |
| Motor driver | TB6612FNG (dual H-bridge) |
| Motors | 2 × 12 V DC gear motors with Hall encoders (JGB37-520), 4383 ticks per wheel turn |
| 2D LiDAR | LDROBOT D500 kit (STL-19P / LD19), 360°, 10 Hz, up to 12 m |
| IMU | MPU6050 (I²C 0x68) |
| VOC sensor | Adafruit SGP40 (I²C 0x59, 3.3 V) |
| Power | 3S 18650 pack (12.6 V) + 12 V → 5 V buck converter |
| Chassis | acrylic 2WD chassis + 3D-printed middle deck and shell |

**Pins** (`car_firmware/main/car_config.h`):

| Signal | GPIO |
|---|---|
| I²C SDA / SCL (IMU + SGP40, shared bus) | 8 / 9 |
| LD19 Tx → ESP32 RX | 18 (LD19 PWM pin → GND = default 10 Hz) |
| Left motor PWMA / AIN1 / AIN2 | 4 / 5 / 6 |
| Right motor PWMB / BIN1 / BIN2 | 7 / 15 / 16 |
| Left encoder A / B | 10 / 11 |
| Right encoder A / B | 12 / 13 |

---

## 3. Methods

### 3.1 Firmware (`car_firmware/`, ESP-IDF v5.5, FreeRTOS)

- **Control task** (core 1, 50 Hz):
  - Receives `CM` (v, ω) and applies ramp limits (0.3 m/s², 2 rad/s²).
  - Wheel speeds: `v_left = v − ω·L/2`, `v_right = v + ω·L/2`.
  - Feed-forward PWM: `18 % + 0.82 × (v_wheel / 0.62 m/s) × 100 %`. The PI loop is off (KP = KI = 0).
  - A stop command sets the PWM to 0 at once.
  - Reads the encoders (PCNT ×4) and the IMU, then sends `TM`.
- **LiDAR task** (core 0): checks the CRC of each LD19 packet and bundles 8 packets into one `LD` UDP packet.
- **VOC task** (core 0): reads the SGP40 once per second and sends a `VC` packet.
- **Wi-Fi**: two saved networks, switching after 2 failures.
  - `USE_RELAY 1`: the car talks only to the EC2 relay.
  - `USE_RELAY 0`: the car talks directly to the PC on the LAN.
  - For direct mode, flash `car_firmware/` with `USE_RELAY 0`.

### 3.2 PC side (ROS 2)

- **`car_bridge.py`**
  - **Odometry** from every `TM` packet: distance from the wheels, heading from the gyro (scale 1.025, bias re-learned while standing still). Published as `odom → base_link` and `/odom`.
  - **LaserScan**: `LD` packets → one 360-bin scan per LiDAR turn on `/scan`.
  - Static TF `base_link → laser` (LD19 0° points to the car's right, yaw −90°).
- **slam_toolbox** (`slam.yaml`): online async SLAM.
  - Adds a scan every 0.15 m or 0.15 rad of motion and redraws `/map` every 1 s.
  - Loop closure is on. The code is unchanged; only the parameters are tuned.

### 3.3 Frontier exploration (`explore_frontier.py`, baseline)

1. **Frontier** = known free cells next to unknown cells, grouped into edges (≥ 30 cm). Fake edges along speckled walls are dropped.
2. **BFS** from the robot gives the route distance to every cell. Cells near walls get extra cost.
3. **Goal** for each edge: the closest reachable cell at the edge.
4. **Cost** = route distance − bonus for a long edge (≤ 0.45) + penalty for turning around (≤ 0.4). The cheapest edge becomes the goal and is kept until it is reached, explored, or unreachable. A new edge < 1 m away on the way is visited first.
5. **Nudge at the start**: if the first, spotty map has no usable edge, drive up to 0.7 m toward open space and look again.
6. **A\*** on the 5 cm map, with extra cost near walls, is smoothed into straight segments and re-planned every 4 s.
7. **Pure-pursuit-style tracking** at 10 Hz:
   - Aim at the path point 35 cm ahead; turn in place if the heading error is > 60°.
   - LiDAR safety check before every command: the car's footprint is simulated 0.6 s ahead.
   - Escape moves when blocked; give up after 10 s without progress.
8. **Done** when no reachable frontier is left, or the map grows < 0.5 m² in 120 s. The map and `stats.txt` are saved to `experiments/room_<date>_<time>/`.

### 3.4 RL planner (`train_ppo_exploration/`, `pc/rl_explore.py`)

- **Hierarchical**: the policy picks *where* to go (a goal cell); the same planner drives there. One RL step lasts until the car arrives, gets blocked, or 10 s pass.
- **Observation**: a robot-centred, north-up 128 × 128 map, 0.25 m per cell (32 m × 32 m).
  - 5 channels: wall, free fraction, unknown fraction, trail, reachable.
  - 4 scalars: sin θ, cos θ, coverage, time / max_time.
- **Action**: one cell of the 128 × 128 map, masked to reachable cells.
- **Reward** (semi-MDP): `r = 0.01 × (−Δt + 100 · (γ^Δt · coverage′ − coverage))`, γ = 0.995 per second.
  - Time costs, new area pays.
  - The shaping term is potential-based, so it does not change the optimal policy.
- **Episode end**: 95 % coverage (terminated), or `120 s + 8 s/m²` (truncated, bootstrapped).
- **Network** (`train_ppo_exploration/model/unet.py`): U-Net, about 3.5 M parameters.
  - Residual blocks 128 → 8 with widths 32/64/96/128/192, plus KataGo-style global pooling at 8 × 8.
  - Decoder with skip connections back to 128.
  - Policy head: 1×1 conv → 128 × 128 logits.
  - Value head: pooled 8 × 8 features + scalars → MLP.
- **PPO** (`train_ppo_exploration/model/train_ppo.py`):
  - 32 envs × 64 steps = 2048 steps per update; 4 epochs, minibatch 64.
  - Adam, lr 3e-4; clip 0.2; GAE λ 0.95 with γ^Δt.
  - Entropy coef. 0.01, value coef. 0.5, grad-norm clip 0.5, target KL 0.03.
- **Simulator** (`train_ppo_exploration/rl/room_env.py`):
  - Procedural floor plans (`rl/gen_maps.py`: single room, apartment by BSP split, office with corridor, L-shape, hall).
  - LiDAR drop-out and noise model measured on the real car, with ±50 % domain randomization.
  - SLAM-like mapping (a scan after 0.15 m of travel) and a Dijkstra planner.
- **Curriculum** (switched by training steps): single rooms (0–0.3 M) → + apartments (0.3–1 M) → all layouts.
  - The deployed checkpoint (921,600 steps) is still in stage 2.
- **Real car** (`pc/rl_explore.py`): builds exactly the same observation from the SLAM map and drives with explore_frontier's planner and safety code.
  - `coverage` is estimated as known free area ÷ `area_m2` (an assumed room size).

### 3.5 LLM agent (`pc/car_agent.py --serve`)

- A local HTTP/JSON API on `127.0.0.1:8765`.
  - **GET**: `/pose`, `/status`, `/scan?step=30`, `/map?step=3` (text map: `#` wall, `.` free, `?` unknown, `R` robot).
  - **POST**: `/move`, `/turn`, `/goto {x, y}` (A\* + path following), `/stop`, `/timer/start`, `/save`.
- The LLM (Claude) only sends `curl` commands; it writes no code. The prompt is in the claude.ai project doc `agent-prompt.md`.

### 3.6 VOC survey (`pc/voc_survey.py`)

- After exploring, the car places grid points 1 m apart (≥ 0.30 m from walls, skipping table-leg areas).
- Visit order: Dijkstra distances + nearest neighbour + 2-opt, so walls are taken into account.
- At each point it waits until SRAW is steady (≤ 30 s), then records 10 s.
- Drift is corrected with reference points at the start and end. The output is an interpolated VOC map.
- `SRAW` is the SGP40 raw signal (no unit); lower = more VOC.

### 3.7 Calibration

- **Distance**: drive 1 m. Odometry first said 0.90 m, so the effective wheel diameter was set to 66.9 mm.
- **Rotation**: turn exactly 3 times. This gives gyro scale 1.025 and effective wheel base 0.1356 m.
- **Max wheel speed**: 0.47 m/s at 80 % PWM, giving 0.62 m/s at 100 % under the MIN_PWM model.

---

## 4. Results (summary)

**VOC survey of the test room** (after exploration; 25 points measured, 4 skipped):

<p align="center">
  <img src="docs/voc_survey.png" alt="VOC survey map of the test room" width="100%">
</p>

The VOC level is clearly higher in the left and middle parts of the room (peak +197 SGP40 raw ticks above the cleanest
10 % of the points), while the large room on the right is the cleanest.

**Real car, same room (≈ 23 m²), same start:**

| Method | n | Time (s) | Route (m) |
|---|---|---|---|
| explore_frontier | 8 | 183.1 ± 33.3 | 28.9 ± 6.4 |
| RL planner (PPO) | 2 | 115.5 ± 13.3 | 14.3 ± 0.7 |
| Claude agent | 1 | 298.7 (126.7 moving) | 16.2 |

**Simulator, 50 held-out test maps:**

| Metric | RL planner | Frontier |
|---|---|---|
| Coverage | 0.948 ± 0.051 | 0.961 ± 0.022 |
| Maps reaching 95 % | 39 / 50 | 47 / 50 |
| t90 (46 maps both reach 90 %) | 226.4 ± 291.1 s | 302.8 ± 288.7 s |
| Median time ratio RL / frontier (t90) | 0.65 | — |

Raw data:
- Simulator: `experiments/eval_held_out_50_maps/eval_stage1_50maps.json` and `train_ppo_exploration/rl/frontier_test_maps.json`

---

## 5. Code map

```
final project/
├─ car_firmware/            ESP32 firmware (relay mode). main/main.c, main/car_config.h (all settings)
├─ pc/
│  ├─ mapping.launch.py     car_bridge + slam_toolbox + rviz2 (arguments: robot_ip, robot_port, cmd_timeout, ...)
│  ├─ car_bridge.py         UDP ↔ ROS 2 (/odom, /imu, /scan, /voc_raw, /cmd_vel)
│  ├─ slam.yaml             slam_toolbox parameters
│  ├─ mapping.rviz          rviz layout
│  ├─ explore_frontier.py   frontier exploration (the version used in all experiments)
│  ├─ rl_explore.py         RL policy on the real car
│  ├─ car_agent.py          HTTP API for LLM agents (--serve)
│  ├─ voc_survey.py         VOC grid survey after exploring
│  ├─ voc_logger.py         VOC + position logger, VOC map plots
│  ├─ run_explore_voc.sh    one command: launch → explore → VOC survey
│  └─ AWS_EC2/relay.py      UDP relay, runs on the EC2 VM
├─ train_ppo_exploration/
│  ├─ rl/                   simulator: room_env.py, gen_maps.py, load_maps.py, baselines.py,
│  │                        run_baselines.py, test_env.py, replay_trajectory.py (GIF), test_maps/ (50 maps)
│  └─ model/                unet.py, train_ppo.py, evaluate.py, vec_env.py, ppo_utils.py
├─ model_checkpoints/       trained policy (.pt), not in git: download it from the v1.0 release (see 7.3)
├─ experiments/             new runs are saved here (room_*, rl_explore_*, agent_*, voc_survey_*)
│  └─ eval_held_out_50_maps/  simulator test of the RL checkpoint: one CSV + GIF per map, eval JSON
└─ docs/                    pictures used in this README
```

---

## 6. Setting up a new computer

Tested on Windows 11 + WSL2 (Ubuntu 24.04). A native Ubuntu 24.04 machine works the same; skip the WSL parts.

### 6.1 Firmware toolchain (Windows)

1. Install **ESP-IDF v5.5** with the Espressif Windows installer, then open the "ESP-IDF 5.5 CMD/PowerShell" shortcut.
2. Copy `car_firmware/main/car_config.example.h` to `car_firmware/main/car_config.h` (this file is not in git,
   because it holds your Wi-Fi passwords), then edit it:
   - `WIFI_SSID`/`WIFI_PASS` and `WIFI_SSID2`/`WIFI_PASS2`. The network must be **2.4 GHz**.
   - `USE_RELAY` and `RELAY_IP`: use `0` for a direct LAN connection.
   - **Don't publish this file with real passwords.**
3. Build and flash:
   ```
   cd "<path>\final project\car_firmware"
   idf.py set-target esp32s3      # only the first time on a new machine
   idf.py build
   idf.py -p COM3 flash monitor   # use your COM port
   ```
   - Unplug the 5 V wire while the ESP32 is on USB.
   - Keep the car still at boot: the IMU measures its gyro zero.

### 6.2 WSL2 + Ubuntu 24.04

```powershell
wsl --install -d Ubuntu-24.04
```

- In `%USERPROFILE%\.wslconfig`, set `[wsl2]` `networkingMode=mirrored`.
- Allow the car's UDP packets into WSL (PowerShell as administrator):
  ```powershell
  New-NetFirewallHyperVRule -Name WSL-UDP-9001 -DisplayName "WSL UDP 9001" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol UDP -LocalPorts 9001
  ```

### 6.3 ROS 2 Jazzy and packages (inside Ubuntu)

Install ROS 2 Jazzy (desktop) by following the official guide: https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html. Then:

```bash
sudo apt install ros-jazzy-slam-toolbox ros-jazzy-rmw-cyclonedds-cpp \
                 ros-jazzy-teleop-twist-keyboard ros-jazzy-nav2-map-server \
                 python3-numpy python3-scipy python3-matplotlib python3-pil python3-pip

# add to ~/.bashrc
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp           # Fast DDS nodes can't find each other under WSL mirrored networking
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
```

For the RL policy on the car (CPU is enough):

```bash
python3 -m pip install --user --break-system-packages torch --index-url https://download.pytorch.org/whl/cpu
```

Keep numpy from apt (1.26); don't upgrade it with pip, or ROS may break.

### 6.4 Optional: EC2 UDP relay (car and PC on different networks)

1. Launch a small Ubuntu VM and give it an **Elastic IP**.
2. Security group: inbound **UDP 9001** (car) and **UDP 9002** (PC).
3. Copy `pc/AWS_EC2/relay.py` to the VM and run it:
   ```bash
   cd ~/relay && nohup python3 relay.py --pc-ip <your home public IP> > relay.log 2>&1 &
   tail -n 5 relay.log        # should show "car is at ..." and "PC is at ..."
   ```
4. Firmware: in `car_firmware/main/car_config.h` set `USE_RELAY 1` and `RELAY_IP "<Elastic IP>"`, then re-flash.
5. On the PC, use `robot_ip:=<Elastic IP> robot_port:=9002`.
6. Don't use a full-tunnel VPN on the PC during runs: it changes the public IP, and `--pc-ip` then blocks the commands.

### 6.5 Optional: GPU server for training

See [train_ppo_exploration/README.md](train_ppo_exploration/README.md#1-set-up-the-environment): Slurm container
(`run_tid.sh`) or your own GPU machine (pip).

---

## 7. How to run

All PC commands are run in Ubuntu from `final project/pc`:

```bash
cd "/mnt/c/Users/<you>/Desktop/Duke 1st semester/Full-Stack IoT Systems/final project/pc"
```

Replace `<CAR>` with the car's IP (direct mode, port 9000) or with `<Elastic IP> robot_port:=9002` (relay mode). **Restart the launch after every car reboot**: the odometry would jump otherwise.

### 7.1 Frontier exploration (baseline)

```bash
ros2 launch ./mapping.launch.py robot_ip:=<CAR> cmd_timeout:=0.5     # terminal 1
python3 explore_frontier.py --ros-args -p return_home:=false         # terminal 2
```

The map, route picture and `stats.txt` go to `experiments/room_<date>_<time>/`. Another folder: `-p save_dir:=/path/to/folder` (also works for `rl_explore.py`). Other parameters: [Appendix A.4](#a4-explore_frontierpy-parameters). Stop explore before closing the launch.

### 7.2 Explore + VOC survey in one command

Switch the car on ≥ 2 min before (SGP40 warm-up), with the relay running:

```bash
bash run_explore_voc.sh            # explore, then voc_survey.py
bash run_explore_voc.sh during     # log VOC while exploring
bash run_explore_voc.sh logger     # explore, then log VOC where the car stopped
python3 voc_survey.py --render ../experiments/voc_survey_<date>_<time>     # redraw the VOC map
```

### 7.3 RL planner on the car

**Trained checkpoint** (not in git): download `ckpt_00921600.pt` from the [v1.0 release](https://github.com/SodiumJu/room-mapping-robot/releases/tag/v1.0) into
`model_checkpoints/`, or with the GitHub CLI:

```bash
gh release download v1.0 -p "ckpt_00921600.pt" -D model_checkpoints     # run in the repo root
```

```bash
ros2 launch ./mapping.launch.py robot_ip:=<CAR> cmd_timeout:=0.5
python3 rl_explore.py --ros-args -p area_m2:=23.0      # set area_m2 to the real free area (m²)
```

- The newest checkpoint in `model_checkpoints/` is used by default; change it with `-p ckpt:=<path>`.
- Stop rules:
  - est. coverage ≥ `end_cov` (0.95) and the map grew < 0.05 m² in 10 s;
  - or no reachable frontier;
  - or the map stopped growing.
- Output: `experiments/rl_explore_<date>_<time>/`, including `rl_steps.csv`.

### 7.4 LLM agent

```bash
ros2 launch ./mapping.launch.py robot_ip:=<CAR> cmd_timeout:=0.5
python3 car_agent.py --serve            # HTTP on 127.0.0.1:8765 (add --host 0.0.0.0 if Windows can't reach it)
curl localhost:8765/help
```

Give the agent (for example Claude Code) the prompt from the claude.ai project doc `agent-prompt.md`. It is not in this folder; copy it here if you want it next to the code. Ctrl-C saves the map and times.

### 7.5 Simulator, training and evaluation

Everything for the RL planner is in [train_ppo_exploration/README.md](train_ppo_exploration/README.md):

- [Train](train_ppo_exploration/README.md#2-train) the PPO + U-Net policy
- [Simulation test](train_ppo_exploration/README.md#3-simulation-test-report-table-2): RL vs. frontier on the 50
  held-out maps, the report's Table 2, GIFs of the test runs
- [Use a new checkpoint on the real car](train_ppo_exploration/README.md#4-use-a-new-checkpoint-on-the-real-car)
- Details: [model/README.md](train_ppo_exploration/model/README.md) (network, trainer options) and
  [rl/README.md](train_ppo_exploration/rl/README.md) (simulator)

---

## Appendix: hardware checks and troubleshooting

### A.1 Firmware settings and flashing

- First copy `car_firmware/main/car_config.example.h` to `car_config.h` (not in git).
- `car_firmware/main/car_config.h`: `WIFI_SSID` / `WIFI_PASS` (**2.4 GHz only**; on an iPhone hotspot turn on
  "Maximize Compatibility"). This file holds Wi-Fi passwords: never commit or share it.
- Flash in the ESP-IDF PowerShell: `idf.py -p COM3 flash monitor`. Write down the IP from `==== car IP: ... ====`.
- Keep the car **still for 1 s at boot**: the gyro measures its zero then.
- When the ESP32 is on USB, unplug the wire to its 5V pin. The motors only run on the battery.
- The serial monitor prints one line per second; `lidar ... pkt/s` should be about **375**. If it is 0, check that
  the LD19 has 5 V, its Tx goes to GPIO18, and its PWM pin is on GND.

### A.2 LiDAR position and direction (do this before any mapping)

- `laser_x` / `laser_y` (launch arguments): LiDAR centre in metres **in front of** / **to the left of** the
  centre between the wheels (negative = behind / to the right).
- Direction test: car still, a box about 50 cm **in front** of the car. In rviz the box must appear on the side of
  the **red axis** of `base_link`. Current setting (measured 2026-11-29): `laser_yaw_deg:=-90` (default in
  `mapping.launch.py`). If the box shows up elsewhere, change `laser_yaw_deg` from its current value by:

  | box appears | change `laser_yaw_deg` by |
  |---|---|
  | in front | nothing |
  | behind | +180 |
  | on the left (green axis side) | -90 |
  | on the right | +90 |

- Then put the box on the car's **left**. If it appears on the right (mirrored), add `lidar_clockwise:=false`.
- A wrong direction makes the map worse and worse while driving.

### A.3 Mapping tips and saving

- Drive **slowly** (about 0.1 m/s straight, slow turns); fast turns smear the scans.
- Go along the walls and **come back to the start**: slam_toolbox then corrects the whole map (loop closure).
- Nobody should walk near the LiDAR while mapping.
- rviz: white = free, black = wall / obstacle, grey = not scanned yet.
- The exploration programs save the map themselves (`experiments/`). To save by hand:
  `ros2 run nav2_map_server map_saver_cli -f ~/maps/room` (writes `room.pgm` + `room.yaml`).
- Always stop the exploration program **before** closing the launch, or the map is gone.

### A.4 `explore_frontier.py` parameters

Add after `--ros-args`, e.g. `python3 explore_frontier.py --ros-args -p speed:=0.12`.

| parameter | default | meaning |
|---|---|---|
| `speed` | 0.15 m/s | driving speed |
| `robot_radius` | 0.13 m | the path never comes closer to a wall (a 45 cm hallway still works) |
| `clearance` | 0.35 m | closer than this to a wall costs extra, so the path stays in the middle |
| `through_unknown` | true | may drive through spotty, half-unknown areas (common at the far end of hallways) |
| `min_frontier` | 6 cells (30 cm) | ignore smaller open edges |
| `frontier_wall_gap` / `frontier_min_far` | 0.10 m / 2 | ignore fake edges along speckled walls |
| `no_progress_time` | 10 s | no progress towards the goal for this long: back up and pick another goal |
| `gain_window` / `min_gain` | 120 s / 0.5 m² | stop when the free area grew less than `min_gain` in `gain_window` |
| `car_front` / `car_rear` / `car_half_width` | 0.15 / 0.10 / 0.10 m | car outline for the live LiDAR safety check |
| `safety_margin` | 0.04 m | distance kept from obstacles while driving |
| `return_home` | true | drive back to the start when done |
| `save_dir` | `final project/experiments` | where the run folder `room_<date>_<time>/` is saved (`~` works) |

rviz colours: open edges yellow = reachable, purple = no way there, grey = given up / visited; pink sphere = goal;
blue line = planned path; green line = driven route. (Red dots are LiDAR points.)

### A.5 Troubleshooting

| symptom | what to check |
|---|---|
| bridge prints `NO LiDAR scans` | serial monitor: is `lidar pkt/s` 0? (see A.1) |
| rviz: `No map received` | wait a few seconds; otherwise look for slam_toolbox errors in the launch log |
| double walls / ghost walls | LiDAR direction (A.2), or odometry calibration ([3.7](#37-calibration)) |
| the map slowly bends | drive slower, especially in turns |
| serial monitor shows `RUN`, but the PC keeps saying `waiting for the car` | Windows blocks the UDP replies to WSL: add the firewall rule from section 6 |
| the car stops by itself | it stops if no command arrives for 0.5 s (Wi-Fi drop, program closed); this is the failsafe |
