// Copy this file to car_config.h and fill in your Wi-Fi name / password (2.4 GHz) and the relay IP.
// car_config.h is in .gitignore: never commit it.
#pragma once
// =================== EDIT BEFORE FLASHING ===================
#define WIFI_SSID   "CHANGE_ME"       // 2.4 GHz network only (phone hotspot: turn on 2.4 GHz / "CHANGE_ME")
#define WIFI_PASS   "CHANGE_ME"
// second network (e.g. phone hotspot). The car tries the first one; after 2 failed tries it switches to
// the other, and keeps alternating until one works. Comment out these two lines to use only one network.
#define WIFI_SSID2  "CHANGE_ME"
#define WIFI_PASS2  "CHANGE_ME"
#define CMD_PORT    9000                   // the car listens here; it answers whoever sent the last command

// =================== AWS relay (AWS_relay_plan.md) ===================
// 1 = relay mode: from boot the car sends telemetry + LiDAR to the EC2 relay (this keeps the Wi-Fi router's
//     NAT open, so the car can be on any network with internet) and only accepts commands coming from it.
//     PC:  ros2 launch ./mapping.launch.py robot_ip:=<RELAY_IP> robot_port:=9002 cmd_timeout:=0.5
// 0 = direct mode on the same Wi-Fi as the PC (as before):  robot_ip:=<car IP>
#define USE_RELAY   1
#define RELAY_IP    "CHANGE_ME"         // public IP of your EC2 UDP relay (an Elastic IP keeps it fixed)
#define RELAY_PORT  9001                   // relay.py --car-port

// =================== car geometry (measure) ===================
#define WHEEL_DIAMETER_M  0.0669f  // effective, from the 1 m floor test (odometry said 0.897 m)
#define WHEEL_BASE_M      0.133f   // distance between the CENTRES of the two wheels
#define TICKS_PER_REV     4383.0f  // encoder counts for one wheel turn (README step 5 shows how to measure)

// =================== direction fixes (README step 4) ===================
#define LEFT_MOTOR_INVERT   1
#define RIGHT_MOTOR_INVERT  0
#define LEFT_ENC_INVERT     0
#define RIGHT_ENC_INVERT    1

// =================== speed control ===================
#define CONTROL_HZ       50
#define CMD_TIMEOUT_MS   500       // no command for this long -> motors stop (failsafe)
#define MAX_WHEEL_SPEED  0.62f     // m/s at 100 % PWM (key 4: 0.47 m/s at 80 %, fitted to the MIN_PWM model)
#define MAX_PWM          95.0f     // %   (battery 12.6 V is a bit above the 12 V motors)
#define MIN_PWM          18.0f     // %   needed to get the wheel moving at all
#define PI_HZ            10        // how often the speed correction is recalculated (speed = ticks over 0.1 s)
// KP = KI = 0 -> PI off: speed is turned straight into PWM (feed-forward only, smooth like key 3).
// To turn PI back on later (e.g. for Nav2), use KP 40 and KI 250.
#define KP               0.0f      // %  per (m/s) of speed error   (bigger = stronger, but shakier)
#define KI               0.0f      // %  per (m/s * s)  (slowly removes the remaining speed error)
#define PWM_SLEW         60.0f     // %/s  max PWM change in velocity mode (smaller = smoother)
#define RAW_PWM_RATE     30.0f     // %/s  ramp for test keys 1-4 (0 -> 30 % takes 1 s)
#define MAX_ACCEL        0.30f     // m/s^2   speed ramp: 0 -> 0.12 m/s takes 0.4 s (smaller = gentler start)
#define MAX_ANG_ACCEL    2.0f      // rad/s^2 turn ramp

// =================== IMU (MPU6050, I2C) ===================
#define IMU_ADDR    0x68
// VOC sensor SGP40 on the same I2C bus (VIN 3.3V, SDA = PIN_SDA, SCL = PIN_SCL). Missing sensor = VOC off.
#define SGP40_ADDR  0x59
// Which chip axis points to the car's FRONT / LEFT / UP, and its sign (+1 or -1).
// Defaults = board lying flat, chip x towards the front. Check with README step 9.
#define IMU_FWD_AXIS    1      // 0 = chip x, 1 = chip y, 2 = chip z   (tilt test: chip y points forward)
#define IMU_FWD_SIGN    (+1)
#define IMU_LEFT_AXIS   0      // chip x points to the right, so left = -x
#define IMU_LEFT_SIGN   (-1)
#define IMU_UP_AXIS     2
#define IMU_UP_SIGN     (+1)

// =================== LiDAR (LD19, UART) ===================
#define LIDAR_BAUD      230400
#define LIDAR_BATCH     8          // LD19 packets per UDP packet (8 x 47 B, ~45 UDP packets/s)

// =================== pins (same as the wiring table) ===================
#define PIN_SDA     8
#define PIN_SCL     9
#define PIN_LIDAR_RX 18            // LD19 Tx -> GPIO18 (LD19 PWM pin -> GND = default 10 Hz)
#define PIN_PWMA    4
#define PIN_AIN1    5
#define PIN_AIN2    6
#define PIN_PWMB    7
#define PIN_BIN1    15
#define PIN_BIN2    16
#define PIN_ENCL_A  10
#define PIN_ENCL_B  11
#define PIN_ENCR_A  12
#define PIN_ENCR_B  13
