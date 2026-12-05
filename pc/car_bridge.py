#!/usr/bin/env python3
"""
ROS 2 bridge for the car (step 2):
    /cmd_vel           -> car (UDP)
    car encoders       -> /odom + TF (odom -> base_link)
    car IMU            -> /imu
    car LiDAR (LD19)   -> /scan  + static TF (base_link -> laser)

Run in Ubuntu (WSL):
    python3 car_bridge.py --ros-args -p robot_ip:=<car IP>
or start everything for mapping at once:
    ros2 launch ./mapping.launch.py robot_ip:=<car IP>
"""
import math
import socket
import struct

import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist, TransformStamped, PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import UInt16
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster, Buffer, TransformListener

CMD = struct.Struct("<2sBBIff")          # must match cmd_pkt_t in main.c
TM = struct.Struct("<2sBBHIii8fI6f")     # must match tm_pkt_t in main.c (78 bytes)
VOC = struct.Struct("<2sBBIHH")          # must match voc_pkt_t in main.c (12 bytes): 'VC', flags, pad, t_ms, sraw, pad
LD_LEN = 47                              # one raw LD19 packet (12 points)
LD_POINT = struct.Struct("<HB")          # distance (mm), intensity


def yaw_quat(yaw):
    return math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class CarBridge(Node):
    def __init__(self):
        super().__init__("car_bridge")
        dyn = ParameterDescriptor(dynamic_typing=True)     # accept 180 as well as 180.0

        def p(name, default):
            return self.declare_parameter(name, default, dyn).value

        def num(name, default):
            return float(p(name, default))

        self.ip = str(p("robot_ip", ""))
        self.port = int(p("robot_port", 9000))
        local = int(p("local_port", 9001))
        rate = num("cmd_rate", 20.0)
        # 0 = keep sending the last /cmd_vel (teleop_twist_keyboard only publishes on key press)
        self.cmd_timeout = num("cmd_timeout", 0.0)
        self.odom_frame = p("odom_frame", "odom")
        self.base_frame = p("base_frame", "base_link")
        # LiDAR: where it sits on the car (README.md Appendix A.5 "LiDAR position and direction")
        self.laser_frame = p("laser_frame", "laser")
        lx, ly, lz = num("laser_x", 0.0), num("laser_y", 0.0), num("laser_z", 0.10)
        lyaw = math.radians(num("laser_yaw_deg", 0.0))      # car-frame direction of the LD19 0 deg mark
        self.cw = bool(p("lidar_clockwise", True))          # LD19 angles grow clockwise
        self.nbins = int(p("scan_bins", 360))               # fixed size: slam_toolbox needs it constant
        self.rmin = num("range_min", 0.12)                  # closer = the car itself
        self.rmax = num("range_max", 12.0)
        self.min_int = int(p("min_intensity", 0))
        # heading from the IMU gyro instead of the wheels (wheels slip when turning on the spot)
        self.use_gyro = str(p("use_gyro", True)).lower() in ("true", "1")
        # calibration from the "turn exactly 3 times" test (README.md 3.7 Calibration):
        #   gyro_scale = 1080 / (gyro heading after 3 turns);  wheel_base = 0.133 * (wheel heading / 1080)
        self.gyro_scale = num("gyro_scale", 1.0)
        self.wheel_base = num("wheel_base", 0.0)          # 0 = use the car's WHEEL_BASE_M
        if not self.ip:
            raise SystemExit("set the car IP:  --ros-args -p robot_ip:=<car IP>")

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.sock.bind(("0.0.0.0", local))
        self.sock.setblocking(False)
        self.v = self.w = 0.0
        self.t_cmd = None
        self.seq = 0
        self.prev = None
        self.x = self.y = self.th = 0.0
        self.th_wheel = 0.0                 # heading from the wheels only (for comparison in the log)
        self.prev_t = None
        self.still_n = 0                    # telemetry samples in a row with no encoder ticks
        self.gz_bias = 0.0                  # gyro zero, re-measured whenever the car stands still
        self.n_rx = self.n_scan = 0
        self.n_imu = self.n_voc = 0       # telemetry packets with IMU OK / valid VOC readings (for the status line)
        self.voc_last = None

        self.inc = 2.0 * math.pi / self.nbins
        self.prev_ang = None
        self.first_turn = True
        self.lidar_speed = 0
        self.clear_scan()

        self.odom_pub = self.create_publisher(Odometry, "odom", 20)
        self.imu_pub = self.create_publisher(Imu, "imu", 20)
        self.scan_pub = self.create_publisher(LaserScan, "scan", 10)
        # SGP40 raw VOC signal (SRAW, ~1 Hz, only valid readings; LOWER = MORE VOCs). voc_logger.py records it.
        self.voc_pub = self.create_publisher(UInt16, "voc_raw", 10)
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.base_frame
        t.child_frame_id = self.laser_frame
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = lx, ly, lz
        t.transform.rotation.z, t.transform.rotation.w = yaw_quat(lyaw)
        self.static_tf.sendTransform(t)

        # trail of where the car has been (in the SLAM "map" frame, falls back to "odom") -> /trail
        self.trail = Path()
        self.trail_pub = self.create_publisher(Path, "trail", 2)
        self.tfb = Buffer()
        TransformListener(self.tfb, self)
        self.create_timer(0.5, self.update_trail)

        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 10)
        self.create_timer(1.0 / rate, self.send_cmd)
        self.create_timer(0.005, self.poll)
        self.create_timer(2.0, self.status)
        self.get_logger().info(f"bridge up: car {self.ip}:{self.port}, listening on UDP {local}")

    def on_cmd(self, msg):
        self.v, self.w = msg.linear.x, msg.angular.z
        self.t_cmd = self.get_clock().now()

    def send_cmd(self):
        v, w = self.v, self.w
        if self.cmd_timeout > 0 and self.t_cmd is not None:
            if (self.get_clock().now() - self.t_cmd).nanoseconds * 1e-9 > self.cmd_timeout:
                v = w = 0.0
        self.seq = (self.seq + 1) & 0xFFFFFFFF
        try:
            self.sock.sendto(CMD.pack(b"CM", 0, 0, self.seq, v, w), (self.ip, self.port))
        except OSError as e:
            self.get_logger().warn(f"send failed: {e}", throttle_duration_sec=2.0)

    def poll(self):
        while True:
            try:
                data, _ = self.sock.recvfrom(4096)
            except BlockingIOError:
                return
            if data[:2] == b"LD":
                self.on_lidar(data)
            elif len(data) == TM.size and data[:2] == b"TM":
                self.n_rx += 1
                f = TM.unpack(data)
                self.update_odom(f)
                if f[2] & 2:
                    self.n_imu += 1
                    self.publish_imu(f)
            elif len(data) == VOC.size and data[:2] == b"VC":
                _, flags, _, _, sraw, _ = VOC.unpack(data)
                if flags & 1:                                     # valid reading
                    self.n_voc += 1
                    self.voc_last = sraw
                    self.voc_pub.publish(UInt16(data=int(sraw)))

    # ---------------- LiDAR ----------------
    def clear_scan(self):
        self.ranges = [float("inf")] * self.nbins
        self.intens = [0.0] * self.nbins
        self.n_pts = 0

    def on_lidar(self, data):
        """Packet = 'LD', count, pad, count x raw LD19 packets (CRC already checked on the car)."""
        cnt = data[2]
        if len(data) < 4 + cnt * LD_LEN:
            return
        sign = -1.0 if self.cw else 1.0
        for i in range(cnt):
            o = 4 + i * LD_LEN
            speed, start = struct.unpack_from("<HH", data, o + 2)       # deg/s, 0.01 deg
            end = struct.unpack_from("<H", data, o + 42)[0]
            span = (end - start) % 36000
            if span > 3000:                                              # one packet covers ~9 deg
                continue
            self.lidar_speed = speed
            step = span / 11.0
            for k in range(12):
                a = ((start + step * k) % 36000) / 100.0                 # LD19 angle, deg
                if self.prev_ang is not None and a < self.prev_ang - 180.0:
                    self.publish_scan()                                  # angle wrapped: one turn done
                self.prev_ang = a
                dist, inten = LD_POINT.unpack_from(data, o + 6 + 3 * k)
                r = dist / 1000.0
                if dist == 0 or inten < self.min_int or r < self.rmin or r > self.rmax:
                    continue
                th = sign * math.radians(a)                              # ROS: counter-clockwise
                idx = int((th + math.pi) / self.inc) % self.nbins
                if r < self.ranges[idx]:
                    self.ranges[idx] = r
                    self.intens[idx] = float(inten)
                    self.n_pts += 1

    def publish_scan(self):
        if self.first_turn:                      # the first turn after start is only part of a circle:
            self.first_turn = False              # slam_toolbox would build its first map from it -> skip
            self.clear_scan()
            return
        if self.n_pts >= 50:                     # skip empty turns
            m = LaserScan()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = self.laser_frame
            m.angle_min = -math.pi
            m.angle_increment = self.inc
            m.angle_max = -math.pi + (self.nbins - 1) * self.inc
            m.time_increment = 0.0
            m.scan_time = 360.0 / self.lidar_speed if self.lidar_speed > 0 else 0.1
            m.range_min, m.range_max = self.rmin, self.rmax
            m.ranges = self.ranges
            m.intensities = self.intens
            self.scan_pub.publish(m)
            self.n_scan += 1
        self.clear_scan()

    # ---------------- trail ----------------
    def update_trail(self):
        for frame in ("map", self.odom_frame):
            try:
                tf = self.tfb.lookup_transform(frame, self.base_frame, rclpy.time.Time())
                break
            except Exception:
                tf = None
        if tf is None:
            return
        if self.trail.header.frame_id != frame:           # first point, or the map just appeared
            self.trail = Path()
            self.trail.header.frame_id = frame
        p = tf.transform.translation
        last = self.trail.poses[-1].pose.position if self.trail.poses else None
        if last is None or math.hypot(p.x - last.x, p.y - last.y) >= 0.03:   # add a point every 3 cm
            ps = PoseStamped()
            ps.header.frame_id = frame
            ps.header.stamp = tf.header.stamp
            ps.pose.position.x, ps.pose.position.y = p.x, p.y
            ps.pose.orientation = tf.transform.rotation
            self.trail.poses.append(ps)
        self.trail.header.stamp = self.get_clock().now().to_msg()
        self.trail_pub.publish(self.trail)                  # republish always, so rviz opened later sees it

    # ---------------- IMU + odometry ----------------
    def publish_imu(self, f):
        """IMU data is already in the car frame (x front, y left, z up), so frame = base_link."""
        m = Imu()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.base_frame
        m.orientation_covariance[0] = -1.0          # no orientation estimate from the chip
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = f[16], f[17], f[18]
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = f[19], f[20], f[21]
        for i in (0, 4, 8):
            m.angular_velocity_covariance[i] = 0.0004
            m.linear_acceleration_covariance[i] = 0.04
        self.imu_pub.publish(m)

    def update_odom(self, f):
        tl, tr, vl, vr, tpm, base = f[5], f[6], f[7], f[8], f[13], f[14]
        if self.wheel_base > 0:
            base = self.wheel_base
        gyro_ok = self.use_gyro and bool(f[2] & 2)
        # standing still (no encoder ticks for 0.5 s): the car cannot be turning, so
        #   - ignore the gyro (its zero drifts slowly with temperature)
        #   - and use the time to re-measure that zero (bias)
        if self.prev is not None and tl == self.prev[0] and tr == self.prev[1]:
            self.still_n += 1
        else:
            self.still_n = 0
        still = self.still_n >= 25
        if still and gyro_ok:
            self.gz_bias += 0.02 * (f[21] - self.gz_bias)
        gz = 0.0 if still else (f[21] - self.gz_bias) * self.gyro_scale
        if self.prev is not None and tpm > 0 and base > 0:
            dl, dr = (tl - self.prev[0]) / tpm, (tr - self.prev[1]) / tpm
            ds, dth = (dl + dr) / 2.0, (dr - dl) / base
            self.th_wheel += dth
            if gyro_ok and self.prev_t is not None:
                dt = ((f[4] - self.prev_t) & 0xFFFFFFFF) / 1000.0     # car clock, s
                if 0.0 < dt < 0.2:
                    dth = gz * dt                                      # gyro z, rad/s
            self.x += ds * math.cos(self.th + dth / 2.0)
            self.y += ds * math.sin(self.th + dth / 2.0)
            self.th += dth
        self.prev = (tl, tr)
        self.prev_t = f[4]

        stamp = self.get_clock().now().to_msg()
        qz, qw = yaw_quat(self.th)
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.odom_frame
        t.child_frame_id = self.base_frame
        t.transform.translation.x = self.x
        t.transform.translation.y = self.y
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw
        self.tf.sendTransform(t)

        o = Odometry()
        o.header.stamp = stamp
        o.header.frame_id = self.odom_frame
        o.child_frame_id = self.base_frame
        o.pose.pose.position.x = self.x
        o.pose.pose.position.y = self.y
        o.pose.pose.orientation.z = qz
        o.pose.pose.orientation.w = qw
        o.twist.twist.linear.x = (vl + vr) / 2.0
        o.twist.twist.angular.z = gz if gyro_ok else ((vr - vl) / base if base > 0 else 0.0)
        o.pose.covariance[0] = o.pose.covariance[7] = 0.01
        o.pose.covariance[35] = 0.05
        o.twist.covariance[0] = 0.01
        o.twist.covariance[35] = 0.05
        self.odom_pub.publish(o)

    def status(self):
        imu_pct = 100.0 * self.n_imu / self.n_rx if self.n_rx else 0.0
        voc_ok, self.n_imu, self.n_voc = self.n_voc > 0, 0, 0
        hz, self.n_rx = self.n_rx / 2.0, 0
        shz, self.n_scan = self.n_scan / 2.0, 0
        if hz == 0:
            self.get_logger().warn("no data from the car (IP? same Wi-Fi? car powered on?)")
        else:
            lidar = f"scan {shz:.0f} Hz" if shz > 0 else "NO LiDAR scans"
            src = "gyro" if self.use_gyro else "wheels"
            self.get_logger().info(f"car {hz:.0f} Hz  {lidar}   x={self.x:+.2f} m  y={self.y:+.2f} m  "
                                   f"heading={math.degrees(self.th):+.0f} deg ({src}; wheels say "
                                   f"{math.degrees(self.th_wheel):+.0f}, gyro zero {math.degrees(self.gz_bias):+.2f} deg/s)"
                                   f"   cmd v={self.v:+.2f} w={self.w:+.2f}   IMU OK {imu_pct:.0f} %   "
                                   f"VOC {self.voc_last if voc_ok else '-'}")
            if imu_pct < 90:
                self.get_logger().warn(f"IMU readings failing ({imu_pct:.0f} % OK): heading falls back to the "
                                       f"wheels - check the IMU / I2C wires (SDA GPIO 8, SCL GPIO 9)")

    def stop_car(self):
        for _ in range(3):
            try:
                self.sock.sendto(CMD.pack(b"CM", 0, 0, 0, 0.0, 0.0), (self.ip, self.port))
            except OSError:
                pass


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # we handle Ctrl-C ourselves
    node = CarBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop_car()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
