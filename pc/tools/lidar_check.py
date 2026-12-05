#!/usr/bin/env python3
"""
LiDAR check: prints the closest distance in front / left / back / right of the CAR
(uses the laser_yaw_deg / lidar_clockwise you gave car_bridge or mapping.launch.py).

Run while car_bridge (or mapping.launch.py) is running:
    python3 lidar_check.py
Put a box in front of the car -> FRONT should drop to that distance; then try the left side.
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener

SECTORS = (("FRONT", 0), ("LEFT", 90), ("BACK", 180), ("RIGHT", -90))


class Check(Node):
    def __init__(self):
        super().__init__("lidar_check")
        self.tfb = Buffer()
        TransformListener(self.tfb, self)
        self.yaw = None
        self.scan = None
        self.n = 0
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_timer(0.5, self.show)

    def on_scan(self, m):
        self.n += 1
        if self.yaw is None:
            try:
                q = self.tfb.lookup_transform("base_link", m.header.frame_id, rclpy.time.Time()).transform.rotation
                self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            except Exception:
                return
        self.scan = m

    def show(self):
        if self.scan is None:
            print("waiting for /scan ...  (is car_bridge running? does it say 'scan 10 Hz'?)")
            return
        m = self.scan
        best = {name: (float("inf"), 0.0) for name, _ in SECTORS}
        valid = 0
        for i, r in enumerate(m.ranges):
            if not (m.range_min < r < m.range_max):
                continue
            valid += 1
            a = math.degrees(m.angle_min + i * m.angle_increment + self.yaw)
            for name, c in SECTORS:
                d = (a - c + 180.0) % 360.0 - 180.0
                if abs(d) <= 15.0 and r < best[name][0]:
                    best[name] = (r, (a + 180.0) % 360.0 - 180.0)
        hz, self.n = self.n * 2, 0
        cells = "   ".join(f"{name:5s} {r:5.2f} m" if r < 99 else f"{name:5s}   --  " for name, (r, _) in best.items())
        print(f"{cells}    | {valid}/{len(m.ranges)} points, {hz} scans/s")


def main():
    rclpy.init()
    node = Check()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
