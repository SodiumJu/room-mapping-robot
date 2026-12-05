"""
Step 2: map the room.  Starts car_bridge + slam_toolbox + rviz2.

    cd ".../final project/pc"
    ros2 launch ./mapping.launch.py robot_ip:=192.168.1.158

Drive with teleop_twist_keyboard in a second terminal. Save the map with
    ros2 run nav2_map_server map_saver_cli -f ~/maps/room
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))


def generate_launch_description():
    args = {
        "robot_ip": ("", "car IP (shown on the serial monitor), or the EC2 relay IP"),
        "robot_port": ("9000", "9000 = car directly; 9002 = through the EC2 relay (AWS_relay_plan.md)"),
        "laser_x": ("0.0", "LiDAR centre, metres in front of the wheel axle centre"),
        "laser_y": ("0.0", "LiDAR centre, metres to the left"),
        "laser_z": ("0.10", "LiDAR height above the floor-ish (only for display)"),
        # measured 2026/11/29: the LD19 0-degree side (the side with the arrow) faces the car's RIGHT
        "laser_yaw_deg": ("-90.0", "direction of the LD19 0 deg mark: 0 = front, 90 = left, 180 = back, -90 = right"),
        "lidar_clockwise": ("true", "set false if the scan looks mirrored (left/right swapped)"),
        "use_gyro": ("true", "heading from the IMU gyro (true) or from the wheels (false)"),
        # calibrated 2026/11/29: 3 turns on the spot -> gyro said 1054 deg, wheels 1101 deg
        "gyro_scale": ("1.025", "gyro calibration: 1080 / (gyro heading after exactly 3 turns)"),
        "wheel_base": ("0.1356", "wheel-base calibration in m (0 = use the car's WHEEL_BASE_M)"),
        "cmd_timeout": ("0.0", "0 = keep the last /cmd_vel (keyboard); 0.5 = stop if nobody publishes (autonomous)"),
        "local_port": ("9001", "UDP port the car sends to (close teleop_udp.py first; it uses 9001 too)"),
        "rviz": ("true", "start rviz2"),
    }
    decl = [DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in args.items()]
    lc = {k: LaunchConfiguration(k) for k in args}

    bridge_cmd = ["python3", os.path.join(HERE, "car_bridge.py"), "--ros-args"]
    for k in ("robot_ip", "robot_port", "laser_x", "laser_y", "laser_z", "laser_yaw_deg", "lidar_clockwise", "use_gyro", "gyro_scale", "wheel_base", "cmd_timeout", "local_port"):
        bridge_cmd += ["-p", [k, ":=", lc[k]]]
    bridge = ExecuteProcess(cmd=bridge_cmd, output="screen", name="car_bridge")

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("slam_toolbox"), "launch", "online_async_launch.py")),
        launch_arguments={"slam_params_file": os.path.join(HERE, "slam.yaml"),
                          "use_sim_time": "false"}.items())

    rviz = Node(package="rviz2", executable="rviz2", output="log",
                arguments=["-d", os.path.join(HERE, "mapping.rviz")],
                condition=IfCondition(lc["rviz"]))

    return LaunchDescription(decl + [bridge, slam, rviz])
