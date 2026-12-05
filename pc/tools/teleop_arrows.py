#!/usr/bin/env python3
"""
teleop_arrows.py - drive the car with the ARROW KEYS (publishes /cmd_vel, so mapping.launch.py must run).

    Up / Down      forward / backward   (hold the key; the car stops ~0.6 s after you let go)
    Left / Right   turn left / right on the spot
    Space          stop now
    + / -          linear speed  +/- 0.02 m/s   (0.05 .. 0.30)
    ] / [          turn speed    +/- 0.1 rad/s  (0.2 .. 1.0)
    q              quit (sends stop)

Defaults are slow (0.15 m/s, 0.4 rad/s) so scan_stats.py keeps the scans (it skips > 0.3 m/s or > 0.5 rad/s).
A terminal only repeats the LAST key held, so drive straight and turn on the spot (no curves).
Do not run together with explore_frontier.py / car_agent.py (they also send /cmd_vel).
"""
import curses
import time

import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist

HOLD = 0.6        # s: keep moving this long after the last key repeat (covers the terminal's first repeat delay)
RATE = 20.0       # Hz


def run(scr):
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node("teleop_arrows")
    pub = node.create_publisher(Twist, "cmd_vel", 10)
    speed, turn = 0.15, 0.4
    v_dir = w_dir = 0
    t_v = t_w = 0.0
    curses.curs_set(0)
    scr.nodelay(True)
    scr.keypad(True)

    def send(v, w):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        pub.publish(t)

    try:
        while True:
            now = time.time()
            while True:
                k = scr.getch()
                if k == -1:
                    break
                if k == 27:                       # raw escape sequence (terminals send ESC [ A or ESC O A)
                    a, b = scr.getch(), scr.getch()
                    if a in (ord("["), ord("O")):
                        k = {ord("A"): curses.KEY_UP, ord("B"): curses.KEY_DOWN,
                             ord("C"): curses.KEY_RIGHT, ord("D"): curses.KEY_LEFT}.get(b, -1)
                if k == curses.KEY_UP:
                    v_dir, w_dir, t_v = 1, 0, now
                elif k == curses.KEY_DOWN:
                    v_dir, w_dir, t_v = -1, 0, now
                elif k == curses.KEY_LEFT:
                    w_dir, v_dir, t_w = 1, 0, now
                elif k == curses.KEY_RIGHT:
                    w_dir, v_dir, t_w = -1, 0, now
                elif k == ord(" "):
                    v_dir = w_dir = 0
                elif k in (ord("+"), ord("=")):
                    speed = min(0.30, round(speed + 0.02, 2))
                elif k in (ord("-"), ord("_")):
                    speed = max(0.05, round(speed - 0.02, 2))
                elif k == ord("]"):
                    turn = min(1.0, round(turn + 0.1, 1))
                elif k == ord("["):
                    turn = max(0.2, round(turn - 0.1, 1))
                elif k in (ord("q"), ord("Q")):
                    return
            if now - t_v > HOLD:
                v_dir = 0
            if now - t_w > HOLD:
                w_dir = 0
            v, w = v_dir * speed, w_dir * turn
            send(v, w)
            rclpy.spin_once(node, timeout_sec=0)

            scr.erase()
            scr.addstr(0, 0, "teleop_arrows  (hold an arrow key to drive)")
            scr.addstr(2, 0, "Up/Down = forward/back   Left/Right = turn   Space = stop   q = quit")
            scr.addstr(3, 0, "+/- = speed            ]/[ = turn speed")
            scr.addstr(5, 0, f"speed {speed:.2f} m/s   turn {turn:.1f} rad/s")
            scr.addstr(6, 0, f"now:  v = {v:+.2f} m/s   w = {w:+.2f} rad/s")
            if speed > 0.3 or turn > 0.5:
                scr.addstr(8, 0, "note: scan_stats.py skips scans above 0.30 m/s or 0.5 rad/s")
            scr.refresh()
            time.sleep(1.0 / RATE)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(3):
            send(0.0, 0.0)
            time.sleep(0.05)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    curses.wrapper(run)
    print("teleop_arrows: stopped")
