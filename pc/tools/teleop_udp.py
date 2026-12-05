#!/usr/bin/env python3
"""
Step 1 test: drive the car with the keyboard over UDP and watch the wheel data.
No ROS needed. Run in Ubuntu (WSL):   python3 teleop_udp.py <car IP>

Keys
  w / s   faster forward / backward       a / d   turn left / right
  space   stop                            o       reset odometry
  1 / 2   RAW test: only LEFT / only RIGHT wheel forward 30 %
  3       RAW test: both wheels forward 30 %
  4       RAW test: both wheels forward 80 %  (to measure MAX_WHEEL_SPEED)
  0       back to normal (velocity) mode, stopped
  q       quit (stops the car)
"""
import argparse
import curses
import math
import socket
import struct
import time

CMD = struct.Struct("<2sBBIff")          # must match cmd_pkt_t in main.c
TM = struct.Struct("<2sBBHIii8fI6f")     # must match tm_pkt_t in main.c (78 bytes)
V_STEP, W_STEP = 0.05, 0.3
V_MAX, W_MAX = 0.35, 2.5
TICK0 = [0, 0]                           # 'o' sets this so the displayed ticks start from 0


def draw(scr, args, mode, v, w, raw, tm, age, rate, x, y, th, gh):
    lines = [f"Car {args.ip}:{args.port}        q = quit", ""]
    if tm is None:
        lines.append("waiting for the car...  (check: IP, same Wi-Fi, car powered on)")
    else:
        link = "OK" if age < 0.3 else f"LOST ({age:.1f} s ago)"
        state = "STOPPED (failsafe)" if tm[2] & 1 else "running"
        lines.append(f"link: {link}    telemetry {rate:.0f} Hz    car: {state}")
    lines.append("")
    if mode == 0:
        lines.append(f"command: VELOCITY   v = {v:+.2f} m/s    w = {w:+.2f} rad/s")
    else:
        lines.append(f"command: RAW PWM    left = {raw[0]:.0f} %    right = {raw[1]:.0f} %")
    if tm is not None:
        lines += ["",
                  f"              {'LEFT':>10} {'RIGHT':>10}",
                  f"ticks         {tm[5] - TICK0[0]:>10d} {tm[6] - TICK0[1]:>10d}   (since 'o')",
                  f"target  m/s   {tm[9]:>10.3f} {tm[10]:>10.3f}",
                  f"speed   m/s   {tm[7]:>10.3f} {tm[8]:>10.3f}",
                  f"PWM     %     {tm[11]:>10.1f} {tm[12]:>10.1f}",
                  "",
                  f"odometry  x = {x:+.3f} m   y = {y:+.3f} m   heading = {math.degrees(th):+.1f} deg",
                  f"car params: {tm[13]:.0f} ticks/m, wheel base {tm[14] * 1000:.0f} mm",
                  ""]
        if tm[2] & 2:
            g = 9.80665
            lines += [f"IMU (car frame: x = front, y = left, z = up)",
                      f"accel  g      x = {tm[16] / g:+.2f}   y = {tm[17] / g:+.2f}   z = {tm[18] / g:+.2f}",
                      f"gyro   deg/s  x = {math.degrees(tm[19]):+6.1f}   y = {math.degrees(tm[20]):+6.1f}"
                      f"   z = {math.degrees(tm[21]):+6.1f}",
                      f"heading from gyro = {math.degrees(gh):+.1f} deg   (compare with odometry heading)"]
        else:
            lines += ["IMU: not found (check wiring, then restart the car)"]
        lines += ["LiDAR: " + ("data OK" if tm[2] & 4 else "NO DATA (5V power? Tx -> GPIO18? PWM pin -> GND?)")]
    lines += ["", "w/s speed  a/d turn  space stop  o reset odom + ticks",
              "1 left raw 30%  2 right raw 30%  3 both raw 30%  4 both raw 80%  0 normal",
              "+ / -  both raw PWM up / down 1 %  (find the PWM where the car starts / stops moving)"]
    scr.erase()
    for i, line in enumerate(lines):
        try:
            scr.addstr(i, 0, line)
        except curses.error:
            pass
    scr.refresh()


def run(scr, args):
    curses.curs_set(0)
    scr.nodelay(True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.local_port))
    sock.setblocking(False)
    car = (args.ip, args.port)
    v = w = 0.0
    mode, raw = 0, (0.0, 0.0)
    seq = 0
    t_send = t_draw = 0.0
    tm, t_tm = None, 0.0
    rx_count, rx_rate, t_rate = 0, 0.0, time.time()
    x = y = th = 0.0
    gh, prev_t = 0.0, None                       # heading integrated from the gyro
    prev = None

    def send(m, a, b):
        nonlocal seq
        seq += 1
        try:
            sock.sendto(CMD.pack(b"CM", m, 0, seq & 0xFFFFFFFF, a, b), car)
        except OSError:
            pass

    while True:
        k = scr.getch()
        c = chr(k) if 0 <= k < 256 else ""
        if c == "q":
            for _ in range(5):
                send(0, 0.0, 0.0)
                time.sleep(0.02)
            return
        elif c == "w": mode = 0; v = min(V_MAX, v + V_STEP)
        elif c == "s": mode = 0; v = max(-V_MAX, v - V_STEP)
        elif c == "a": mode = 0; w = min(W_MAX, w + W_STEP)
        elif c == "d": mode = 0; w = max(-W_MAX, w - W_STEP)
        elif c in (" ", "0"): mode = 0; v = w = 0.0
        elif c == "1": mode, raw = 1, (30.0, 0.0)
        elif c == "2": mode, raw = 1, (0.0, 30.0)
        elif c == "3": mode, raw = 1, (30.0, 30.0)
        elif c == "4": mode, raw = 1, (80.0, 80.0)
        elif c in "+=-" and c:                    # fine raw PWM for both wheels (find MIN_PWM)
            lvl = raw[0] if mode == 1 and raw[0] == raw[1] else 0.0
            lvl = min(100.0, lvl + 1.0) if c in "+=" else max(0.0, lvl - 1.0)
            mode, raw = 1, (lvl, lvl)
        elif c == "o":
            x = y = th = gh = 0.0
            if tm is not None:
                TICK0[:] = [tm[5], tm[6]]

        now = time.time()
        if now - t_send >= 0.05:                 # 20 Hz keep-alive (the car stops after 0.5 s without it)
            t_send = now
            send(mode, *(raw if mode == 1 else (v, w)))

        while True:                               # read all telemetry that arrived
            try:
                data, _ = sock.recvfrom(4096)
            except BlockingIOError:
                break
            if len(data) != TM.size or data[:2] != b"TM":
                continue
            tm, t_tm = TM.unpack(data), now
            rx_count += 1
            tl, tr, tpm, base = tm[5], tm[6], tm[13], tm[14]
            if prev is not None and tpm > 0 and base > 0:
                dl, dr = (tl - prev[0]) / tpm, (tr - prev[1]) / tpm
                ds, dth = (dl + dr) / 2.0, (dr - dl) / base
                x += ds * math.cos(th + dth / 2.0)
                y += ds * math.sin(th + dth / 2.0)
                th += dth
            prev = (tl, tr)
            if prev_t is not None and tm[2] & 2:
                dt = ((tm[4] - prev_t) & 0xFFFFFFFF) / 1000.0
                if 0 < dt < 0.5:
                    gh += tm[21] * dt
            prev_t = tm[4]

        if now - t_rate >= 1.0:
            rx_rate, rx_count, t_rate = rx_count / (now - t_rate), 0, now
        if now - t_draw >= 0.1:
            t_draw = now
            draw(scr, args, mode, v, w, raw, tm, (now - t_tm) if tm else None, rx_rate, x, y, th, gh)
        time.sleep(0.005)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="drive the car over UDP (step 1 test)")
    ap.add_argument("ip", help="car IP address (printed on the ESP32 serial monitor)")
    ap.add_argument("--port", type=int, default=9000, help="car UDP port")
    ap.add_argument("--local-port", type=int, default=9001, help="UDP port on this PC")
    curses.wrapper(run, ap.parse_args())
