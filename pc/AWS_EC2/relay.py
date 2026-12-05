#!/usr/bin/env python3
"""
relay.py - runs on the cloud VM (EC2). Forwards UDP between the car and the home PC, so the car can be on
any Wi-Fi with internet. Both sides connect OUT to the VM, so no router setup is needed at either end.

    car  --UDP-->  VM:9001  --->  home PC (car_bridge)
    car  <------   VM:9001  <---  VM:9002 <--UDP--  home PC (car_bridge, robot_ip:=<VM IP> robot_port:=9002)

The VM learns each side's address from the packets it receives (NAT friendly).
Only "CM" (command) packets are taken from the PC side, only "TM"/"LD"/"VC" (VOC) from the car side.
--pc-ip limits who may send commands (your home public IP) - recommended.

Run:   python3 relay.py --pc-ip 24.162.242.143
Needs: security group inbound UDP 9001 (car) and UDP 9002 (PC).
"""
import argparse
import select
import socket
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--car-port", type=int, default=9001)
    ap.add_argument("--pc-port", type=int, default=9002)
    ap.add_argument("--pc-ip", default="", help="only accept commands from this IP (home public IP)")
    a = ap.parse_args()

    car_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    car_sock.bind(("0.0.0.0", a.car_port))
    pc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    pc_sock.bind(("0.0.0.0", a.pc_port))
    car_addr = pc_addr = None
    n_up = n_down = n_drop = 0
    t_print = time.time()
    print(f"relay: car -> UDP {a.car_port}, PC -> UDP {a.pc_port}, commands allowed from "
          f"{a.pc_ip or 'ANY IP (use --pc-ip!)'}", flush=True)

    while True:
        ready, _, _ = select.select([car_sock, pc_sock], [], [], 1.0)
        for s in ready:
            data, addr = s.recvfrom(4096)
            if s is car_sock:                                   # from the car: telemetry / LiDAR
                if data[:2] not in (b"TM", b"LD", b"VC"):
                    n_drop += 1
                    continue
                if addr != car_addr:
                    print(f"car is at {addr[0]}:{addr[1]}", flush=True)
                    car_addr = addr
                if pc_addr:
                    pc_sock.sendto(data, pc_addr)               # reply from port 9002 = what the PC talks to
                    n_up += 1
            else:                                               # from the PC: commands
                if data[:2] != b"CM" or (a.pc_ip and addr[0] != a.pc_ip):
                    n_drop += 1
                    continue
                if addr != pc_addr:
                    print(f"PC is at {addr[0]}:{addr[1]}", flush=True)
                    pc_addr = addr
                if car_addr:
                    car_sock.sendto(data, car_addr)             # from port 9001 = what the car talks to
                    n_down += 1
        now = time.time()
        if now - t_print >= 5.0:
            dt = now - t_print
            print(f"car->PC {n_up / dt:5.0f} pkt/s   PC->car {n_down / dt:4.0f} pkt/s   dropped {n_drop}   "
                  f"car={car_addr[0] if car_addr else '-'}  PC={pc_addr[0] if pc_addr else '-'}", flush=True)
            n_up = n_down = n_drop = 0
            t_print = now


if __name__ == "__main__":
    main()
