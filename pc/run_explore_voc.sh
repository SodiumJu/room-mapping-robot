#!/bin/bash
# run_explore_voc.sh - one command for: bridge + SLAM (via the EC2 relay) -> explore the rooms -> VOC step
#
#   bash run_explore_voc.sh            explore, then voc_survey.py   (drives to grid points and measures each one)
#   bash run_explore_voc.sh during     voc_logger.py records WHILE exploring (VOC along the route), no survey
#   bash run_explore_voc.sh logger     explore, then voc_logger.py   (records at the spot where the car stopped)
#
# Ctrl-C stops the current step (explore saves its map, the VOC tools save their files) and the script goes on to
# the next step; after the last step the launch (bridge, SLAM, rviz) is closed automatically.
# Before: relay running on EC2, car switched on >= 2 min (SGP40 warm-up), no other launch / explore running.
MODE=${1:-survey}
set -m                              # job control: every step gets its own process group, so Ctrl-C reaches only
                                    # the step in the foreground and background steps can be stopped cleanly
cd "$(dirname "$0")" || exit 1
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}
export ROS_AUTOMATIC_DISCOVERY_RANGE=${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}

LOG=/tmp/run_explore_voc_launch.log
LPID=""
cleanup() {
    if [ -n "$LPID" ] && kill -0 "$LPID" 2>/dev/null; then
        echo ">>> closing the launch (bridge, SLAM, rviz)"
        kill -INT -- "-$LPID" 2>/dev/null
        for _ in $(seq 20); do kill -0 "$LPID" 2>/dev/null || break; sleep 0.5; done
        kill -TERM -- "-$LPID" 2>/dev/null
    fi
}
trap cleanup EXIT
trap 'echo' INT                     # Ctrl-C only stops the running step, not this script

# 1) launch in the background (its own process group: Ctrl-C in this window does not kill it)
echo ">>> starting the launch (log: $LOG)"
ros2 launch ./mapping.launch.py robot_ip:=13.184.49.93 robot_port:=9002 cmd_timeout:=0.5 > "$LOG" 2>&1 &
LPID=$!

# 2) wait until the bridge gets data from the car (via the relay)
echo -n ">>> waiting for the car"
OK=0
for _ in $(seq 40); do
    sleep 1; echo -n "."
    if grep -qE "car_bridge\]: car [1-9][0-9]* Hz" "$LOG"; then OK=1; break; fi
done
echo
if [ $OK -ne 1 ]; then
    echo "!!! no data from the car after 40 s. Check: relay on EC2 (tail -n 5 ~/relay/relay.log shows 'car is at'),"
    echo "    car switched on and on Wi-Fi. Last bridge lines:"
    grep car_bridge "$LOG" | tail -n 3
    exit 1
fi
grep -E "car_bridge\]: car [1-9]" "$LOG" | tail -n 1 | sed -E 's/.*car_bridge\]: /    bridge: /'
grep -q "IMU readings failing" "$LOG" && echo "!!! WARNING: IMU readings failing - check the I2C wires before exploring"
sleep 3                             # let SLAM get its first scans

# 3) explore (+ VOC)
if [ "$MODE" = "during" ]; then
    echo ">>> VOC logger started (records while exploring)"
    python3 voc_logger.py &
    VPID=$!
fi
echo ">>> exploring (Ctrl-C to stop early; the map is saved either way)"
# explore_frontier keeps running after DONE (it only saves the map), so a watcher stops it once the map is saved
ELOG=/tmp/run_explore_voc_explore.log
: > "$ELOG"
python3 -u explore_frontier.py --ros-args -p return_home:=false > >(tee "$ELOG") 2>&1 &
EPID=$!
( tail -n +1 -F "$ELOG" 2>/dev/null | grep -m1 -q "map saved in" && sleep 1 && kill -INT "$EPID" 2>/dev/null ) &
WPID=$!
trap 'kill -INT "$EPID" 2>/dev/null' INT          # Ctrl-C now goes to explore
while kill -0 "$EPID" 2>/dev/null; do wait "$EPID"; done
trap 'echo' INT
kill "$WPID" 2>/dev/null; pkill -P "$WPID" 2>/dev/null

case "$MODE" in
    during)
        echo ">>> exploring finished -> stopping the VOC logger and drawing the VOC map"
        kill -INT "$VPID" 2>/dev/null; wait "$VPID" ;;
    logger)
        echo ">>> VOC logger (the car stands still now; Ctrl-C to stop and save)"
        python3 voc_logger.py ;;
    *)
        echo ">>> VOC survey: driving to the grid points (Ctrl-C to stop early)"
        python3 voc_survey.py --ros-args -p use_bump:=false ;;
esac
echo ">>> all done"
