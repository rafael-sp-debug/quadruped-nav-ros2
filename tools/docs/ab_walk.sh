#!/usr/bin/env bash
# A/B check of the leg animator: does walk:=true change navigation?  Runs the stack for SIM seconds of simulated
# time on one route and prints waypoint progress, controller aborts and the real-time factor.
#
#   TTY=" " docker/run.sh "bash /ws/src/repo/tools/docs/ab_walk.sh go2 office patrol false"
#
# args: robot world route walk [sim_seconds=150]. Logs: /data/ab/<robot>_<world>_walk-<walk>.log
set -uo pipefail
ROBOT=$1; WORLD=$2; ROUTE=$3; WALK=$4; SIM=${5:-150}
LOG=/data/ab/${ROBOT}_${WORLD}_walk-$WALK.log
mkdir -p /data/ab
cd /ws/src/repo/tools/docs
timeout -s KILL 700 ros2 launch qnav_bringup navigation.launch.py robot:=$ROBOT world:=$WORLD rviz:=false walk:=$WALK < /dev/null > "$LOG" 2>&1 &
L=$!
trap 'kill -INT $L 2>/dev/null; sleep 4; kill -9 $L 2>/dev/null; pkill -9 -f "ign gazebo"; pkill -9 -f ros2' EXIT
sleep 45
timeout 30 ros2 service call /route_manager/start qnav_interfaces/srv/StartRoute "{name: $ROUTE, loop: false}" | tail -2
RTF=$(python3 clock_wait.py $SIM)
echo "== $ROBOT $WORLD route=$ROUTE walk=$WALK sim=${SIM}s: $RTF"
echo "legs started:   $(grep -c 'leg: waypoints' "$LOG")   (last: $(grep 'leg: waypoints' "$LOG" | tail -1 | sed 's/.*leg: //'))"
echo "goals reached:  $(grep -c 'Reached the goal' "$LOG")"
echo "no-progress aborts: $(grep -c 'Failed to make progress' "$LOG")"
echo "other failures: $(grep -ci 'failed\|aborted' "$LOG")"
