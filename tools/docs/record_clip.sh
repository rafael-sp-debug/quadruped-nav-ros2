#!/usr/bin/env bash
# Record one README clip inside the simulation image (RViz under Xvfb + ffmpeg x11grab, overhead Gazebo camera).
#
#   export QNAV_DATA=.data_005 ROS_DOMAIN_ID=15 IGN_PARTITION=c005
#   TTY=" " docker/run.sh "bash /ws/src/repo/tools/docs/record_clip.sh mapping"
#   TTY=" " docker/run.sh "bash /ws/src/repo/tools/docs/record_clip.sh navigation"
#   ROBOT=go2 WORLD=office ROUTE=patrol TTY=" " docker/run.sh "bash /ws/src/repo/tools/docs/record_clip.sh walk"
#     (walk: legs animated, low chase camera + follow view; raw files /data/rec/<robot>_<world>_{left,right}.mp4)
#   ROBOT=a2 WORLD=office TTY=" " docker/run.sh "bash /ws/src/repo/tools/docs/record_clip.sh mapside"
#     (mapside: SLAM run with walking legs, Gazebo chase camera + top-down RViz map growing;
#      raw files /data/rec/map_<robot>_<world>_{left,right}.mp4)
#
# Raw recordings land in /data/rec (mapping_raw.mp4, nav_left.mp4 + nav_right.mp4, stills/); tools/docs/make_media.sh
# turns them into the files in docs/media. Environment knobs: DUR (seconds of recording for navigation, default 110),
# ROBOT (default a2), WORLD (default office), ROUTE (walk mode, default patrol), SPEED (mapping tour speed, default 0.8).
set -uo pipefail
MODE=${1:?usage: record_clip.sh mapping|mapside|navigation|walk}
WORLD=${WORLD:-office}
ROUTE=${ROUTE:-patrol}
ROBOT=${ROBOT:-a2}
REPO=/ws/src/repo
RAW=/data/rec
RVIZ_DIR=$REPO/src/qnav_bringup/rviz
mkdir -p "$RAW"
cd "$REPO/tools/docs"
PIDS=()
cleanup() {
  for p in "${PIDS[@]}"; do kill -INT "$p" 2>/dev/null; done
  sleep 4
  for p in "${PIDS[@]}"; do kill -9 "$p" 2>/dev/null; done
  pkill -9 -f "ign gazebo" 2>/dev/null
  pkill -9 -f "ros2|rviz2|Xvfb|parameter_bridge" 2>/dev/null
}
trap cleanup EXIT
bg() { "$@" < /dev/null > "$RAW/$(basename "$1")_$$_${#PIDS[@]}.log" 2>&1 & PIDS+=($!); }

export DISPLAY=:99
case "$MODE" in mapping) SIZE=1280x720;; walk|mapside) SIZE=988x810;; *) SIZE=960x720;; esac
bg Xvfb :99 -nocursor -screen 0 ${SIZE}x24
sleep 2

if [ "$MODE" = mapping ]; then
  rm -rf "$RAW/map"; mkdir -p "$RAW/map"
  bg timeout -s KILL 900 ros2 launch qnav_bringup mapping.launch.py robot:=$ROBOT world:=office rviz:=false landmarks:=$RAW/map/office_landmarks.yaml
  sleep 25
  bg python3 record_overlay.py
  # software GL: Xvfb has no GPU context
  LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa bg timeout -s KILL 900 ros2 run rviz2 rviz2 -d "$RVIZ_DIR/video_mapping.rviz" --ros-args -p use_sim_time:=true
  sleep 12
  ffmpeg -y -loglevel error -f x11grab -draw_mouse 0 -framerate 30 -video_size $SIZE -i :99.0 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p "$RAW/mapping_raw.mp4" < /dev/null &
  FF=$!; PIDS+=($FF)
  timeout -s KILL 800 ros2 run qnav_bringup scenario_runner --world office --out "$RAW/map" --no-save --speed "${SPEED:-0.8}" --turn 0.8 > "$RAW/scenario.log" 2>&1
  echo "scenario exit $?"
  sleep 3
  kill -INT $FF; wait $FF
elif [ "$MODE" = mapside ]; then
  NAME=map_${ROBOT}_${WORLD}
  rm -rf "$RAW/map_$WORLD"; mkdir -p "$RAW/map_$WORLD"
  bg timeout -s KILL 1200 ros2 launch qnav_bringup mapping.launch.py robot:=$ROBOT world:=$WORLD rviz:=false walk:=true landmarks:=$RAW/map_$WORLD/${WORLD}_landmarks.yaml
  sleep 25
  bg python3 record_overlay.py
  LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa bg timeout -s KILL 1200 ros2 run rviz2 rviz2 -d "$RVIZ_DIR/video_mapping_side.rviz" --ros-args -p use_sim_time:=true
  sleep 12
  python3 record_chase.py --out "$RAW/${NAME}_left.mp4" --world "$WORLD" ${CHASE_ARGS:-} > "$RAW/chase_$NAME.log" 2>&1 &
  TC=$!; PIDS+=($TC)
  sleep 6
  ffmpeg -y -loglevel error -f x11grab -draw_mouse 0 -framerate 30 -video_size $SIZE -i :99.0 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p "$RAW/${NAME}_right.mp4" < /dev/null &
  FF=$!; PIDS+=($FF)
  sleep 1
  timeout -s KILL 1000 ros2 run qnav_bringup scenario_runner --world "$WORLD" --out "$RAW/map_$WORLD" --speed "${SPEED:-0.6}" --turn 0.6 > "$RAW/scenario_$NAME.log" 2>&1
  echo "scenario exit $?"
  sleep 3
  kill -INT $FF; kill -INT $TC; wait $FF $TC
  cat "$RAW/chase_$NAME.log"; tail -5 "$RAW/scenario_$NAME.log"
elif [ "$MODE" = walk ]; then
  NAME=${ROBOT}_${WORLD}
  bg timeout -s KILL 900 ros2 launch qnav_bringup navigation.launch.py robot:=$ROBOT world:=$WORLD rviz:=false walk:=true
  sleep 28
  bg python3 record_overlay.py
  LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa bg timeout -s KILL 900 ros2 run rviz2 rviz2 -d "$RVIZ_DIR/video_walk.rviz" --ros-args -p use_sim_time:=true
  sleep 12
  # CHASE_ARGS: camera placement (narrow corridors and tall shelves need it straight behind and higher)
  python3 record_chase.py --out "$RAW/${NAME}_left.mp4" --world "$WORLD" ${CHASE_ARGS:-} > "$RAW/chase_$NAME.log" 2>&1 &
  TC=$!; PIDS+=($TC)
  sleep 6
  ffmpeg -y -loglevel error -f x11grab -draw_mouse 0 -framerate 30 -video_size $SIZE -i :99.0 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p "$RAW/${NAME}_right.mp4" < /dev/null &
  FF=$!; PIDS+=($FF)
  sleep 1
  timeout 30 ros2 service call /route_manager/start qnav_interfaces/srv/StartRoute "{name: $ROUTE, loop: false}"
  sleep "${DUR:-75}"
  kill -INT $FF; kill -INT $TC; wait $FF $TC
  cat "$RAW/chase_$NAME.log"
else
  bg timeout -s KILL 900 ros2 launch qnav_bringup navigation.launch.py robot:=$ROBOT world:=office rviz:=false
  sleep 3
  bg python3 spawn_camera.py office
  sleep 25
  bg python3 record_overlay.py
  LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa bg timeout -s KILL 900 ros2 run rviz2 rviz2 -d "$RVIZ_DIR/video_navigation.rviz" --ros-args -p use_sim_time:=true
  sleep 12
  rm -rf "$RAW/stills"
  python3 record_topcam.py --out "$RAW/nav_left.mp4" --stills "$RAW/stills" --label "Gazebo: overhead camera following the robot" > "$RAW/topcam.log" 2>&1 &
  TC=$!; PIDS+=($TC)
  ffmpeg -y -loglevel error -f x11grab -draw_mouse 0 -framerate 30 -video_size $SIZE -i :99.0 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p "$RAW/nav_right.mp4" < /dev/null &
  FF=$!; PIDS+=($FF)
  sleep 2
  timeout 30 ros2 service call /route_manager/start qnav_interfaces/srv/StartRoute "{name: patrol, loop: false}"
  sleep "${DUR:-110}"
  kill -INT $FF; kill -INT $TC; wait $FF $TC
  cat "$RAW/topcam.log"
fi
