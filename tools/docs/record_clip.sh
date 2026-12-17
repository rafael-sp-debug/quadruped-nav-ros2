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
#   WORLD=corridor ROUTE=end_to_end bash .../record_clip.sh uncertainty
#     (walk view with truth / odometry / estimate and the ArUco overlay; the filter runs on odometry + ArUco only;
#      raw files /data/rec/uncertainty_<robot>_<world>_{left,right}.mp4)
#   WORLD=corridor ROUTE=end_to_end bash .../record_clip.sh people
#     (walk view with scripted pedestrians, the tracker and the person detector; raw files people_<robot>_<world>_*.mp4,
#      _camera.mp4 is the front camera with the recognised people)
#   WORLD=hall ROUTE=back_and_forth bash .../record_clip.sh people
#     (the same among people who do not step aside: shows the prediction)
#
# Raw recordings land in /data/rec (mapping_raw.mp4, nav_left.mp4 + nav_right.mp4, stills/); tools/docs/make_media.sh
# turns them into the files in docs/media. Environment knobs: DUR (seconds of recording for navigation, default 110),
# ROBOT (default a2), WORLD (default office), ROUTE (walk mode, default patrol), SPEED (mapping tour speed, default 0.8).
set -uo pipefail
MODE=${1:?usage: record_clip.sh mapping|mapside|navigation|walk|uncertainty|people}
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

# grab_rviz <out.mp4>: record the virtual screen; <out.mp4>.t0 gets the wall-clock time of its first frame (x11grab
# stamps frames with it). record_chase.py writes the same for its file, and make_media.sh lines the two up with them.
grab_rviz() {
  rm -f "$1.t0"
  ffmpeg -y -nostats -loglevel info -f x11grab -draw_mouse 0 -framerate 30 -video_size $SIZE -i :99.0 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p "$1" < /dev/null 2> "$1.log" &
  FF=$!; PIDS+=($FF)
  for _ in $(seq 50); do sed -n 's/.*start: \([0-9.]*\).*/\1/p' "$1.log" | head -1 > "$1.t0"; [ -s "$1.t0" ] && return; sleep 0.2; done
  echo "no start time for $1" >&2; exit 1
}
# wait_chase <out.mp4>: until the chase camera has written its first frame (it compiles a helper first)
wait_chase() { for _ in $(seq 120); do [ -s "$1.t0" ] && return; sleep 0.5; done; echo "chase camera never started" >&2; exit 1; }

export DISPLAY=:99
case "$MODE" in mapping) SIZE=1280x720;; walk|mapside|uncertainty|people) SIZE=988x810;; *) SIZE=960x720;; esac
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
  rm -f "$RAW/${NAME}_left.mp4.t0"
  python3 record_chase.py --out "$RAW/${NAME}_left.mp4" --world "$WORLD" ${CHASE_ARGS:-} > "$RAW/chase_$NAME.log" 2>&1 &
  TC=$!; PIDS+=($TC)
  wait_chase "$RAW/${NAME}_left.mp4"
  grab_rviz "$RAW/${NAME}_right.mp4"
  sleep 1
  timeout -s KILL 1000 ros2 run qnav_bringup scenario_runner --world "$WORLD" --out "$RAW/map_$WORLD" --speed "${SPEED:-0.6}" --turn 0.6 > "$RAW/scenario_$NAME.log" 2>&1
  echo "scenario exit $?"
  sleep 3
  kill -INT $FF; kill -INT $TC; wait $FF $TC
  cat "$RAW/chase_$NAME.log"; tail -5 "$RAW/scenario_$NAME.log"
elif [ "$MODE" = walk ] || [ "$MODE" = uncertainty ] || [ "$MODE" = people ]; then
  NAME=${ROBOT}_${WORLD}; VIEW=video_$MODE.rviz; EXTRA=()
  case "$MODE" in
    uncertainty) NAME=uncertainty_$NAME; EXTRA=(truth_viz:=true);;
    people) NAME=people_$NAME; EXTRA=(people:=true tracking:=true truth_viz:=false);;
  esac
  if [ "$MODE" != walk ]; then
    # exact floor plan, markers surveyed on it and the start pose of the benchmark: a SLAM map is slightly rotated
    # against the simulated world, which would show up as a localisation error that is not one
    MAPS=$REPO/src/qnav_sim/maps
    cp "$MAPS/${WORLD}_landmarks_survey.yaml" "$RAW/${WORLD}_landmarks.yaml"
    case "$WORLD" in corridor) X0=-16.5;; office) X0=-8;; hall) X0=-9;; *) X0=${X0:?set the start x of this world};; esac
    EXTRA+=("map:=$MAPS/${WORLD}_plan.yaml" "landmarks:=$RAW/${WORLD}_landmarks.yaml" "x:=$X0")
  fi
  bg timeout -s KILL 900 ros2 launch qnav_bringup navigation.launch.py robot:=$ROBOT world:=$WORLD rviz:=false walk:=true "${EXTRA[@]}"
  sleep 28
  bg python3 record_overlay.py
  LIBGL_ALWAYS_SOFTWARE=1 __GLX_VENDOR_LIBRARY_NAME=mesa bg timeout -s KILL 900 ros2 run rviz2 rviz2 -d "$RVIZ_DIR/$VIEW" --ros-args -p use_sim_time:=true
  sleep 12
  # CHASE_ARGS: camera placement (narrow corridors and tall shelves need it straight behind and higher)
  rm -f "$RAW/${NAME}_left.mp4.t0"
  python3 record_chase.py --out "$RAW/${NAME}_left.mp4" --world "$WORLD" ${CHASE_ARGS:-} > "$RAW/chase_$NAME.log" 2>&1 &
  TC=$!; PIDS+=($TC)
  wait_chase "$RAW/${NAME}_left.mp4"
  grab_rviz "$RAW/${NAME}_right.mp4"
  sleep 1
  # without the LiDAR localiser the effect of each marker is visible; it stays on until here to settle the start pose
  [ "$MODE" = uncertainty ] && bg python3 record_hud.py "$RAW/$NAME.hud.csv"
  TP=
  if [ "$MODE" = people ]; then
    rm -f "$RAW/${NAME}_camera.mp4.t0"
    python3 record_camera.py "$RAW/${NAME}_camera.mp4" > "$RAW/camera_$NAME.log" 2>&1 &
    TP=$!; PIDS+=($TP)
  fi
  [ "$MODE" = uncertainty ] && timeout 20 ros2 param set /pose_fusion use_amcl false
  timeout 30 ros2 service call /route_manager/start qnav_interfaces/srv/StartRoute "{name: $ROUTE, loop: false}"
  sleep "${DUR:-75}"
  kill -INT $FF; kill -INT $TC $TP; wait $FF $TC $TP
  cat "$RAW/chase_$NAME.log"; [ -n "$TP" ] && cat "$RAW/camera_$NAME.log"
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
