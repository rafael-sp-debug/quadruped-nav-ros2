#!/usr/bin/env bash
# Turn the raw recordings of record_clip.sh (in /data/rec) into the files in docs/media. Runs inside the image (ffmpeg).
#
#   TTY=" " docker/run.sh "bash /ws/src/repo/tools/docs/make_media.sh"
#
# Knobs: MAP_SPEED (mapping speed-up, default 4), NAV_SPEED (default 2), NAV_SECONDS (recorded seconds used, default 90),
# NAV_SKIP (seconds skipped at the start), ARUCO (name of the still in /data/rec/stills to publish as aruco_view.png),
# RVIZ_STILL (second of nav_right.mp4 for rviz_navigation.png).
#
# Walking clips (record_clip.sh walk):   make_media.sh walk <robot> <world> "<title>" [speed] [seconds] [left_skip]
#   -> docs/media/<robot>_<world>.mp4, Gazebo chase view left, RViz follow view right, "<title>" and speed as overlay.
set -euo pipefail
RAW=/data/rec
OUT=/ws/src/repo/docs/media
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
MAP_SPEED=${MAP_SPEED:-4}; NAV_SPEED=${NAV_SPEED:-2}; NAV_SECONDS=${NAV_SECONDS:-90}; NAV_SKIP=${NAV_SKIP:-0}
mkdir -p "$OUT"
# RViz window chrome (walk clips: the window is 988x810 so that the cropped panel is exactly 960x720) (menu + toolbar on top, status bar below, dock handles at the sides) is cropped away
CROP="crop=iw-28:ih-90:14:62"
tag() { echo "drawtext=fontfile=$FONT:text='$1':x=$2:y=$3:fontsize=${4:-22}:fontcolor=white:box=1:boxcolor=0x14181eC0:boxborderw=8"; }

if [ "${1:-}" = walk ]; then
  ROBOT_=$2; WORLD_=$3; TITLE=$4; SPD=${5:-2}; SECS=${6:-72}; LSKIP=${7:-6}
  N=${ROBOT_}_${WORLD_}
  ffmpeg -y -loglevel error -ss "$LSKIP" -t "$SECS" -i "$RAW/${N}_left.mp4" -ss 0 -t "$SECS" -i "$RAW/${N}_right.mp4" -filter_complex \
    "[0:v]setpts=PTS/$SPD,fps=30,scale=640:480,$(tag "$TITLE - ${SPD}x speed" 8 8 16)[l];[1:v]crop=960:720:14:62,setpts=PTS/$SPD,fps=30,scale=640:480,$(tag "RViz - robot model, costmaps, plans, route graph, landmarks" 8 8 14)[r];[l][r]hstack=inputs=2[v]" \
    -map "[v]" -c:v libx264 -preset slow -crf 27 -pix_fmt yuv420p -movflags +faststart -an "$OUT/$N.mp4"
  ls -la "$OUT/$N.mp4"
  exit 0
fi

# Mapping clip (record_clip.sh mapside):   make_media.sh mapside <robot> <world> [speed] [left_skip]
#   -> docs/media/mapping_<world>.mp4 (Gazebo chase view left, RViz map being built right) + mapping_<world>.gif
if [ "${1:-}" = mapside ]; then
  ROBOT_=$2; WORLD_=$3; SPD=${4:-4}; LSKIP=${5:-6}
  N=map_${ROBOT_}_${WORLD_}
  ffmpeg -y -loglevel error -ss "$LSKIP" -i "$RAW/${N}_left.mp4" -i "$RAW/${N}_right.mp4" -filter_complex \
    "[0:v]setpts=PTS/$SPD,fps=30,scale=640:480,$(tag "Gazebo - ${ROBOT_^^} walking the mapping tour (${SPD}x speed)" 8 8 16)[l];[1:v]crop=960:720:14:62,setpts=PTS/$SPD,fps=30,scale=640:480,$(tag "RViz - map being built by slam_toolbox, scan in red" 8 8 14),$(tag "Dots - ArUco landmarks as they are mapped" 8 40 13)[r];[l][r]hstack=inputs=2:shortest=1[v]" \
    -map "[v]" -c:v libx264 -preset slow -crf 27 -pix_fmt yuv420p -movflags +faststart -an "$OUT/mapping_${WORLD_}.mp4"
  # README animation: the same two views at GIF_SPEED (default 12x), 8 fps, 64 colours
  GS=${GIF_SPEED:-12}
  ffmpeg -y -loglevel error -ss "$LSKIP" -i "$RAW/${N}_left.mp4" -i "$RAW/${N}_right.mp4" -filter_complex \
    "[0:v]setpts=PTS/$GS,fps=8,scale=400:300,$(tag "Gazebo - ${ROBOT_^^} walking (${GS}x)" 6 6 12)[l];[1:v]crop=960:720:14:62,setpts=PTS/$GS,fps=8,scale=400:300,$(tag "RViz - map being built" 6 6 12)[r];[l][r]hstack=inputs=2:shortest=1,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" \
    "$OUT/mapping_${WORLD_}.gif"
  ls -la "$OUT/mapping_${WORLD_}.mp4" "$OUT/mapping_${WORLD_}.gif"
  exit 0
fi

if [ -f "$RAW/mapping_raw.mp4" ]; then
  ffmpeg -y -loglevel error -i "$RAW/mapping_raw.mp4" -vf "$CROP,setpts=PTS/$MAP_SPEED,fps=20,$(tag "RViz - map, laser scan (red) and landmarks while the robot explores (${MAP_SPEED}x speed)" 12 12),$(tag "Landmark dot colour = position uncertainty (green precise, amber fair, red poor); ellipse = 2-sigma, drawn 10x larger" 12 56 17)" \
    -c:v libx264 -preset slow -crf 24 -pix_fmt yuv420p -movflags +faststart -an "$OUT/mapping_office.mp4"
fi

if [ -f "$RAW/nav_right.mp4" ]; then
  ffmpeg -y -loglevel error -ss "$NAV_SKIP" -t "$NAV_SECONDS" -i "$RAW/nav_left.mp4" -ss "$NAV_SKIP" -t "$NAV_SECONDS" -i "$RAW/nav_right.mp4" -filter_complex \
    "[0:v]setpts=PTS/$NAV_SPEED,fps=20[l];[1:v]$CROP,scale=-2:720,setpts=PTS/$NAV_SPEED,fps=20,$(tag "RViz - map, costmaps, plans, routes, fused pose (${NAV_SPEED}x speed)" 12 12),$(tag "Dot - landmark, coloured by uncertainty. Green - fused pose. Blue / yellow line - global / local plan" 12 56 15)[r];[l][r]hstack=inputs=2[v]" \
    -map "[v]" -c:v libx264 -preset slow -crf 24 -pix_fmt yuv420p -movflags +faststart -an "$OUT/navigation_office.mp4"
  # README top animation: a 12 s cut of the navigation clip
  ffmpeg -y -loglevel error -ss "${GIF_START:-8}" -t 12 -i "$OUT/navigation_office.mp4" \
    -vf "fps=12,scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" "$OUT/demo.gif"
  ffmpeg -y -loglevel error -ss "${RVIZ_STILL:-60}" -i "$RAW/nav_right.mp4" -frames:v 1 -vf "$CROP" "$OUT/rviz_navigation.png"
fi
if [ -n "${ARUCO:-}" ]; then cp "$RAW/stills/$ARUCO" "$OUT/aruco_view.png"; fi
ls -la "$OUT"
