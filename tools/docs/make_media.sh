#!/usr/bin/env bash
# Turn the raw recordings of record_clip.sh (in /data/rec) into the files in docs/media. Runs inside the image (ffmpeg).
# Every clip has the same layout: title, speed and colour key on top (clip_frame.py), Gazebo left, RViz right.
#
#   TTY=" " docker/run.sh "bash /ws/src/repo/tools/docs/make_media.sh <mode> ..."
#
#   walk <robot> <world> "<title>" [speed] [seconds] [left_skip]     -> <robot>_<world>.mp4
#   uncertainty|people <robot> <world> [speed] [seconds] [left_skip] -> <mode>_<world>.mp4 + .gif (+ .png still)
#   mapside <robot> <world> [speed] [left_skip]                      -> mapping_<world>.mp4 + .gif
#   navigation [speed] [seconds] [left_skip]                         -> navigation_office.mp4 + rviz_navigation.png
#   demo                                                             -> demo.gif, a cut of go2_office.mp4
#
# left_skip: seconds dropped from the Gazebo recording to line it up with RViz; worked out from the recordings if omitted.
# GIF_START / GIF_SECONDS pick the GIF cut and STILL the still, in seconds of the finished clip.
# CLIP_FONTS: folder with Ubuntu-{R,M,B}.ttf (default: DejaVu Sans, which is in the image).
set -euo pipefail
RAW=/data/rec
OUT=/ws/src/repo/docs/media
TOOLS=$(cd "$(dirname "$0")" && pwd)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
export CLIP_FONTS=${CLIP_FONTS:-/data/fonts}
# the RViz window is 988x810 so that the view without menu, toolbar and docks is exactly 960x720
RVIZ_CROP="crop=960:720:14:62"
mkdir -p "$OUT"

# left_skip <name>: seconds to drop from the Gazebo recording so that both halves show the same instant; negative: to
# drop from the RViz recording instead. From the recorded start times, or, for recordings without them, from the two
# lengths (both recordings are stopped together; good to about 0.15 s).
left_skip() {
  local l=$RAW/$1_left.mp4 r=$RAW/$1_right.mp4
  if [ -s "$l.t0" ] && [ -s "$r.t0" ]; then awk 'NR==FNR{l=$1;next}{printf "%.3f", $1-l}' "$l.t0" "$r.t0"
  else
    { ffprobe -v error -show_entries format=duration -of csv=p=0 "$l"; ffprobe -v error -show_entries format=duration -of csv=p=0 "$r"; } |
      awk 'NR==1{l=$1} NR==2{printf "%.3f", l-$1}'
  fi
}
# set_skips <left_skip>: LS / RS = seconds dropped from the left / right recording
set_skips() { LS=$(awk -v d="$1" 'BEGIN{print (d>0)?d:0}'); RS=$(awk -v d="$1" 'BEGIN{print (d<0)?-d:0}'); echo "skip: Gazebo $LS s, RViz $RS s"; }

# compose <kind> <title> <speed> <seconds> <left.mp4> <right.mp4> <out.mp4>: both views under the header.
# SPLIT / LEFT_VF / RIGHT_VF change the views, HUD=<csv> adds the card with live numbers, CAMERA=<mp4> the front camera
# as an inset in the RViz view.
compose() {
  local split=${SPLIT:-720} hud=() frame=$TMP/frame.png h
  if [ -n "${HUD:-}" ]; then
    hud=(--hud "$HUD" --start "$(awk -v t="$(cat "$6.t0")" -v s="$RS" 'BEGIN{printf "%.3f", t+s}')")
  fi
  local more=() skip
  if [ -n "${CAMERA:-}" ]; then
    hud+=(--camera)
    skip=$(awk -v a="$(cat "$6.t0")" -v s="$RS" -v c="$(cat "$CAMERA.t0")" 'BEGIN{printf "%.3f", a+s-c}')
    more=(-ss "$skip" -t "$4" -i "$CAMERA")
  fi
  h=$(python3 "$TOOLS/clip_frame.py" "$1" "$frame" --title "$2" --speed "$3" --split "$split" "${hud[@]}")
  local graph="[0:v]${LEFT_VF:-null},setpts=PTS/$3,fps=30,scale=$split:540[l];[1:v]${RIGHT_VF:-$RVIZ_CROP},setpts=PTS/$3,fps=30,scale=$((1440 - split)):540[r];[l][r]hstack=inputs=2:shortest=1,pad=1440:$((540 + h)):0:$h[v];"
  if [ -n "${CAMERA:-}" ]; then
    # 352x220, bottom left of the RViz view: same place as the frame drawn by clip_frame.py
    graph+="[2:v]setpts=PTS/$3,fps=30,scale=352:220[c];[v][c]overlay=$((split + 14)):$((h + 540 - 14 - 220)):eof_action=repeat[w];[w][3:v]overlay=0:0"
  else graph+="[v][2:v]overlay=0:0"; fi
  if [ -n "${HUD:-}" ]; then graph+=",ass=$frame.ass"; [ -d "$CLIP_FONTS" ] && graph+=":fontsdir=$CLIP_FONTS"; fi
  ffmpeg -y -loglevel error -ss "$LS" -t "$4" -i "$5" -ss "$RS" -t "$4" -i "$6" "${more[@]}" -i "$frame" -filter_complex "$graph[o]" \
    -map "[o]" -c:v libx264 -preset slow -crf 25 -pix_fmt yuv420p -movflags +faststart -an "$7"
  ls -la "$7"
}
# gif <in.mp4> <out.gif> <start> <seconds> <width> <fps>
gif() {
  ffmpeg -y -loglevel error -ss "$3" -t "$4" -i "$1" -vf "fps=$6,scale=$5:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" "$2"
  ls -la "$2"
}

case "${1:?usage: make_media.sh walk|uncertainty|people|mapside|navigation|demo ...}" in
walk)
  N=$2_$3; set_skips "${7:-$(left_skip "$N")}"
  compose walk "$4" "${5:-2}" "${6:-72}" "$RAW/${N}_left.mp4" "$RAW/${N}_right.mp4" "$OUT/$N.mp4";;
uncertainty|people)
  N=$1_$2_$3; DST=$OUT/$1_$3; set_skips "${6:-$(left_skip "$N")}"
  if [ "$1" = uncertainty ]; then TITLE="Where the robot is, and where it thinks it is"; HUD=$RAW/$N.hud.csv
  else TITLE="Finding people with the LiDAR and the front camera"; CAMERA=$RAW/${N}_camera.mp4; fi
  if [ "$1-$3" = people-hall ]; then TITLE="Walking among people who do not step aside"; fi
  compose "$1" "$TITLE" "${4:-2}" "${5:-110}" "$RAW/${N}_left.mp4" "$RAW/${N}_right.mp4" "$DST.mp4"
  gif "$DST.mp4" "$DST.gif" "${GIF_START:-8}" "${GIF_SECONDS:-12}" 1000 10
  if [ "$1" = uncertainty ]; then ffmpeg -y -loglevel error -ss "${STILL:-12}" -i "$DST.mp4" -frames:v 1 "$DST.png"; fi;;
mapside)
  N=map_$2_$3; set_skips "${5:-$(left_skip "$N")}"
  TITLE="The ${2^^} mapping the $3"
  compose mapping "$TITLE" "${4:-4}" 9999 "$RAW/${N}_left.mp4" "$RAW/${N}_right.mp4" "$OUT/mapping_$3.mp4"
  compose mapping "$TITLE" "${GIF_SPEED:-12}" 9999 "$RAW/${N}_left.mp4" "$RAW/${N}_right.mp4" "$TMP/fast.mp4"
  gif "$TMP/fast.mp4" "$OUT/mapping_$3.gif" 0 999 900 8;;
navigation)
  set_skips "${4:-$(left_skip nav)}"
  # overhead camera, 640x720 with a caption strip of 40 px on top; older RViz window of 960x720 with its docks
  SPLIT=640 LEFT_VF="crop=640:540:0:110" RIGHT_VF="crop=932:630:14:62" \
    compose navigation "Following a route in the office" "${2:-2}" "${3:-90}" "$RAW/nav_left.mp4" "$RAW/nav_right.mp4" "$OUT/navigation_office.mp4"
  ffmpeg -y -loglevel error -ss "${STILL:-60}" -i "$RAW/nav_right.mp4" -frames:v 1 -vf "crop=932:630:14:62" "$OUT/rviz_navigation.png";;
demo)
  gif "$OUT/go2_office.mp4" "$OUT/demo.gif" "${GIF_START:-6}" "${GIF_SECONDS:-9}" 800 9;;
*) echo "unknown mode $1" >&2; exit 2;;
esac
