#!/usr/bin/env bash
# Fetch the person detector and the 3D people of the simulation, at pinned versions with checked hashes.
# They are not committed here (~90 MB). docker/build.sh runs this once before building.
#   YOLOX-s, trained on COCO, ONNX   Apache-2.0   https://github.com/Megvii-BaseDetection/YOLOX
#   two people from Gazebo Fuel    CC0 1.0      https://app.gazebosim.org/OpenRobotics
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NET="$ROOT/src/qnav_perception/models"; PEOPLE="$ROOT/src/qnav_sim/models/people"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

get() {  # url sha256 destination
  curl -fsSL "$1" -o "$TMP/file"
  echo "$2  $TMP/file" | sha256sum -c --quiet || { echo "wrong hash for $1" >&2; exit 1; }
  mv "$TMP/file" "$3"
}

if [ ! -f "$NET/yolox_s.onnx" ]; then
  mkdir -p "$NET"
  get https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx \
      c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063 "$NET/yolox_s.onnx"
  echo "fetched the person detector into $NET"
fi
person() {  # folder "fuel name" version sha256
  [ -d "$PEOPLE/$1/meshes" ] && return
  local url="${2// /%20}"
  get "https://fuel.gazebosim.org/1.0/OpenRobotics/models/$url/$3/$url.zip" "$4" "$TMP/$1.zip"
  mkdir -p "$TMP/$1" "$PEOPLE/$1"
  python3 -I -m zipfile -e "$TMP/$1.zip" "$TMP/$1"
  mv "$TMP/$1/meshes" "$TMP/$1/materials" "$PEOPLE/$1/"
  echo "fetched '$2' into $PEOPLE/$1"
}
person walking_man   "Walking person" 3 89cbcc1fd470338823b9cdf82c79aaabd4c86d72935386065deccf1e481a5178
person casual_woman  "Casual female"  4 e03944df8f010c7d6cf85fe61b2a9bf2899eed971e73fb76461f4705edeffe5d
