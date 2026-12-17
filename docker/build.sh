#!/usr/bin/env bash
# Build the ROS 2 workspace inside the image. The workspace lives in $QNAV_DATA/ws (default .data/ws).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f src/qnav_description/models/unitree/.commit ] || ./scripts/fetch_unitree_models.sh
./scripts/fetch_perception_models.sh
TTY=" " docker/run.sh "mkdir -p /data/ws && ln -sfn /ws/src/repo/src /data/ws/src && cd /data/ws && \
  colcon build --symlink-install --event-handlers console_cohesion- console_direct- ${*:-} 2>&1 | tail -25"
