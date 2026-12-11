#!/usr/bin/env bash
# Run a command inside the simulation image with this repo mounted at /ws/src/repo.
# GPU rendering (Gazebo sensors) is used when the NVIDIA container runtime is available.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
GPU=(); docker info 2>/dev/null | grep -q nvidia && GPU=(--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -e __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json -e __GLX_VENDOR_LIBRARY_NAME=nvidia)
X11=(); [ -n "${DISPLAY:-}" ] && [ -d /tmp/.X11-unix ] && X11=(-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix)
mkdir -p "${QNAV_DATA:-$REPO/.data}/home"
exec docker run --rm ${TTY:--it} --ipc host -u "$(id -u):$(id -g)" -e HOME=/data/home -e IGN_PARTITION="${IGN_PARTITION:-qnav}" -e GZ_PARTITION="${IGN_PARTITION:-qnav}" "${GPU[@]}" "${X11[@]}" \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}" -v "$REPO":/ws/src/repo -v "${QNAV_DATA:-$REPO/.data}":/data \
  -w /ws qnav:humble bash -c "source /opt/ros/humble/setup.bash; [ -f /data/ws/install/setup.bash ] && source /data/ws/install/setup.bash; ${*:-bash}"
