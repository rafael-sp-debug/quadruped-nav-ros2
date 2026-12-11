#!/usr/bin/env python3
"""Spawn the overhead filming camera /doc/top into the running world and bridge it to ROS.

    python3 spawn_camera.py <world> [x y z roll pitch yaw]     (default: 10.5 m above the origin looking straight down, image-right = +x)

Stays in the foreground holding the bridge; stop it with SIGINT/SIGTERM.
"""
import signal
import sys
import time

from record_common import camera_sdf, spawn_camera, start_image_bridge

world = sys.argv[1]
pose = [float(v) for v in sys.argv[2:8]] or [0, 0, 10.5, 0, 1.5708, 1.5708]
spawn_camera(world, camera_sdf("top", pose, 1920, 1080, 1.7, 30), "/tmp/qnav_cam_top.sdf")
bridge = start_image_bridge(["top"])
try:
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    bridge.terminate()
