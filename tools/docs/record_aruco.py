#!/usr/bin/env python3
"""Save docs/media/aruco_view.png: the detector's debug image with a marker framed and its pose axes drawn.

    docker/run.sh "python3 /ws/src/repo/tools/docs/record_aruco.py [out.png]"

Spawns the A2 in the office under a metre from a wall marker, looking at it (a close, well-lit view; during
a run most sightings are small and oblique), starts the sim and perception launch files and keeps the first debug
image that arrives together with an observation.
"""
import os
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
from PIL import Image as PilImage
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from qnav_interfaces.msg import MarkerObservationArray

OUT = sys.argv[1] if len(sys.argv) > 1 else "/ws/src/repo/docs/media/aruco_view.png"
# robot pose in front of marker 2 (x 3.5, y 1.119, facing -y): about 1 m away, heading at it
POSE = ("3.3", "0.1", "1.40")


def start(*cmd):
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)


def main():
    procs = [start("ros2", "launch", "qnav_sim", "sim.launch.py", "robot:=a2", "world:=office",
                   f"x:={POSE[0]}", f"y:={POSE[1]}", f"yaw:={POSE[2]}"),
             start("ros2", "launch", "qnav_perception", "perception.launch.py", "robot:=a2", "use_sim_time:=true")]
    state = {"img": None, "saved": False}
    try:
        rclpy.init()
        node = Node("record_aruco")

        def on_img(m):
            state["img"] = m

        def on_obs(m):
            d = state["img"]
            if m.markers and d is not None and time.time() - t0 > 20:
                arr = np.frombuffer(bytes(d.data), np.uint8).reshape(d.height, d.width, 3)
                PilImage.fromarray(arr).save(OUT)
                state["saved"] = True

        node.create_subscription(Image, "/aruco/debug_image", on_img, qos_profile_sensor_data)
        node.create_subscription(MarkerObservationArray, "/aruco/observations", on_obs, qos_profile_sensor_data)
        t0 = time.time()
        while time.time() - t0 < 90 and not state["saved"]:
            rclpy.spin_once(node, timeout_sec=0.2)
        node.destroy_node()
        rclpy.shutdown()
    finally:
        for p in procs:
            os.killpg(p.pid, signal.SIGINT)
        time.sleep(4)
        subprocess.run(["pkill", "-9", "-f", "ign gazebo"], check=False)
    if not state["saved"]:
        raise RuntimeError("no debug image with a detection within 90 s")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
