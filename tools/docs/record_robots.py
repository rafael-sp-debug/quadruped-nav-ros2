#!/usr/bin/env python3
"""Render docs/media/robots_office.png: the three supported robots standing in the office, seen from above.

    docker/run.sh "python3 /ws/src/repo/tools/docs/record_robots.py [out.png]"

One simulation per robot (spawned at the world origin, in the corridor), the same filming camera each time
(a Gazebo camera 2.4 m up, looking down at the robot), then the three frames are composed side by side.
The legs are frozen in the stand pose: the simulator slides the body, the real robot walks.
"""
from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import time

from PIL import Image, ImageDraw, ImageFont

from record_common import camera_sdf, spawn_camera, start_image_bridge

OUT = sys.argv[1] if len(sys.argv) > 1 else "/ws/src/repo/docs/media/robots_office.png"
ROBOTS = [("go2", "Unitree Go2", "1 LiDAR (L1 dome)"), ("a2", "Unitree A2", "front + rear LiDAR"),
          ("as2", "Unitree AS2", "1 front LiDAR")]
W, H, HFOV = 1280, 896, 0.7
CAM = (1.7, -1.0, 2.3, 0.0, math.atan2(2.3 - 0.3, math.hypot(1.7, 1.0)), math.atan2(1.0, -1.7))


def font(size, bold=False):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""), size)


def grab(robot: str) -> Image.Image:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image as RosImage

    launch = subprocess.Popen(["ros2", "launch", "qnav_sim", "sim.launch.py", f"robot:={robot}", "world:=office"],
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              start_new_session=True)
    bridge = None
    got = []
    try:
        spawn_camera("office", camera_sdf("robots", CAM, W, H, HFOV, 5), "/tmp/qnav_cam_robots.sdf")
        bridge = start_image_bridge(["robots"])
        rclpy.init()
        node = Node("doc_grab")
        node.create_subscription(RosImage, "/doc/robots", got.append, 2)
        t0 = time.time()
        while time.time() - t0 < 60 and (not got or time.time() - t0 < 12):    # let the robot model settle
            rclpy.spin_once(node, timeout_sec=0.2)
        node.destroy_node()
        rclpy.shutdown()
    finally:
        for p in (launch, bridge):
            if p is not None:
                os.killpg(p.pid, signal.SIGINT)
        time.sleep(4)
        subprocess.run(["pkill", "-9", "-f", "ign gazebo"], check=False)
    if not got:
        raise RuntimeError(f"no camera frame for {robot}")
    m = got[-1]
    return Image.frombytes("RGB", (m.width, m.height), bytes(m.data))


def main() -> None:
    tiles = [(title, sub, grab(r).resize((W // 2, H // 2), Image.LANCZOS)) for r, title, sub in ROBOTS]
    tw, th = W // 2, H // 2
    pad, top = 16, 70
    fig = Image.new("RGB", (pad + len(tiles) * (tw + pad), top + th + 52), "white")
    d = ImageDraw.Draw(fig)
    d.text((pad, 14), "Supported robots in the simulated office", font=font(24, True), fill=(30, 33, 38))
    d.text((pad, 44), "Same camera and spawn point for each; legs frozen in the stand pose (the simulator slides the body).",
           font=font(13), fill=(95, 100, 110))
    for i, (title, sub, img) in enumerate(tiles):
        x = pad + i * (tw + pad)
        fig.paste(img, (x, top))
        d.text((x, top + th + 8), title, font=font(18, True), fill=(30, 33, 38))
        d.text((x, top + th + 30), sub, font=font(13), fill=(95, 100, 110))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.save(OUT)
    print(f"wrote {OUT} {fig.size}")


if __name__ == "__main__":
    main()
