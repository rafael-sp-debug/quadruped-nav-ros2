#!/usr/bin/env python3
"""Film the robot from above while the stack runs: follow-crop of a fixed overhead Gazebo camera -> MP4 + stills.

Runs as a ROS node next to the simulation (see record_clip.sh). A static camera 10.5 m above the office renders
1920x1080 frames (/doc/top, bridged by record_common.start_image_bridge). Every frame is cropped around the robot
(pose from /ground_truth/odom, projected through the camera model, smoothed) so the clip "follows" it without
moving the camera, then piped to ffmpeg with wall-clock timestamps. Ground truth is used only to aim the crop.

It also saves stills: the first /aruco/debug_image that arrives while a marker is being observed (--stills DIR).
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from PIL import Image as PilImage, ImageDraw, ImageFont
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

# 10.5 m: below the lights (z = 12), whose editor gizmos Gazebo draws into camera images when seen from above
CAM_Z, HFOV = 10.5, 1.7


def font(size):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)


class TopCam(Node):
    def __init__(self, a):
        super().__init__("record_topcam")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.a = a
        self.pose = None
        self.centre = None
        self.frames = 0
        self.ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}",
             "-use_wallclock_as_timestamps", "1", "-i", "-", "-vf", "fps=20", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "20", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
        self.create_subscription(Odometry, "/ground_truth/odom", self.on_odom, 10)
        self.create_subscription(Image, "/doc/top", self.on_image, 2)
        self.last_debug = None
        self.saved = 0
        if a.stills:
            os.makedirs(a.stills, exist_ok=True)
            self.create_subscription(Image, "/aruco/debug_image", self.on_debug, qos_profile_sensor_data)
            from qnav_interfaces.msg import MarkerObservationArray
            self.create_subscription(MarkerObservationArray, "/aruco/observations", self.on_obs, qos_profile_sensor_data)

    def on_odom(self, m):
        p = m.pose.pose.position
        self.pose = (p.x, p.y)

    def on_debug(self, m):
        self.last_debug = m

    def on_obs(self, m):
        # keep a few stills spread over the run: one per 10 s of sim time, while markers are in view
        if not m.markers or self.last_debug is None:
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        if self.saved and t - self.saved_t < 10.0:
            return
        d = self.last_debug
        img = np.frombuffer(bytes(d.data), np.uint8).reshape(d.height, d.width, -1)
        PilImage.fromarray(img[..., :3] if d.encoding == "rgb8" else img[..., 2::-1]).save(
            os.path.join(self.a.stills, f"aruco_{self.saved:02d}_{len(m.markers)}markers.png"))
        self.saved += 1
        self.saved_t = t

    def on_image(self, m):
        if m.encoding != "rgb8":
            raise RuntimeError(f"unexpected camera encoding {m.encoding}")
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        w, h, f = m.width, m.height, (m.width / 2) / math.tan(HFOV / 2)
        if self.pose is not None:
            # camera looks straight down (yaw 90 deg): image-right = world +x, image-up = world +y, like RViz
            depth = CAM_Z - 0.3
            c = np.array([w / 2 + f * self.pose[0] / depth, h / 2 - f * self.pose[1] / depth])
            self.centre = c if self.centre is None else self.centre + 0.15 * (c - self.centre)
        if self.centre is None:
            return
        cw, ch = self.a.width, self.a.height
        x0 = int(min(max(self.centre[0] - cw / 2, 0), w - cw))
        y0 = int(min(max(self.centre[1] - ch / 2, 0), h - ch))
        crop = PilImage.fromarray(img[y0:y0 + ch, x0:x0 + cw].copy())
        d = ImageDraw.Draw(crop)
        d.rectangle([0, 0, cw, 40], fill=(20, 24, 30))
        d.text((12, 6), self.a.label, font=font(22), fill=(255, 255, 255))
        self.ff.stdin.write(crop.tobytes())
        self.frames += 1

    def close(self):
        self.ff.stdin.close()
        if self.ff.wait(60) != 0:
            raise RuntimeError("ffmpeg failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--label", default="Gazebo: overhead camera following the robot")
    ap.add_argument("--stills")
    a = ap.parse_args()
    rclpy.init()
    node = TopCam(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        if rclpy.ok():      # SIGINT shuts the context down under the executor: that is the normal way to stop
            raise
    finally:
        print(f"frames written: {node.frames}, stills: {node.saved}", file=sys.stderr)
        node.close()
        node.destroy_node()


if __name__ == "__main__":
    main()
