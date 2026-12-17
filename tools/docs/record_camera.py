#!/usr/bin/env python3
"""Record the front camera with the recognised people (/camera/people_image) as a 15 fps video.

    python3 record_camera.py <out.mp4>

The newest image is repeated until the next one arrives, so the video runs at the speed of the wall clock. On SIGINT,
<out.mp4>.t0 gets the wall-clock time its first frame belongs to, minus the delay of the detector, so that
make_media.sh can show the image next to what the other views showed at the same instant.
"""
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image

FPS = 15


class Recorder(Node):
    def __init__(self, path):
        super().__init__("record_camera", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.path, self.image, self.ff, self.t0, self.frames, self.delays = path, None, None, None, 0, []
        self.create_subscription(Image, "/camera/people_image", self.on_image, 1)

    def on_image(self, msg):
        self.image = bytes(msg.data)
        self.delays.append(self.get_clock().now().nanoseconds * 1e-9 - msg.header.stamp.sec - msg.header.stamp.nanosec * 1e-9)
        if self.ff is None:
            self.ff = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                 f"{msg.width}x{msg.height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "18", "-pix_fmt", "yuv420p", self.path], stdin=subprocess.PIPE, start_new_session=True)
            self.t0 = time.time()

    def write(self):
        while self.ff is not None and self.frames < (time.time() - self.t0) * FPS:
            self.ff.stdin.write(self.image)
            self.frames += 1

    def close(self):
        if self.ff is None:
            print("no camera image received", file=sys.stderr)
            return
        self.ff.stdin.close()
        self.ff.wait()
        delay = float(np.median(self.delays))
        with open(self.path + ".t0", "w") as f:
            f.write(f"{self.t0 - delay:.3f}\n")
        print(f"camera: {self.frames} frames, detector delay {delay:.2f} s")


def stop(*_):
    raise KeyboardInterrupt


rclpy.init()
signal.signal(signal.SIGINT, stop)
node = Recorder(sys.argv[1])
try:
    while True:
        rclpy.spin_once(node, timeout_sec=0.02)
        node.write()
except KeyboardInterrupt:
    node.close()
