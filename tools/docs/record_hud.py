#!/usr/bin/env python3
"""Log the numbers truth_viz shows in its label (real error, expected error, ArUco fixes) with the wall clock.

RViz draws text with very wide spaces, so the uncertainty clip hides that label and clip_frame.py prints the same
numbers on a card instead.   python3 record_hud.py <out.csv>
"""
import re
import sys
import time

import rclpy
from rclpy.node import Node
from visualization_msgs.msg import MarkerArray


class Hud(Node):
    def __init__(self, path):
        super().__init__("record_hud")
        self.f = open(path, "w", buffering=1)
        self.f.write("t,error_cm,expected_cm,aruco\n")
        self.create_subscription(MarkerArray, "/viz/uncertainty", self.on_markers, 10)

    def on_markers(self, msg):
        for m in msg.markers:
            if m.ns == "label":
                error, expected, aruco = (re.search(p, m.text).group(1) for p in
                                          (r"error: (\d+)", r"expected: (\d+)", r"ArUco fixes: (\d+)"))
                self.f.write(f"{time.time():.3f},{error},{expected},{aruco}\n")


rclpy.init()
try:
    rclpy.spin(Hud(sys.argv[1]))
except KeyboardInterrupt:
    pass
