#!/usr/bin/env python3
"""Wait until /clock has advanced SECONDS from its first message; print the real-time factor over that span.

    python3 clock_wait.py 150      (exit status 1 if the clock never ran or advanced too slowly: 600 s wall limit)
"""
import sys
import time

import rclpy
from rosgraph_msgs.msg import Clock

span = float(sys.argv[1])
rclpy.init()
node = rclpy.create_node("clock_wait")
first = {}


def cb(m):
    t = m.clock.sec + m.clock.nanosec * 1e-9
    first.setdefault("sim", t)
    first.setdefault("wall", time.time())
    first["now"] = t


node.create_subscription(Clock, "/clock", cb, 10)
t_start = time.time()
while time.time() - t_start < 600 and first.get("now", 0) - first.get("sim", 0) < span:
    rclpy.spin_once(node, timeout_sec=0.5)
if "sim" not in first or first["now"] - first["sim"] < span:
    print("clock did not advance enough", file=sys.stderr)
    sys.exit(1)
print(f"rtf {(first['now'] - first['sim']) / (time.time() - first['wall']):.2f}")
