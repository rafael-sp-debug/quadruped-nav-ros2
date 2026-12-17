#!/usr/bin/env python3
"""Film the robot from a low chase camera that follows its heading: Gazebo camera -> MP4.

Runs as a ROS node next to the simulation (see record_clip.sh, mode "walk"). It spawns a camera model into the
running world, bridges its images, and every few milliseconds teleports the camera to a point behind and above
the robot (pose from /ground_truth/odom, smoothed) looking at a spot just ahead of it, so the legs and the
surroundings are in view. It flies just above the 2 m walls, behind and to the left of the robot (three-quarter view, so the legs show). Ground truth only aims the camera; nothing in the stack reads it.

Moving the camera needs Gazebo's set_pose service, which has no ROS bridge in this release and no Python binding in
the image, so a small C++ helper (compiled on first use into /tmp) reads poses from a pipe and calls the service asynchronously.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image

from record_common import camera_sdf, spawn_camera, start_image_bridge

HELPER_SRC = r"""
#include <atomic>
#include <functional>
#include <iostream>
#include <string>
#include <ignition/msgs/boolean.pb.h>
#include <ignition/msgs/pose.pb.h>
#include <ignition/transport/Node.hh>
// Reads "x y z qx qy qz qw" lines and sends each as an asynchronous set_pose request (no waiting for the reply,
// so the camera can follow at the rate the poses arrive).
int main(int argc, char **argv) {
  if (argc != 3) { std::cerr << "usage: set_pose_pipe <world> <model>\n"; return 2; }
  ignition::transport::Node node;
  const std::string service = std::string("/world/") + argv[1] + "/set_pose";
  std::atomic<long> failed{0};
  long sent = 0;
  std::function<void(const ignition::msgs::Boolean &, const bool)> cb =
      [&failed](const ignition::msgs::Boolean &rep, const bool ok) { if (!ok || !rep.data()) ++failed; };
  double v[7];
  while (std::cin >> v[0] >> v[1] >> v[2] >> v[3] >> v[4] >> v[5] >> v[6]) {
    ignition::msgs::Pose req;
    req.set_name(argv[2]);
    req.mutable_position()->set_x(v[0]); req.mutable_position()->set_y(v[1]); req.mutable_position()->set_z(v[2]);
    req.mutable_orientation()->set_x(v[3]); req.mutable_orientation()->set_y(v[4]);
    req.mutable_orientation()->set_z(v[5]); req.mutable_orientation()->set_w(v[6]);
    ++sent;
    node.Request(service, req, cb);
  }
  std::cerr << "set_pose: " << sent << " poses, " << failed.load() << " failures\n";
  return 0;
}
"""
HELPER = "/tmp/qnav_set_pose_pipe"


def build_helper() -> None:
    if os.path.exists(HELPER):
        return
    src = HELPER + ".cc"
    open(src, "w").write(HELPER_SRC)
    flags = subprocess.run(["pkg-config", "--cflags", "--libs", "ignition-transport11", "ignition-msgs8"],
                           capture_output=True, text=True, check=True).stdout.split()
    subprocess.run(["g++", "-std=c++17", src, "-o", HELPER] + flags, check=True)


def look_at_quat(eye, target):
    """Quaternion (x, y, z, w) of a camera at eye looking at target (Gazebo camera: +x forward, roll 0)."""
    d = np.asarray(target) - np.asarray(eye)
    yaw, pitch = math.atan2(d[1], d[0]), math.atan2(-d[2], math.hypot(d[0], d[1]))
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    return (-sy * sp, cy * sp, sy * cp, cy * cp)


class Chase(Node):
    def __init__(self, a):
        super().__init__("record_chase")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.a = a
        self.pos = self.yaw = None
        self.last_send = 0.0
        self.frames = 0
        self.ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}",
             "-use_wallclock_as_timestamps", "1", "-i", "-", "-vf", f"fps={a.fps}", "-c:v", "libx264", "-preset",
             "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
        self.pipe = subprocess.Popen([HELPER, a.world, "cam_chase"], stdin=subprocess.PIPE, text=True)
        self.create_subscription(Odometry, "/ground_truth/odom", self.on_odom, 10)
        self.create_subscription(Image, "/doc/chase", self.on_image, 2)

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        xy = np.array([p.x, p.y])
        if self.pos is None:
            self.pos, self.yaw = xy, yaw
        else:
            self.pos = self.pos + 0.12 * (xy - self.pos)
            self.yaw += 0.06 * math.atan2(math.sin(yaw - self.yaw), math.cos(yaw - self.yaw))
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_send < 1.0 / 40:
            return
        self.last_send = now
        h = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        side = np.array([-h[1], h[0]])                       # robot's left
        eye = np.append(self.pos - self.a.back * h + self.a.side * side, self.a.cam_z)
        target = np.append(self.pos + 0.2 * h, 0.2)
        qx, qy, qz, qw = look_at_quat(eye, target)
        self.pipe.stdin.write(f"{eye[0]} {eye[1]} {eye[2]} {qx} {qy} {qz} {qw}\n")
        self.pipe.stdin.flush()

    def on_image(self, m):
        if m.encoding != "rgb8":
            raise RuntimeError(f"unexpected camera encoding {m.encoding}")
        if self.frames == 0:                                 # start time of the file, to line it up with the RViz capture
            with open(self.a.out + ".t0", "w") as f:
                f.write(f"{time.time():.3f}\n")
        self.ff.stdin.write(bytes(m.data))
        self.frames += 1

    def close(self):
        self.pipe.stdin.close()
        self.pipe.wait(10)
        self.ff.stdin.close()
        if self.ff.wait(60) != 0:
            raise RuntimeError("ffmpeg failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--side", type=float, default=1.0, help="camera offset to the robot's left [m] (three-quarter view)")
    ap.add_argument("--back", type=float, default=1.6, help="camera distance behind the robot [m]")
    ap.add_argument("--height-above", dest="cam_z", type=float, default=2.2, help="camera height [m]")
    ap.add_argument("--hfov", type=float, default=0.95)
    a = ap.parse_args()
    build_helper()
    spawn_camera(a.world, camera_sdf("chase", (0, 0, 3, 0, 0.6, 0), a.width, a.height, a.hfov, a.fps, movable=True), "/tmp/qnav_cam_chase.sdf")
    bridge = start_image_bridge(["chase"])
    rclpy.init()
    node = Chase(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        print(f"frames written: {node.frames}", file=sys.stderr)
        node.close()
        node.destroy_node()
        bridge.terminate()


if __name__ == "__main__":
    main()
