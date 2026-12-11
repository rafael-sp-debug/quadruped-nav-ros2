"""Drive the simulated robot around a world so that slam_toolbox and the landmark mapper see it, then save.

SIMULATION ONLY: the P controller closes the loop on /ground_truth/odom (the exact simulator pose,
world frame), which a real robot does not have. That is deliberate - mapping needs a repeatable
tour, not a good controller - and the stack itself never reads that topic.

    ros2 run qnav_bringup scenario_runner --world office --out /data/maps

Writes <out>/<world>.yaml + .pgm (nav2 map_saver) and asks landmark_map to save (~/save). The landmark file
is written where the mapper runs (launch arg landmarks:=...); if that is the same filesystem it is also
copied to <out>/<world>_landmarks.yaml. Simplest: launch mapping with landmarks:=<out>/<world>_landmarks.yaml.
The tours below only use free space (waypoints on corridor / aisle centre lines through the doors);
they have no obstacle avoidance, so custom --points must be collision-free line segments.
"""
from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys

import rclpy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from rcl_interfaces.srv import GetParameters
from rclpy.node import Node
from std_srvs.srv import Trigger

# Start at the spawn pose (0, 0), first leg along +x (the spawn heading): turning in place right at the start,
# before the scan matcher has any structure to lock on to, left a yaw offset in the map. Revisits are intentional:
# they give slam_toolbox loop closures.
TOURS = {
    "office": [(0, 0), (3.5, 0), (3.5, -2.6), (3.5, 0), (6.5, 0), (6.5, 2.4), (6.5, 0), (8.5, 0), (6.5, 0),
               (0, 0), (0, 2.6), (0, 0), (-3.5, 0), (-3.5, -2.8), (-3.5, 0), (-6.5, 0), (-6.5, 2.6),
               (-6.5, 0), (-8.5, 0), (0, 0)],
    "warehouse": [(0, 0), (8, 0), (11, 0), (11, 3.35), (8, 3.35), (0, 3.35), (-8, 3.35), (-11, 3.35),
                  (-11, 0), (-8, 0), (0, 0), (0, -3.35), (-8, -3.35), (-11, -3.35), (-8, -3.35),
                  (0, -3.35), (8, -3.35), (11, -3.35), (11, 0), (8, 0), (0, 0)],
    "corridor": [(0, 0), (18, 0), (0, 0), (-18, 0), (0, 0)],
}


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def body_command(pose, target, vmax, wmax, tol, align_tol=0.35, gain_v=0.8, gain_w=1.5):
    """Velocity (vx, vy, wz) in the body frame to drive from pose=(x, y, yaw) to target=(x, y).

    Turn first when the heading error is large (the camera looks forward, and a scan matcher copes
    better with rotation in place than with a strafing arc), then drive with speed tapering near the
    target. Returns None when within tol of the target.
    """
    dx, dy = target[0] - pose[0], target[1] - pose[1]
    dist = math.hypot(dx, dy)
    if dist < tol:
        return None
    err = wrap(math.atan2(dy, dx) - pose[2])
    wz = max(-wmax, min(wmax, gain_w * err))
    vx = 0.0 if abs(err) > align_tol else min(vmax, gain_v * dist) * math.cos(err)
    return vx, 0.0, wz


class Runner(Node):
    def __init__(self):
        super().__init__("scenario_runner")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.pose = None
        self.create_subscription(Odometry, "/ground_truth/odom", self.on_odom, 10)
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.pose = (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def spin_for(self, seconds):
        end = self.get_clock().now().nanoseconds + int(seconds * 1e9)
        while rclpy.ok() and self.get_clock().now().nanoseconds < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def stop(self):
        self.cmd.publish(Twist())

    def drive(self, points, vmax, wmax, tol, leg_timeout):
        for i, target in enumerate(points):
            self.get_logger().info(f"waypoint {i + 1}/{len(points)} -> {target}")
            start = self.get_clock().now().nanoseconds
            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.05)
                if self.pose is None:
                    continue
                if (self.get_clock().now().nanoseconds - start) * 1e-9 > leg_timeout:
                    raise RuntimeError(f"timeout driving to {target}; last pose {self.pose}")
                cmd = body_command(self.pose, target, vmax, wmax, tol)
                if cmd is None:
                    break
                t = Twist()
                t.linear.x, t.linear.y, t.angular.z = cmd
                self.cmd.publish(t)
        self.stop()

    def call(self, client, request, timeout=20.0):
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f"service {client.srv_name} not available")
        fut = client.call_async(request)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=timeout)
        if not fut.done():
            raise RuntimeError(f"service {client.srv_name} did not answer in {timeout}s")
        return fut.result()


def parse_points(text: str):
    try:
        return [tuple(float(v) for v in p.split(",")) for p in text.split(";")]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--points wants 'x,y;x,y;...': {e}")


def main(args=None):
    ap = argparse.ArgumentParser(description="Drive a mapping tour in simulation, then save map + landmarks.")
    ap.add_argument("--world", required=True, help="office | warehouse | corridor (selects the built-in tour)")
    ap.add_argument("--out", required=True, help="output directory for <world>.yaml/.pgm and <world>_landmarks.yaml")
    ap.add_argument("--points", type=parse_points, help="custom tour 'x,y;x,y;...' in the map frame")
    ap.add_argument("--speed", type=float, default=0.5, help="max forward speed [m/s] (default 0.5)")
    ap.add_argument("--turn", type=float, default=0.5, help="max turn rate [rad/s] (default 0.5)")
    ap.add_argument("--tolerance", type=float, default=0.25, help="waypoint reached radius [m]")
    ap.add_argument("--leg-timeout", type=float, default=120.0, help="sim seconds allowed per waypoint")
    ap.add_argument("--settle", type=float, default=8.0, help="sim seconds to wait before saving")
    ap.add_argument("--no-save", action="store_true", help="only drive")
    opts, ros_args = ap.parse_known_args(sys.argv[1:] if args is None else args)
    points = opts.points or TOURS.get(opts.world)
    if points is None:
        ap.error(f"no built-in tour for world '{opts.world}'; pass --points")
    os.makedirs(opts.out, exist_ok=True)

    rclpy.init(args=ros_args)
    node = Runner()
    try:
        node.get_logger().info("waiting for /ground_truth/odom and a running clock")
        while rclpy.ok() and node.pose is None:
            rclpy.spin_once(node, timeout_sec=0.2)
        node.drive(points, opts.speed, opts.turn, opts.tolerance, opts.leg_timeout)
        if opts.no_save:
            return
        node.spin_for(opts.settle)         # let slam_toolbox publish the last map update
        prefix = os.path.join(opts.out, opts.world)
        done = subprocess.run(["ros2", "run", "nav2_map_server", "map_saver_cli", "-f", prefix,
                               "--ros-args", "-p", "use_sim_time:=true"], timeout=60)
        if done.returncode != 0:
            raise RuntimeError(f"map_saver_cli failed with code {done.returncode}")
        # landmark_map writes to its own landmarks_file parameter: read it, save, copy into out dir
        get = node.create_client(GetParameters, "/landmark_map/get_parameters")
        req = GetParameters.Request()
        req.names = ["landmarks_file"]
        src = node.call(get, req).values[0].string_value
        res = node.call(node.create_client(Trigger, "/landmark_map/save"), Trigger.Request())
        if not res.success:
            raise RuntimeError(f"landmark_map save failed: {res.message}")
        dst = os.path.join(opts.out, f"{opts.world}_landmarks.yaml")
        if os.path.abspath(src) == os.path.abspath(dst):
            pass
        elif os.path.isfile(src):
            shutil.copyfile(src, dst)
        else:
            # the mapper runs in another container/machine: its file is not visible from here
            node.get_logger().warn(f"landmarks were written by the mapper to {src}, which is not visible "
                                   "from this process; start the mapping launch with "
                                   f"landmarks:={dst} to have them land in the output directory")
        node.get_logger().info(f"saved {prefix}.yaml; landmarks: {res.message}")
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
