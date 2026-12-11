"""Live check for marker relocalisation (simulation only).

Waits for the stack, seeds /initialpose at the true pose shifted by (dx, dy) (a "kidnapped" start in an aisle that
looks identical), then prints the error of /localization/pose against /ground_truth/odom twice a second and reports the
first time the error drops below 0.3 m.

    python3 kidnap_monitor.py --dy 3.3 --duration 60
"""
import argparse
import math

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Monitor(Node):
    def __init__(self, a):
        super().__init__("kidnap_monitor")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.a, self.truth, self.fused, self.stats = a, None, None, ""
        self.t_seed, self.t_ok = None, None
        self.pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        self.create_subscription(Odometry, "/ground_truth/odom", lambda m: setattr(self, "truth", m), 5)
        self.create_subscription(PoseWithCovarianceStamped, "/localization/pose", lambda m: setattr(self, "fused", m), 5)
        self.create_subscription(String, "/localization/stats", lambda m: setattr(self, "stats", m.data), 5)
        self.create_timer(0.5, self.tick)
        self.t0 = self.now()

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def seed(self):
        g = self.truth.pose.pose
        m = PoseWithCovarianceStamped()
        m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), "map"
        m.pose.pose.position.x, m.pose.pose.position.y = g.position.x + self.a.dx, g.position.y + self.a.dy
        m.pose.pose.orientation = g.orientation
        m.pose.covariance[0] = m.pose.covariance[7] = 0.25 ** 2
        m.pose.covariance[35] = 0.1 ** 2
        self.pub.publish(m)
        self.t_seed = self.now()
        print(f"seeded /initialpose {self.a.dx} m, {self.a.dy} m off the truth", flush=True)

    def tick(self):
        if self.truth is None:
            return
        if self.t_seed is None:
            if self.now() - self.t0 > self.a.wait and self.pub.get_subscription_count() >= 2:
                self.seed()
            return
        if self.fused is None:
            return
        f, g = self.fused.pose.pose, self.truth.pose.pose
        err = math.hypot(f.position.x - g.position.x, f.position.y - g.position.y)
        t = self.now() - self.t_seed
        if err < 0.3 and self.t_ok is None:
            self.t_ok = t
            print(f"*** error below 0.3 m after {t:.1f} s ***", flush=True)
        print(f"t={t:5.1f}s err={err:6.2f} m yaw_err={math.degrees(yaw(f.orientation) - yaw(g.orientation)):6.1f} deg "
              f"{self.stats[:0]}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dx", type=float, default=0.0)
    p.add_argument("--dy", type=float, default=3.3)
    p.add_argument("--wait", type=float, default=8.0)
    p.add_argument("--duration", type=float, default=60.0)
    a = p.parse_args()
    rclpy.init()
    n = Monitor(a)
    while rclpy.ok() and (n.t_seed is None or n.now() - n.t_seed < a.duration):
        rclpy.spin_once(n, timeout_sec=0.1)
    print("final stats:", n.stats, flush=True)
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
