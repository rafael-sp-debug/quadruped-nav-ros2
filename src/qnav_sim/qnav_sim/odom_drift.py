"""Legged-robot odometry for the simulation: the true motion plus the errors a walking robot accumulates.

Gazebo knows the exact pose of the robot. A real quadruped's odometry (leg kinematics + IMU) does not: feet
slip, the stride is mis-estimated and the heading drifts. Localisation is only worth testing against that,
so this node turns the ground truth into odometry with

* a stride scale error (the robot thinks it walked a few % more or less),
* a lateral slip proportional to the forward distance,
* a heading drift per metre walked and per radian turned,
* white noise on every increment,

integrated over time, and publishes ``/odom`` plus the ``odom -> base_footprint`` transform, like the
robot's own state estimator would. The ground truth itself stays on ``/ground_truth/odom`` for scoring.
"""
from __future__ import annotations

import math

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


def yaw_from_quat(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class OdomDrift(Node):
    def __init__(self) -> None:
        super().__init__("odom_drift")
        self.declare_parameter("scale_error", 0.03)          # +3 % stride length
        self.declare_parameter("slip_per_m", 0.01)           # m sideways per m forward
        self.declare_parameter("yaw_drift_per_m", 0.01)      # rad per m walked
        self.declare_parameter("yaw_drift_per_rad", 0.02)    # rad per rad turned
        self.declare_parameter("noise_trans", 0.01)          # m / sqrt(m)
        self.declare_parameter("noise_rot", 0.01)            # rad / sqrt(rad)
        self.declare_parameter("seed", 7)
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("base_frame", "base_footprint")
        p = {n: self.get_parameter(n).value for n in
             ("scale_error", "slip_per_m", "yaw_drift_per_m", "yaw_drift_per_rad", "noise_trans", "noise_rot")}
        self.p = p
        self.rng = np.random.default_rng(int(self.get_parameter("seed").value))
        self.odom_frame = self.get_parameter("odom_frame").value
        self.base_frame = self.get_parameter("base_frame").value
        self.prev = None
        self.est = np.zeros(3)                          # x, y, yaw in the odom frame
        self.pub = self.create_publisher(Odometry, "odom", 20)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Odometry, "ground_truth/odom", self.on_truth, 50)

    def on_truth(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        true = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_from_quat(q)])
        if self.prev is None:
            self.prev = true
            return
        # true increment in the robot frame at the previous pose
        c, s = math.cos(self.prev[2]), math.sin(self.prev[2])
        dxw, dyw = true[0] - self.prev[0], true[1] - self.prev[1]
        dx, dy = c * dxw + s * dyw, -s * dxw + c * dyw
        dyaw = math.atan2(math.sin(true[2] - self.prev[2]), math.cos(true[2] - self.prev[2]))
        self.prev = true
        p = self.p
        dist = math.hypot(dx, dy)
        dx_e = dx * (1 + p["scale_error"]) + self.rng.normal(0, p["noise_trans"] * math.sqrt(dist))
        dy_e = dy * (1 + p["scale_error"]) + p["slip_per_m"] * abs(dx) + self.rng.normal(
            0, p["noise_trans"] * math.sqrt(dist))
        dyaw_e = (dyaw + p["yaw_drift_per_m"] * dist + p["yaw_drift_per_rad"] * dyaw
                  + self.rng.normal(0, p["noise_rot"] * math.sqrt(abs(dyaw) + 1e-3 * dist)))
        c, s = math.cos(self.est[2]), math.sin(self.est[2])
        self.est += [c * dx_e - s * dy_e, s * dx_e + c * dy_e, dyaw_e]
        self.est[2] = math.atan2(math.sin(self.est[2]), math.cos(self.est[2]))
        self.publish(msg)

    def publish(self, truth: Odometry) -> None:
        x, y, yaw = self.est
        qz, qw = math.sin(yaw / 2), math.cos(yaw / 2)
        o = Odometry()
        o.header.stamp = truth.header.stamp
        o.header.frame_id = self.odom_frame
        o.child_frame_id = self.base_frame
        o.pose.pose.position.x, o.pose.pose.position.y = float(x), float(y)
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = qz, qw
        o.twist = truth.twist
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.05 ** 2
        cov[35] = 0.05 ** 2
        o.pose.covariance = cov
        self.pub.publish(o)
        t = TransformStamped()
        t.header = o.header
        t.child_frame_id = self.base_frame
        t.transform.translation.x, t.transform.translation.y = float(x), float(y)
        t.transform.rotation.z, t.transform.rotation.w = qz, qw
        self.tf.sendTransform(t)


def main() -> None:
    rclpy.init()
    node = OdomDrift()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
