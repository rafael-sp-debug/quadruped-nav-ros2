"""Publish /initialpose a few times, once the localizer is listening.

A launch-time substitute for clicking "2D Pose Estimate" in RViz when the start pose is known
(the simulation spawns the robot at a chosen x, y, yaw). Waits until /initialpose has a subscriber
because AMCL would otherwise never see it; it is repeated a few times (1 Hz) in case AMCL is
still configuring when the first one arrives.
"""
import math

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.node import Node


class InitialPose(Node):
    def __init__(self):
        super().__init__("initial_pose")
        self.declare_parameter("x", 0.0)
        self.declare_parameter("y", 0.0)
        self.declare_parameter("yaw", 0.0)
        self.declare_parameter("xy_std", 0.25)       # [m] the spawn pose is exact; keep AMCL's cloud tight
        self.declare_parameter("yaw_std", 0.15)      # [rad]
        self.declare_parameter("min_subscribers", 2)  # AMCL and pose_fusion
        self.declare_parameter("timeout", 60.0)      # [s] give up (loudly) if nobody ever listens
        self.declare_parameter("repeats", 3)         # AMCL may still be configuring on the first send
        self.sent = 0
        self.pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        self.start = self.get_clock().now()
        self.timer = self.create_timer(1.0, self.tick)

    def tick(self):
        need = int(self.get_parameter("min_subscribers").value)
        waited = (self.get_clock().now() - self.start).nanoseconds * 1e-9
        have = self.pub.get_subscription_count()
        if have < need and waited < self.get_parameter("timeout").value:
            return
        if have == 0:
            self.get_logger().error("nobody subscribes to /initialpose; initial pose NOT sent")
            self.timer.cancel()
            return
        x, y, yaw = (float(self.get_parameter(k).value) for k in ("x", "y", "yaw"))
        sx, sa = float(self.get_parameter("xy_std").value), float(self.get_parameter("yaw_std").value)
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = sx * sx
        cov[35] = sa * sa
        msg.pose.covariance = cov
        self.pub.publish(msg)
        self.sent += 1
        self.get_logger().info(f"initial pose sent ({self.sent}): x={x:.2f} y={y:.2f} yaw={yaw:.2f} "
                               f"({have} subscriber(s))")
        if self.sent >= int(self.get_parameter("repeats").value):
            self.timer.cancel()


def main(args=None):
    rclpy.init(args=args)
    node = InitialPose()
    try:
        # spin until the single publish happened, then leave
        while rclpy.ok() and not node.timer.is_canceled():
            rclpy.spin_once(node, timeout_sec=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
