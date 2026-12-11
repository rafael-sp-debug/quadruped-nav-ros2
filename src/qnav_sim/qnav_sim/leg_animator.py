"""Make the simulated robot's legs trot, for the videos. Visual only: nothing else reads these joints.

Gazebo moves the body with a velocity controller, so the legs have nothing to do with how the robot moves. This
node reads the body velocity from ``/ground_truth/odom`` (the exact simulator velocity; fine for a visualiser,
a real robot's legs come from its own locomotion controller and ``/joint_states``), runs the trot generator of
``qnav_sim.gait`` and publishes

* ``/joint_states``: the 12 leg joints, for robot_state_publisher (TF of the legs in RViz), and
* ``/legs/<joint>/cmd_pos``: the same angles as position commands for Gazebo's joint controllers.

Localisation and navigation never use these topics, and the odometry/TF chain does not depend on them.
"""
from __future__ import annotations

import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64

from qnav_description.urdf_builder import DescriptionBuilder
from qnav_sim.gait import GaitParams, TrotGenerator, geometry_from_builder, stand_angles


class LegAnimator(Node):
    def __init__(self) -> None:
        super().__init__("leg_animator")
        self.declare_parameter("robot", "a2")
        self.declare_parameter("rate_hz", 50.0)
        self.declare_parameter("twist_timeout", 0.5)            # s without odometry: the robot is treated as still
        for k, v in vars(GaitParams()).items():
            self.declare_parameter(f"gait.{k}", v)
        builder = DescriptionBuilder(self.get_parameter("robot").value)
        params = GaitParams(**{k: type(v)(self.get_parameter(f"gait.{k}").value) for k, v in vars(GaitParams()).items()})
        legs = geometry_from_builder(builder)
        self.gait = TrotGenerator(legs, stand_angles(builder), params)
        self.names = [n for leg in legs.values() for n in leg.joint_names]
        self.legs = legs
        self.twist = (0.0, 0.0, 0.0)
        self.twist_time = None
        self.timeout = float(self.get_parameter("twist_timeout").value)
        self.states = self.create_publisher(JointState, "/joint_states", 10)
        self.cmds = {n: self.create_publisher(Float64, f"/legs/{n}/cmd_pos", 10) for n in self.names}
        self.create_subscription(Odometry, "/ground_truth/odom", self.on_odom, 20)
        self.last = None
        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self.on_timer)

    def on_odom(self, msg: Odometry) -> None:
        # the twist is expressed in the body frame (child_frame_id); only its planar part matters here
        self.twist = (msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.angular.z)
        self.twist_time = self.get_clock().now()

    def on_timer(self) -> None:
        now = self.get_clock().now()
        if self.last is None:
            self.last = now
        dt = min((now - self.last).nanoseconds * 1e-9, 0.1)
        self.last = now
        if dt < 0:                                           # simulation clock restarted
            dt = 0.0
        stale = self.twist_time is None or (now - self.twist_time).nanoseconds * 1e-9 > self.timeout
        angles = self.gait.step(dt, (0.0, 0.0, 0.0) if stale else self.twist)
        js = JointState()
        js.header.stamp = now.to_msg()
        for leg, q in angles.items():
            for name, v in zip(self.legs[leg].joint_names, q):
                js.name.append(name)
                js.position.append(float(v))
                self.cmds[name].publish(Float64(data=float(v)))
        self.states.publish(js)


def main() -> None:
    rclpy.init()
    node = LegAnimator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
