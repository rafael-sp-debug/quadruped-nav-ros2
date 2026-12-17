"""Drive the simulated pedestrians along their scripts and publish their true positions.

The people are Gazebo models spawned by ``sim.launch.py people:=true`` (see ``people.py``). Each one reports its exact
pose on ``/people/<name>/odom`` and obeys ``/people/<name>/cmd_vel``. This node closes that loop at 20 Hz with one
``Walker`` per person, who follows the script but steps aside for the robot (``/ground_truth/odom``), the walls of
``map_file`` and the other people (see ``avoidance.py``), and publishes:

* ``/people/ground_truth`` - ``PoseArray`` in the map frame, same order as the script (index = person id); it is only
  published once every person has reported, so an index always means the same person,
* ``/people/markers``      - a translucent near-black cylinder and the name for each person (RViz).
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import rclpy
from geometry_msgs.msg import Pose, PoseArray, Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

from qnav_sim.avoidance import BODY_RADIUS, Robot, Walker, WallMap
from qnav_sim.people import load_people

RATE_HZ = 20.0
ODOM_TIMEOUT = 5.0            # s of simulation time before a silent person is reported
BODY_HEIGHT = 1.7
TRUTH = (0.067, 0.094, 0.153)      # near black, like every true position in this repo


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Pedestrians(Node):
    def __init__(self) -> None:
        super().__init__("pedestrians")
        self.declare_parameter("people_file", "", ParameterDescriptor(description="People script (YAML), required"))
        path = self.get_parameter("people_file").value
        if not path:
            raise ValueError("parameter 'people_file' is required")
        self.people = load_people(path)
        self.declare_parameter("map_file", "", ParameterDescriptor(
            description="Floor plan (map_server YAML) whose walls the people avoid; empty = walls are ignored"))
        self.declare_parameter("robot_box", [-0.49, 0.39, -0.23, 0.23], ParameterDescriptor(
            description="Robot footprint the people keep away from: x_min, x_max, y_min, y_max in its base frame [m]"))
        map_file = self.get_parameter("map_file").value
        if not map_file:
            self.get_logger().warning("no map_file: pedestrians only avoid the robot and each other, not the walls")
        walls = WallMap.from_yaml(map_file) if map_file else None
        self.robot_box = tuple(self.get_parameter("robot_box").value)
        if len(self.robot_box) != 4:
            raise ValueError("parameter 'robot_box' needs x_min, x_max, y_min, y_max")
        self.robot: Optional[Robot] = None
        self.create_subscription(Odometry, "/ground_truth/odom", self._on_robot, 10)
        # different patience, so two people who block each other do not turn back at the same time
        self.walkers = [Walker(p, walls, patience=4.0 + i) for i, p in enumerate(self.people)]
        self.poses: Dict[str, Optional[tuple]] = {p.name: None for p in self.people}
        self.t0: Optional[float] = None
        self.warned_at: Dict[str, float] = {}
        self.cmd_pubs = {}
        for p in self.people:
            self.cmd_pubs[p.name] = self.create_publisher(Twist, f"/people/{p.name}/cmd_vel", 10)
            self.create_subscription(Odometry, f"/people/{p.name}/odom",
                                     lambda msg, n=p.name: self._on_odom(n, msg), 10)
        self.truth_pub = self.create_publisher(PoseArray, "/people/ground_truth", 10)
        self.marker_pub = self.create_publisher(MarkerArray, "/people/markers", 10)
        self.create_timer(1.0 / RATE_HZ, self._tick)
        self.get_logger().info(f"{len(self.people)} pedestrians from {path}: "
                               + ", ".join(p.name for p in self.people))

    def _on_odom(self, name: str, msg: Odometry) -> None:
        p = msg.pose.pose
        self.poses[name] = (p.position.x, p.position.y, p.position.z, yaw_of(p.orientation), p.orientation)

    def _on_robot(self, msg: Odometry) -> None:
        p, v = msg.pose.pose, msg.twist.twist
        self.robot = Robot(p.position.x, p.position.y, yaw_of(p.orientation), v.linear.x, v.linear.y, v.angular.z,
                           self.robot_box)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _tick(self) -> None:
        now = self._now()
        if now <= 0.0:                      # simulation clock not running yet
            return
        if self.t0 is None:
            self.t0 = now
        t = now - self.t0
        for p, walker in zip(self.people, self.walkers):
            pose = self.poses[p.name]
            if pose is None:
                if t > ODOM_TIMEOUT and now - self.warned_at.get(p.name, -1e9) >= ODOM_TIMEOUT:
                    self.warned_at[p.name] = now
                    self.get_logger().warning(f"no odometry from pedestrian '{p.name}' after {t:.0f} s: "
                                              f"is the model spawned and the bridge running?")
                continue
            others = [(*self.poses[q.name][:2], *w.velocity) for q, w in zip(self.people, self.walkers)
                      if q is not p and self.poses[q.name] is not None]
            vx, vy, wz = walker.step(t, pose[0], pose[1], pose[3], self.robot, others)
            cmd = Twist()
            cmd.linear.x, cmd.linear.y, cmd.angular.z = vx, vy, wz
            self.cmd_pubs[p.name].publish(cmd)
        if any(v is None for v in self.poses.values()):
            return
        stamp = self.get_clock().now().to_msg()
        arr = PoseArray()
        arr.header.stamp, arr.header.frame_id = stamp, "map"
        markers = MarkerArray()
        for i, p in enumerate(self.people):
            x, y, z, _, q = self.poses[p.name]
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = x, y, z
            pose.orientation = q
            arr.poses.append(pose)
            body = self._marker(stamp, i, Marker.CYLINDER)
            body.pose.position.x, body.pose.position.y, body.pose.position.z = x, y, BODY_HEIGHT / 2
            body.scale.x = body.scale.y = 2 * BODY_RADIUS
            body.scale.z = BODY_HEIGHT
            body.color.r, body.color.g, body.color.b, body.color.a = (*TRUTH, 0.75)
            label = self._marker(stamp, 1000 + i, Marker.TEXT_VIEW_FACING)
            label.ns = "people_names"
            label.pose.position.x, label.pose.position.y, label.pose.position.z = x, y, BODY_HEIGHT + 0.25
            label.scale.z = 0.25
            label.text = p.name
            label.color.r, label.color.g, label.color.b, label.color.a = (*TRUTH, 1.0)
            markers.markers += [body, label]
        self.truth_pub.publish(arr)
        self.marker_pub.publish(markers)

    @staticmethod
    def _marker(stamp, mid: int, kind: int) -> Marker:
        m = Marker()
        m.header.stamp, m.header.frame_id = stamp, "map"
        m.ns, m.id, m.type, m.action = "people", mid, kind, Marker.ADD
        m.pose.orientation.w = 1.0
        return m


def main(args=None) -> None:
    rclpy.init(args=args)
    node = Pedestrians()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
