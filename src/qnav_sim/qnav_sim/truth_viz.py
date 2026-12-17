"""Show what the localiser believes next to what really happened (simulation only).

Gazebo knows the exact pose of the robot; the robot does not. This node draws both in RViz, in the map
frame (== Gazebo world frame):

* ``viz/truth_path``     - the simulator's exact trajectory (black),
* ``viz/odom_path``      - odometry alone, anchored to the true start pose (violet): how far dead reckoning drifts,
* ``viz/estimate_path``  - the fused estimate from ``localization/pose`` (green),
* ``viz/uncertainty``    - the fused estimate's 95 % position ellipse and heading wedge, a red line from the
  estimate to the true pose, and a short label: the real error next to the error the filter expects, and how
  many LiDAR / ArUco corrections the filter has applied since this node started,
* ``viz/headings``       - one arrow per pose showing where the robot really looks (black), where odometry alone says
  it looks (violet) and where the fused estimate says it looks (green),
* ``viz/aruco_overlay``  - the mapped ArUco markers, drawn flat and enlarged, and on top of each one in view the spot
  where the camera sighting puts it according to odometry alone (violet) and to the fused estimate (green). The green
  square sliding onto the mapped marker is the correction; the gap left by the violet one is the odometry drift.

When the Kalman filter corrects with a LiDAR match or an ArUco marker the ellipse visibly shrinks; when it only
predicts from odometry the ellipse grows. Each ArUco correction also draws the ellipse outline opaque for a second.
If the black dot stays inside the ellipse, the filter is honest about its uncertainty (consistent); if it falls
outside, the filter is over-confident.
"""
from __future__ import annotations

import json
import math
from collections import deque

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import Point, PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry, Path
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from qnav_interfaces.msg import LandmarkArray, MarkerObservationArray
from qnav_sim.tag_overlay import black_cells, quat_matrix, square, tag_bits, tag_in_base
from qnav_sim.uncertainty import cov_ellipse, expected_error, inside_ellipse

TRUTH = (0.067, 0.094, 0.153)      # near black
ODOM = (0.486, 0.227, 0.929)       # violet
ESTIMATE = (0.086, 0.639, 0.290)   # green
ERROR = (0.84, 0.15, 0.16)         # red


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def se2(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def planar(m: np.ndarray) -> tuple[float, float, float]:
    return float(m[0, 2]), float(m[1, 2]), math.atan2(m[1, 0], m[0, 0])


class TruthViz(Node):
    def __init__(self) -> None:
        super().__init__("truth_viz")
        self.declare_parameter("frame", "map", ParameterDescriptor(description="Frame of every published marker/path"))
        self.declare_parameter("path_spacing", 0.05, ParameterDescriptor(description="Metres between stored path points"))
        self.declare_parameter("max_path_points", 20000, ParameterDescriptor(description="Oldest path points are dropped beyond this"))
        self.declare_parameter("rate", 10.0, ParameterDescriptor(description="Publish rate in Hz"))
        self.declare_parameter("flash_duration", 1.0, ParameterDescriptor(
            description="Seconds the ellipse outline stays opaque after an ArUco correction"))
        self.declare_parameter("base_frame", "base_footprint", ParameterDescriptor(description="Robot frame the sightings are expressed in"))
        self.declare_parameter("arrow_length", 1.0, ParameterDescriptor(description="Length of the heading arrows (m)"))
        self.declare_parameter("tag_size", 0.5, ParameterDescriptor(
            description="Side of the drawn ArUco markers (m); larger than the printed ones so they can be seen"))
        self.declare_parameter("sighting_hold", 1.0, ParameterDescriptor(
            description="Seconds a sighting stays on screen after the camera last saw the marker"))
        self.base_frame = self.get_parameter("base_frame").value
        self.arrow_length = float(self.get_parameter("arrow_length").value)
        self.tag_size = float(self.get_parameter("tag_size").value)
        self.hold_s = float(self.get_parameter("sighting_hold").value)
        self.flash_s = float(self.get_parameter("flash_duration").value)
        self.frame = self.get_parameter("frame").value
        self.spacing = float(self.get_parameter("path_spacing").value)
        self.max_points = int(self.get_parameter("max_path_points").value)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pubs = {k: self.create_publisher(Path, f"viz/{k}_path", latched) for k in ("truth", "odom", "estimate")}
        self.pub_unc = self.create_publisher(MarkerArray, "viz/uncertainty", 10)
        self.pub_head = self.create_publisher(MarkerArray, "viz/headings", 10)
        self.pub_tags = self.create_publisher(MarkerArray, "viz/aruco_overlay", 10)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.odom_hist = deque(maxlen=200)   # (stamp ns, odom pose as SE(2)), to look back to when an image was taken
        self.landmarks = {}        # id -> (x, y, yaw) on the map
        self.sightings = {}        # id -> (stamp ns, marker pose in the odom frame as SE(2))
        self.map_odom = None       # map <- odom according to the latest estimate
        self.paths = {k: Path() for k in self.pubs}
        self.truth = None          # (x, y, yaw), stamp
        self.estimate = None       # PoseWithCovarianceStamped
        self.align = None          # map <- odom, fixed at the first odometry message
        self.base = None           # (amcl_used, marker_used) in the first stats message: counts start from there
        self.counts = (0, 0)       # corrections applied since this node started: (LiDAR, ArUco)
        self.last_marker = None    # last marker_used seen
        self.flash_until = None    # clock time until which the ellipse outline is drawn opaque
        self.create_subscription(Odometry, "ground_truth/odom", self.on_truth, 50)
        self.create_subscription(Odometry, "odom", self.on_odom, 50)
        self.create_subscription(PoseWithCovarianceStamped, "localization/pose", self.on_estimate, 10)
        self.create_subscription(String, "localization/stats", self.on_stats, 10)
        self.create_subscription(LandmarkArray, "landmarks", self.on_landmarks, 10)
        self.create_subscription(MarkerObservationArray, "aruco/observations", self.on_sightings, 10)
        self.create_timer(1.0 / float(self.get_parameter("rate").value), self.publish)

    # ------------------------------------------------------------------------------------- inputs
    def append(self, key: str, x: float, y: float, yaw: float, stamp) -> None:
        path = self.paths[key]
        if path.poses:
            last = path.poses[-1].pose.position
            if math.hypot(x - last.x, y - last.y) < self.spacing:
                return
        p = PoseStamped()
        p.header.frame_id, p.header.stamp = self.frame, stamp
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        path.poses.append(p)
        if len(path.poses) > self.max_points:
            del path.poses[: len(path.poses) - self.max_points]

    def on_truth(self, msg: Odometry) -> None:
        p = msg.pose.pose
        self.truth = (p.position.x, p.position.y, yaw_of(p.orientation))
        self.append("truth", *self.truth, msg.header.stamp)

    def on_odom(self, msg: Odometry) -> None:
        if self.truth is None:
            return
        p = msg.pose.pose
        odom = se2(p.position.x, p.position.y, yaw_of(p.orientation))
        self.odom_hist.append((Time.from_msg(msg.header.stamp).nanoseconds, odom))
        if self.align is None:
            self.align = se2(*self.truth) @ np.linalg.inv(odom)
        m = self.align @ odom
        self.append("odom", m[0, 2], m[1, 2], math.atan2(m[1, 0], m[0, 0]), msg.header.stamp)

    def odom_at(self, stamp) -> np.ndarray | None:
        """Odometry pose closest in time to `stamp`."""
        if not self.odom_hist:
            return None
        t = Time.from_msg(stamp).nanoseconds
        return min(self.odom_hist, key=lambda h: abs(h[0] - t))[1]

    def on_estimate(self, msg: PoseWithCovarianceStamped) -> None:
        self.estimate = msg
        p = msg.pose.pose
        odom = self.odom_at(msg.header.stamp)
        if odom is not None:
            self.map_odom = se2(p.position.x, p.position.y, yaw_of(p.orientation)) @ np.linalg.inv(odom)
        self.append("estimate", p.position.x, p.position.y, yaw_of(p.orientation), msg.header.stamp)

    def on_landmarks(self, msg: LandmarkArray) -> None:
        self.landmarks = {lm.id: (lm.x, lm.y, lm.yaw) for lm in msg.landmarks}

    def on_sightings(self, msg: MarkerObservationArray) -> None:
        odom = self.odom_at(msg.header.stamp)
        if odom is None or not msg.markers:
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, msg.header.frame_id, Time()).transform
        except tf2_ros.TransformException as exc:
            self.get_logger().warning(f"camera pose unavailable: {exc}", throttle_duration_sec=10.0)
            return
        q, t = tf.rotation, tf.translation
        r_cam, t_cam = quat_matrix(q.x, q.y, q.z, q.w), [t.x, t.y, t.z]
        for obs in msg.markers:
            p, q = obs.pose.pose.position, obs.pose.pose.orientation
            rel = tag_in_base(r_cam, t_cam, quat_matrix(q.x, q.y, q.z, q.w), [p.x, p.y, p.z])
            # kept in the odom frame: later corrections of map <- odom then move the drawn marker too
            self.sightings[obs.id] = (Time.from_msg(msg.header.stamp).nanoseconds, odom @ se2(*rel))

    def on_stats(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            amcl, marker = int(d["amcl_used"]), int(d["marker_used"])
        except (ValueError, KeyError, TypeError) as exc:
            self.get_logger().warning(f"ignoring malformed localization/stats: {exc!r}", throttle_duration_sec=10.0)
            return
        if self.base is None:
            self.base = (amcl, marker)
        elif marker > self.last_marker:
            self.flash_until = self.get_clock().now() + Duration(seconds=self.flash_s)
        self.last_marker = marker
        self.counts = (amcl - self.base[0], marker - self.base[1])

    # ------------------------------------------------------------------------------------ outputs
    def publish(self) -> None:
        now = self.get_clock().now().to_msg()
        for key, pub in self.pubs.items():
            path = self.paths[key]
            path.header.frame_id, path.header.stamp = self.frame, now
            pub.publish(path)
        if self.estimate is not None:
            self.pub_unc.publish(self.uncertainty_markers(now))
        self.pub_head.publish(self.heading_markers(now))
        self.pub_tags.publish(self.tag_markers(now))

    def marker(self, mid: int, kind: int, colour, alpha: float, now, ns: str = "uncertainty") -> Marker:
        m = Marker()
        m.header.frame_id, m.header.stamp = self.frame, now
        m.ns, m.id, m.type, m.action = ns, mid, kind, Marker.ADD
        m.color.r, m.color.g, m.color.b = colour
        m.color.a = alpha
        m.pose.orientation.w = 1.0
        return m

    def heading_markers(self, now) -> MarkerArray:
        """Arrows from each pose towards where it looks. Truth is the widest and lowest, so it frames the green one."""
        poses = []
        if self.align is not None and self.odom_hist:
            poses.append((0, ODOM, planar(self.align @ self.odom_hist[-1][1]), 0.07, 0.06))
        if self.truth is not None:
            poses.append((1, TRUTH, self.truth, 0.11, 0.08))
        if self.estimate is not None:
            p = self.estimate.pose.pose
            poses.append((2, ESTIMATE, (p.position.x, p.position.y, yaw_of(p.orientation)), 0.05, 0.16))
        out = MarkerArray()
        for mid, colour, (x, y, yaw), width, z in poses:
            m = self.marker(mid, Marker.ARROW, colour, 1.0, now, "headings")
            m.points = [Point(x=x, y=y, z=z), Point(x=x + self.arrow_length * math.cos(yaw),
                                                    y=y + self.arrow_length * math.sin(yaw), z=z)]
            m.scale.x, m.scale.y, m.scale.z = width, 2.4 * width, 0.25      # shaft, head width, head length
            out.markers.append(m)
        return out

    def tag_markers(self, now) -> MarkerArray:
        out = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        out.markers.append(clear)

        def place(m: Marker, pose, z: float) -> Marker:
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(pose[0]), float(pose[1]), z
            m.pose.orientation.z, m.pose.orientation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
            out.markers.append(m)
            return m

        for i, pose in self.landmarks.items():
            plate = place(self.marker(i, Marker.CUBE, (1.0, 1.0, 1.0), 1.0, now, "mapped_plate"), pose, 0.05)
            plate.scale.x = plate.scale.y = 1.25 * self.tag_size
            plate.scale.z = 0.01
            bits = tag_bits(i)
            cells = place(self.marker(i, Marker.CUBE_LIST, TRUTH, 1.0, now, "mapped_tag"), pose, 0.06)
            cells.scale.x = cells.scale.y = self.tag_size / bits.shape[0]
            cells.scale.z = 0.01
            cells.points = [Point(x=u, y=v, z=0.0) for u, v in black_cells(bits, self.tag_size)]

        t = self.get_clock().now().nanoseconds
        for i, (stamp, odom_tag) in self.sightings.items():
            if t - stamp > self.hold_s * 1e9 or i not in self.landmarks:
                continue
            for name, colour, frame, z in (("odom", ODOM, self.align, 0.10), ("estimate", ESTIMATE, self.map_odom, 0.12)):
                if frame is None:
                    continue
                pose = planar(frame @ odom_tag)
                fill = place(self.marker(i, Marker.CUBE, colour, 0.35, now, f"seen_{name}_fill"), pose, z)
                fill.scale.x = fill.scale.y = 1.25 * self.tag_size
                fill.scale.z = 0.01
                edge = place(self.marker(i, Marker.LINE_STRIP, colour, 1.0, now, f"seen_{name}_edge"), pose, z + 0.01)
                edge.scale.x = 0.05
                edge.points = [Point(x=u, y=v, z=0.0) for u, v in square(1.25 * self.tag_size)]
            if self.estimate is not None:
                p = self.estimate.pose.pose.position
                sight = self.marker(i, Marker.LINE_LIST, ESTIMATE, 0.6, now, "sight_line")
                sight.scale.x = 0.02
                sight.points = [Point(x=p.x, y=p.y, z=0.09), Point(x=pose[0], y=pose[1], z=0.09)]
                out.markers.append(sight)
        return out

    def uncertainty_markers(self, now) -> MarkerArray:
        p = self.estimate.pose.pose
        c = np.array(self.estimate.pose.covariance).reshape(6, 6)
        cov_xy = c[:2, :2]
        x, y, yaw = p.position.x, p.position.y, yaw_of(p.orientation)
        out = MarkerArray()

        major, minor, angle = cov_ellipse(cov_xy)
        e = self.marker(0, Marker.CYLINDER, ESTIMATE, 0.35, now)
        e.pose.position.x, e.pose.position.y, e.pose.position.z = x, y, 0.02
        e.pose.orientation.z, e.pose.orientation.w = math.sin(angle / 2), math.cos(angle / 2)
        e.scale.x, e.scale.y, e.scale.z = max(major, 0.02), max(minor, 0.02), 0.01
        out.markers.append(e)

        flashing = self.flash_until is not None and self.get_clock().now() < self.flash_until
        ring = self.marker(5, Marker.LINE_STRIP, ESTIMATE, 1.0 if flashing else 0.35, now)
        ring.scale.x = 0.04 if flashing else 0.02
        ca, sa = math.cos(angle), math.sin(angle)
        for k in range(49):
            t = 2 * math.pi * k / 48
            u, v = 0.5 * max(major, 0.02) * math.cos(t), 0.5 * max(minor, 0.02) * math.sin(t)
            ring.points.append(Point(x=x + ca * u - sa * v, y=y + sa * u + ca * v, z=0.03))
        out.markers.append(ring)

        # heading: a wedge spanning +-2 sigma of yaw, 0.8 m long
        w = self.marker(1, Marker.TRIANGLE_LIST, ESTIMATE, 0.45, now)
        w.scale.x = w.scale.y = w.scale.z = 1.0
        s_yaw = min(2 * math.sqrt(max(c[5, 5], 0.0)), math.pi * 0.9)
        steps = 12
        for i in range(steps):
            a0 = yaw - s_yaw + 2 * s_yaw * i / steps
            a1 = yaw - s_yaw + 2 * s_yaw * (i + 1) / steps
            w.points += [Point(x=x, y=y, z=0.03),
                         Point(x=x + 0.8 * math.cos(a0), y=y + 0.8 * math.sin(a0), z=0.03),
                         Point(x=x + 0.8 * math.cos(a1), y=y + 0.8 * math.sin(a1), z=0.03)]
        out.markers.append(w)

        if self.truth is not None:
            tx, ty, _ = self.truth
            dot = self.marker(2, Marker.SPHERE, TRUTH, 1.0, now)
            dot.pose.position.x, dot.pose.position.y, dot.pose.position.z = tx, ty, 0.05
            dot.scale.x = dot.scale.y = dot.scale.z = 0.12
            out.markers.append(dot)
            line = self.marker(3, Marker.LINE_LIST, ERROR, 1.0, now)
            line.scale.x = 0.03
            line.points = [Point(x=x, y=y, z=0.05), Point(x=tx, y=ty, z=0.05)]
            out.markers.append(line)
            err = np.array([tx - x, ty - y])
            expected = expected_error(cov_xy)
            ok = inside_ellipse(err, cov_xy)
            label = self.marker(4, Marker.TEXT_VIEW_FACING, (0.1, 0.1, 0.1), 1.0, now, "label")
            label.pose.position.x, label.pose.position.y, label.pose.position.z = x, y + 2.3, 0.5
            label.scale.z = 0.2
            # one fact per line: RViz draws very wide spaces, so long lines would leave the view
            label.text = (f"error: {100 * float(np.hypot(*err)):.0f} cm{'' if ok else ' (outside 95%)'}\n"
                          f"expected: {100 * expected:.0f} cm\n"
                          f"ArUco fixes: {self.counts[1]}\nLiDAR fixes: {self.counts[0]}")
            out.markers.append(label)
        return out


def main() -> None:
    rclpy.init()
    node = TruthViz()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
