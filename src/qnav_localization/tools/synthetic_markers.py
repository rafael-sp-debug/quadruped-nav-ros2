"""Smoke-test helper (simulation only): fake the ArUco detector and, optionally, the SLAM map pose.

* Publishes ``/aruco/observations`` by projecting the true marker poses (``office_markers.yaml``) into the
  camera using ``/ground_truth/odom``, with the same noise model the filters assume.
* ``--oracle-tf``: also publishes TF ``map -> odom`` = (ground truth + small noise) * inverse(odom -> base), which
  stands in for slam_toolbox when testing landmark_map in mapping mode.
* ``--drive vx,wz,seconds``: publishes /cmd_vel so the robot sees the markers from different places.
* Logs the position error of the landmarks (/landmarks) and of /localization/pose against the truth.

Run inside the image:  python3 synthetic_markers.py --markers <yaml> [--oracle-tf] [--drive 0.3,0.0,30] --duration 60
"""
import argparse
import math

import numpy as np
import rclpy
import tf2_ros
import yaml
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist, TransformStamped
from nav_msgs.msg import Odometry
from qnav_interfaces.msg import LandmarkArray, MarkerObservation, MarkerObservationArray
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo

from qnav_localization.filters import camera_noise, matrix_to_quat, pose3, quat_to_matrix, wrap, yaw_of
from qnav_localization.ros_utils import pose_to_matrix, transform_to_matrix


def marker_pose(x, y, z, yaw):
    n = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    down = np.array([0, 0, -1.0])
    t = np.eye(4)
    t[:3, 0], t[:3, 1], t[:3, 2], t[:3, 3] = np.cross(down, n), down, n, [x, y, z]
    return t


class Synth(Node):
    def __init__(self, a):
        super().__init__("synthetic_markers")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.a = a
        self.rng = np.random.default_rng(5)
        self.markers = {int(m["id"]): marker_pose(m["x"], m["y"], m["z"], m["yaw"])
                        for m in yaml.safe_load(open(a.markers))["markers"]}
        self.k = None
        self.truth = None
        self.buf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.buf, self)
        self.tfb = tf2_ros.TransformBroadcaster(self)
        self.pub = self.create_publisher(MarkerObservationArray, "/aruco/observations", 10)
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(CameraInfo, "/front_camera/camera_info", lambda m: setattr(self, "k", m.k), 1)
        self.create_subscription(Odometry, "/ground_truth/odom", self.on_truth, 20)
        self.lm = {}
        self.create_subscription(LandmarkArray, "/landmarks", self.on_lm, 5)
        self.fused = None
        self.create_subscription(PoseWithCovarianceStamped, "/localization/pose", lambda m: setattr(self, "fused", m), 5)
        self.t0 = self.get_clock().now()
        self.create_timer(0.2, self.observe)
        self.create_timer(1.0, self.report)
        self.create_timer(0.1, self.drive)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        self.seeded = False
        self.amcl_pub = self.create_publisher(PoseWithCovarianceStamped, "/amcl_pose", 5)
        if a.bad_amcl:
            self.create_timer(0.5, self.fake_amcl)
        self.last_obs_stamp = None

    def elapsed(self):
        return (self.get_clock().now() - self.t0).nanoseconds * 1e-9

    def on_truth(self, m):
        self.truth = m
        if not self.a.oracle_tf:
            return
        try:
            tf = self.buf.lookup_transform("odom", "base_footprint", Time.from_msg(m.header.stamp))
        except tf2_ros.TransformException:
            return
        t_odom_base = transform_to_matrix(tf.transform)
        t_map_base = pose_to_matrix(m.pose.pose)
        # slam-like pose: truth with a few cm of noise
        t_map_base = pose3(*(t_map_base[:2, 3] + self.rng.normal(0, 0.03, 2)), 0.0,
                           yaw_of(t_map_base[:3, :3]) + self.rng.normal(0, 0.01))
        t = t_map_base @ np.linalg.inv(t_odom_base)
        out = TransformStamped()
        out.header.stamp, out.header.frame_id, out.child_frame_id = m.header.stamp, "map", "odom"
        out.transform.translation.x, out.transform.translation.y = float(t[0, 3]), float(t[1, 3])
        q = matrix_to_quat(t[:3, :3])
        out.transform.rotation.x, out.transform.rotation.y, out.transform.rotation.z, out.transform.rotation.w = q
        self.tfb.sendTransform(out)

    def fake_amcl(self):
        """A lost AMCL: after --bad-amcl seconds it reports the truth shifted by 3 m, with a tight covariance."""
        if self.truth is None or self.elapsed() < self.a.bad_amcl:
            return
        m = PoseWithCovarianceStamped()
        m.header.stamp, m.header.frame_id = self.truth.header.stamp, "map"
        m.pose.pose = self.truth.pose.pose
        m.pose.pose.position.x += 3.0
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.05 ** 2
        cov[35] = 0.03 ** 2
        m.pose.covariance = cov
        self.amcl_pub.publish(m)

    def seed_offset(self):
        """Publish /initialpose = truth + (0.5 m, 10 deg) once, as a user dropping a wrong pose in RViz."""
        t = pose_to_matrix(self.truth.pose.pose)
        yaw = yaw_of(t[:3, :3]) + math.radians(10)
        m = PoseWithCovarianceStamped()
        m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), "map"
        m.pose.pose.position.x = float(t[0, 3] + 0.5 * math.cos(0.5))
        m.pose.pose.position.y = float(t[1, 3] + 0.5 * math.sin(0.5))
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.5 ** 2
        cov[35] = 0.2 ** 2
        m.pose.covariance = cov
        self.init_pub.publish(m)
        self.seeded = True
        print("seeded /initialpose with a 0.5 m / 10 deg offset", flush=True)

    def drive(self):
        if self.a.offset and not self.seeded and self.truth is not None and self.elapsed() > 3.0:
            self.seed_offset()
        if not self.a.drive:
            return
        vx, wz, secs = self.a.drive
        w = Twist()
        if self.elapsed() < secs:
            w.linear.x, w.angular.z = vx, wz
        self.cmd.publish(w)

    def observe(self):
        if self.truth is None or self.k is None:
            return
        try:
            tf = self.buf.lookup_transform("base_footprint", "front_camera_optical_frame", Time())
        except tf2_ros.TransformException:
            return
        # the ground-truth pose is the body; base_footprint is the floor point under it: same x, y, yaw
        t_truth = pose_to_matrix(self.truth.pose.pose)
        t_map_cam = pose3(t_truth[0, 3], t_truth[1, 3], 0.0, yaw_of(t_truth[:3, :3])) @ transform_to_matrix(tf.transform)
        arr = MarkerObservationArray()
        arr.header.stamp, arr.header.frame_id = self.truth.header.stamp, "front_camera_optical_frame"
        fx, fy, cx, cy = self.k[0], self.k[4], self.k[2], self.k[5]
        for i, t_map_m in self.markers.items():
            t_cm = np.linalg.inv(t_map_cam) @ t_map_m
            p = t_cm[:3, 3]
            d = float(np.linalg.norm(p))
            if p[2] < 0.3 or d > 7.0:
                continue
            u, v = fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy
            if not (40 < u < 1240 and 40 < v < 760):
                continue
            cosang = float(-(t_cm[:3, 2] @ p) / d)             # marker normal vs ray back to the camera
            if cosang < math.cos(math.radians(70)):
                continue
            ang = math.acos(min(1.0, cosang))
            r = camera_noise(d, ang)
            t_cm = t_cm.copy()
            t_cm[:3, 3] += self.rng.multivariate_normal(np.zeros(3), r[:3, :3])
            dyaw = self.rng.normal(0, math.sqrt(r[3, 3]))
            c, s = math.cos(dyaw), math.sin(dyaw)
            t_cm[:3, :3] = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) @ t_cm[:3, :3]
            o = MarkerObservation()
            o.id, o.size, o.distance, o.view_angle = i, 0.2, d, ang
            o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = (float(x) for x in t_cm[:3, 3])
            q = matrix_to_quat(t_cm[:3, :3])
            o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z, \
                o.pose.pose.orientation.w = q
            arr.markers.append(o)
        if arr.markers:
            self.pub.publish(arr)

    def on_lm(self, m):
        self.lm = {l.id: l for l in m.landmarks}

    def report(self):
        errs = []
        for i, l in sorted(self.lm.items()):
            t = self.markers.get(i)
            if t is None:
                continue
            sig = math.sqrt(max(np.linalg.eigvalsh(np.array(l.covariance).reshape(4, 4)[:2, :2])))
            errs.append((i, l.observations, math.hypot(l.x - t[0, 3], l.y - t[1, 3]), sig))
        line = f"t={self.elapsed():5.1f} landmarks={len(errs)}"
        if errs:
            line += f" mean_err={np.mean([e[2] for e in errs]) * 100:.1f}cm mean_sigma={np.mean([e[3] for e in errs]) * 100:.1f}cm n_obs_total={sum(e[1] for e in errs)}"
        if self.fused is not None and self.truth is not None:
            f, g = self.fused.pose.pose, self.truth.pose.pose
            yf = yaw_of(quat_to_matrix(f.orientation.x, f.orientation.y, f.orientation.z, f.orientation.w))
            yg = yaw_of(quat_to_matrix(g.orientation.x, g.orientation.y, g.orientation.z, g.orientation.w))
            line += (f" | fused_err={math.hypot(f.position.x - g.position.x, f.position.y - g.position.y) * 100:.1f}cm"
                     f" yaw_err={math.degrees(wrap(yf - yg)):.2f}deg")
        print(line, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--markers", required=True)
    p.add_argument("--oracle-tf", action="store_true")
    p.add_argument("--bad-amcl", type=float, default=0.0, help="after this many s publish a 3 m wrong /amcl_pose")
    p.add_argument("--offset", action="store_true", help="seed /initialpose 0.5 m / 10 deg off the truth")
    p.add_argument("--drive", type=lambda s: tuple(float(v) for v in s.split(",")))
    p.add_argument("--duration", type=float, default=60.0)
    a = p.parse_args()
    rclpy.init()
    n = Synth(a)
    while rclpy.ok() and n.elapsed() < a.duration:
        rclpy.spin_once(n, timeout_sec=0.1)
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
