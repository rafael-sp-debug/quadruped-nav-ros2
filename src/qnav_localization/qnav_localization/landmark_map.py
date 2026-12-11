"""landmark_map: keeps a Kalman filter per ArUco marker and publishes where the markers are on the map.

Why a filter per marker instead of surveying them by hand: every time the robot sees a marker it gets a new,
noisy measurement of the marker's map pose (robot pose x camera pose x marker pose in the image). The
markers never move, so averaging the measurements in a Kalman filter shrinks the uncertainty with every
sighting and gives each marker a covariance that downstream nodes (pose_fusion) use to decide how much to
trust it.

Two modes (plus a survey workflow built on the second):

* ``mapping``: the robot pose comes from TF ``map -> base_footprint`` (slam_toolbox). Markers are discovered and
  saved to a YAML file.
* ``localization``: the saved YAML is loaded and the markers keep being refined, using AMCL as a robot pose
  source that is independent of the markers themselves (using the fused pose would feed the markers' own
  errors back into the markers).

Survey on an existing map (the recommended way to get markers in the *same frame as the occupancy map*):
run ``mode:=localization`` with a ``landmarks_file`` that does not exist yet, so it starts empty, and drive
the robot around while AMCL localises it on the map. Markers are learned from AMCL poses, so they live in
the map's own frame. Then call ``~/save``: it writes ``refined_file`` (default ``<file>_refined.yaml``), or
``landmarks_file`` itself when ``survey:=true`` (also written on shutdown). Without ``survey`` the loaded
file is never overwritten.

Markers learned while mapping with slam_toolbox (``robot_pose_source:=tf``) are in the SLAM frame, which
can be rotated a few degrees against the world and whose pose drifts between loop closures. ``tf_pose_std``
therefore defaults to a deliberately honest [0.10, 0.10, 0.03] (m, m, rad): trusting SLAM to 5 cm would
give markers a sigma of 1-4 cm while they are really 10-70 cm off, and pose_fusion would then trust them.
"""
from __future__ import annotations

import collections
import math
import os
from typing import Optional

import numpy as np
import rclpy
import tf2_ros
import yaml
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from qnav_interfaces.msg import Landmark, LandmarkArray, MarkerObservationArray
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker, MarkerArray

from .filters import LandmarkKF, camera_noise, observation_in_map
from .ros_utils import cov6_to_3, planar, planar_to_matrix, pose_to_matrix, se2_to_planar, transform_to_matrix, yaw_quat


def sigma_colour(sigma: float) -> tuple[float, float, float]:
    """Green below 5 cm, amber below 15 cm, red above."""
    if sigma < 0.05:
        return (0.1, 0.8, 0.2)
    if sigma < 0.15:
        return (1.0, 0.75, 0.0)
    return (0.9, 0.1, 0.1)


class LandmarkMap(Node):
    def __init__(self) -> None:
        super().__init__("landmark_map")
        d = self.declare_parameter
        d("mode", "localization")                       # mapping | localization
        d("landmarks_file", "landmarks.yaml")           # loaded (localization); written on shutdown / ~/save in mapping
        d("survey", False)                              # localization: ~/save and shutdown write landmarks_file itself
        d("refined_file", "")                           # localization: where ~/save writes ("" -> <file>_refined.yaml)
        d("odom_frame", "odom")
        d("amcl_cov_floor", [0.05, 0.05, 0.03])         # std floor (m, m, rad): AMCL is often over-confident
        d("min_obs_interval", 0.5)                      # s: at most one update per marker in this time
        d("meas_floor", [0.02, 0.02, 0.02, 0.0175])     # std floor of a marker measurement (x, y, z m; yaw rad)
        d("landmark_floor_std", 0.01)                   # a landmark's std never drops below this (m / rad)
        d("robot_pose_source", "amcl")                  # tf | amcl
        d("tf_pose_std", [0.10, 0.10, 0.03])            # x, y (m), yaw (rad) std assumed for the tf pose
        d("map_frame", "map")
        d("base_frame", "base_footprint")
        d("max_pose_age", 0.2)                          # s between sighting and robot pose
        d("min_sightings", 3)                           # sightings before a marker is published as usable
        d("max_yaw_rate", 0.6)                          # rad/s: skip sightings while turning faster
        d("gate", 16.27)                                # chi-square 4 dof, 99.7 %
        d("publish_rate", 2.0)
        g = lambda n: self.get_parameter(n).value       # noqa: E731
        self.mode = g("mode")
        self.source = g("robot_pose_source")
        if self.mode not in ("mapping", "localization"):
            raise ValueError(f"mode must be mapping or localization, got {self.mode!r}")
        if self.source not in ("tf", "amcl"):
            raise ValueError(f"robot_pose_source must be tf or amcl, got {self.source!r}")
        self.file = g("landmarks_file")
        self.map_frame, self.base_frame = g("map_frame"), g("base_frame")
        self.max_age = float(g("max_pose_age"))
        self.min_sightings = int(g("min_sightings"))
        self.max_yaw_rate = float(g("max_yaw_rate"))
        self.gate = float(g("gate"))
        std = list(g("tf_pose_std"))
        if len(std) != 3:
            raise ValueError("tf_pose_std needs 3 values: x, y, yaw")
        self.tf_cov = np.diag(np.square(std))
        self.odom_frame = g("odom_frame")
        self.amcl_floor = np.square(np.asarray(g("amcl_cov_floor"), float))
        self.min_interval = float(g("min_obs_interval"))
        self.meas_floor = np.square(np.asarray(g("meas_floor"), float))
        self.lm_floor = float(g("landmark_floor_std"))
        if self.amcl_floor.shape != (3,) or self.meas_floor.shape != (4,):
            raise ValueError("amcl_cov_floor needs 3 values and meas_floor needs 4")
        self.survey = bool(g("survey"))
        self.refined_file = g("refined_file") or (os.path.splitext(self.file)[0] + "_refined.yaml")
        self.last_update: dict[int, Time] = {}

        self.kfs: dict[int, LandmarkKF] = {}
        self.stats = collections.Counter()
        self.amcl: collections.deque = collections.deque(maxlen=50)
        self.yaw_rate = 0.0
        self.dirty = False
        self.published_usable: set[int] = set()
        if self.mode == "localization":
            self.load()

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.pub_lm = self.create_publisher(LandmarkArray, "landmarks", 10)
        self.pub_viz = self.create_publisher(MarkerArray, "landmarks/markers", 10)
        self.create_subscription(MarkerObservationArray, "aruco/observations", self.on_observations, 10)
        self.create_subscription(Odometry, "odom", self.on_odom, 20)
        if self.source == "amcl":
            self.create_subscription(PoseWithCovarianceStamped, "amcl_pose", self.on_amcl, 10)
        self.create_service(Trigger, "~/save", self.on_save)
        self.create_timer(1.0 / float(g("publish_rate")), self.publish)
        self.get_logger().info(f"mode={self.mode} pose source={self.source} file={self.file} "
                               f"loaded={len(self.kfs)} markers")

    # ------------------------------------------------------------------------------------- inputs
    def on_odom(self, msg: Odometry) -> None:
        self.yaw_rate = msg.twist.twist.angular.z

    def on_amcl(self, msg: PoseWithCovarianceStamped) -> None:
        self.amcl.append(msg)

    def robot_pose(self, stamp: Time) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """(x, y, yaw) of base_footprint on the map and its 3x3 covariance at the sighting time, or None."""
        if self.source == "tf":
            try:
                tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, stamp)
            except tf2_ros.ExtrapolationException:
                # the sighting is a hair newer than the latest pose: use the latest one if it is recent enough
                try:
                    tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
                except tf2_ros.TransformException as e:
                    return self.no_pose(e)
                age = abs((Time.from_msg(tf.header.stamp) - stamp).nanoseconds) * 1e-9
                if age > self.max_age:
                    self.stats["pose_too_old"] += 1
                    return None
            except tf2_ros.TransformException as e:
                return self.no_pose(e)
            return planar(transform_to_matrix(tf.transform)), self.tf_cov
        if not self.amcl:
            self.stats["no_robot_pose"] += 1
            return None
        best = min(self.amcl, key=lambda m: abs((Time.from_msg(m.header.stamp) - stamp).nanoseconds))
        a_stamp = Time.from_msg(best.header.stamp)
        age = abs((a_stamp - stamp).nanoseconds) * 1e-9
        if age > self.max_age:
            self.stats["pose_too_old"] += 1
            return None
        # AMCL's pose belongs to its own stamp: carry it to the sighting time with the odometry in between
        o_a, o_s = self.odom_at(a_stamp), self.odom_at(stamp)
        if o_a is None or o_s is None:
            return None
        pose = planar_to_matrix(planar(pose_to_matrix(best.pose.pose))) @ (np.linalg.inv(o_a) @ o_s)
        cov = cov6_to_3(best.pose.covariance).copy()
        for i in range(3):
            cov[i, i] = max(cov[i, i], self.amcl_floor[i])
        return se2_to_planar(pose), cov

    def odom_at(self, stamp: Time) -> Optional[np.ndarray]:
        """SE(2) odom->base at `stamp` (latest if the stamp is a hair in the future), None if unavailable."""
        try:
            try:
                tf = self.tf_buffer.lookup_transform(self.odom_frame, self.base_frame, stamp)
            except tf2_ros.ExtrapolationException:
                tf = self.tf_buffer.lookup_transform(self.odom_frame, self.base_frame, Time())
        except tf2_ros.TransformException as e:
            self.no_pose(e)
            return None
        return planar_to_matrix(planar(transform_to_matrix(tf.transform)))

    def no_pose(self, err: Exception) -> None:
        self.stats["no_robot_pose"] += 1
        self.get_logger().warning(f"no {self.map_frame}->{self.base_frame} at sighting time: {err}",
                                  throttle_duration_sec=5.0)
        return None

    # ------------------------------------------------------------------------------------ updates
    def on_observations(self, msg: MarkerObservationArray) -> None:
        if not msg.markers:
            return
        if abs(self.yaw_rate) > self.max_yaw_rate:
            self.stats["skipped_turning"] += len(msg.markers)
            return
        stamp = Time.from_msg(msg.header.stamp)
        robot = self.robot_pose(stamp)
        if robot is None:
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, msg.header.frame_id, Time())
        except tf2_ros.TransformException as e:
            self.get_logger().warning(f"camera extrinsic unavailable: {e}", throttle_duration_sec=5.0)
            self.stats["no_extrinsic"] += 1
            return
        t_base_cam = transform_to_matrix(tf.transform)
        for obs in msg.markers:
            last = self.last_update.get(obs.id)
            if last is not None and (stamp - last).nanoseconds * 1e-9 < self.min_interval:
                self.stats["rate_limited"] += 1       # consecutive frames share errors: not independent
                continue
            self.last_update[obs.id] = stamp
            t_cam_marker = pose_to_matrix(obs.pose.pose)
            r_cam = camera_noise(obs.distance, obs.view_angle)
            z, r = observation_in_map(robot[0], t_base_cam, t_cam_marker, robot[1], r_cam)
            r = r + np.diag(np.maximum(self.meas_floor - np.diag(r), 0.0))
            kf = self.kfs.get(obs.id)
            if kf is None:
                self.kfs[obs.id] = LandmarkKF.first(z, r)
                self.kfs[obs.id].floor_std = self.lm_floor
                self.dirty = True
                self.get_logger().info(f"new marker {obs.id} at ({z[0]:.2f}, {z[1]:.2f})")
            elif kf.update(z, r, self.gate):
                self.stats["updates"] += 1
                if kf.observations == self.min_sightings:
                    self.dirty = True
            else:
                self.stats["rejected"] += 1
        if self.dirty:
            self.publish()

    # ----------------------------------------------------------------------------------- outputs
    def usable(self) -> dict[int, LandmarkKF]:
        return {i: k for i, k in self.kfs.items() if k.observations >= self.min_sightings or k.fixed}

    def publish(self) -> None:
        self.dirty = False
        usable = self.usable()
        self.published_usable = set(usable)
        now = self.get_clock().now().to_msg()
        arr = LandmarkArray()
        arr.header.stamp, arr.header.frame_id = now, self.map_frame
        viz = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        viz.markers.append(clear)
        for i, kf in sorted(usable.items()):
            lm = Landmark()
            lm.id = int(i)
            lm.x, lm.y, lm.z, lm.yaw = (float(v) for v in kf.mean)
            lm.covariance = [float(v) for v in kf.cov.flatten()]
            lm.observations = int(kf.observations)
            lm.fixed = bool(kf.fixed)
            arr.landmarks.append(lm)
            viz.markers.extend(self.markers_for(i, kf, now))
        self.pub_lm.publish(arr)
        self.pub_viz.publish(viz)

    def markers_for(self, i: int, kf: LandmarkKF, stamp) -> list[Marker]:
        sigma = kf.sigma_xy()
        r, g, b = sigma_colour(sigma)
        x, y, z, yaw = kf.mean
        out = []

        def base(mid: int, kind: int) -> Marker:
            m = Marker()
            m.header.stamp, m.header.frame_id = stamp, self.map_frame
            m.ns, m.id, m.type, m.action = "landmarks", 3 * i + mid, kind, Marker.ADD
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, 0.9
            return m

        cube = base(0, Marker.CUBE)
        cube.pose.position.x, cube.pose.position.y, cube.pose.position.z = float(x), float(y), float(z)
        cube.pose.orientation.x, cube.pose.orientation.y, cube.pose.orientation.z, cube.pose.orientation.w = \
            yaw_quat(float(yaw))
        cube.scale.x, cube.scale.y, cube.scale.z = 0.02, 0.2, 0.2            # thin plate facing along +x
        out.append(cube)

        # flat ellipse: 2-sigma contour of the x-y covariance
        w, v = np.linalg.eigh(kf.cov[:2, :2])
        ell = base(1, Marker.CYLINDER)
        ell.pose.position.x, ell.pose.position.y, ell.pose.position.z = float(x), float(y), 0.02
        ang = math.atan2(v[1, 1], v[0, 1])
        ell.pose.orientation.z, ell.pose.orientation.w = math.sin(ang / 2), math.cos(ang / 2)
        ell.scale.x = float(max(4 * math.sqrt(max(w[1], 0.0)), 0.02))
        ell.scale.y = float(max(4 * math.sqrt(max(w[0], 0.0)), 0.02))
        ell.scale.z = 0.01
        ell.color.a = 0.35
        out.append(ell)

        txt = base(2, Marker.TEXT_VIEW_FACING)
        txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = float(x), float(y), float(z) + 0.25
        txt.scale.z = 0.15
        txt.color.r = txt.color.g = txt.color.b = 1.0
        txt.text = f"id {i}  s={sigma * 100:.1f} cm  n={kf.observations}"
        out.append(txt)
        return out

    # -------------------------------------------------------------------------------- persistence
    def load(self) -> None:
        if not os.path.exists(self.file):
            self.get_logger().warning(f"landmarks file {self.file} not found: starting with an empty map")
            return
        with open(self.file) as f:
            data = yaml.safe_load(f)
        for e in (data or {}).get("landmarks", []):
            cov = np.array(e["covariance"], float).reshape(4, 4)
            self.kfs[int(e["id"])] = LandmarkKF(
                mean=np.array([e["x"], e["y"], e["z"], e["yaw"]], float), cov=cov,
                observations=int(e.get("observations", 1)), floor_std=self.lm_floor)

    def save_path(self) -> str:
        """Mapping writes the landmarks file; localization never overwrites the surveyed map it loaded."""
        return self.file if (self.mode == "mapping" or self.survey) else self.refined_file

    def save(self) -> int:
        path = self.save_path()
        entries = [{"id": int(i), "x": float(k.mean[0]), "y": float(k.mean[1]), "z": float(k.mean[2]),
                    "yaw": float(k.mean[3]), "covariance": [float(v) for v in k.cov.flatten()],
                    "observations": int(k.observations)} for i, k in sorted(self.kfs.items())]
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            yaml.safe_dump({"frame": self.map_frame, "landmarks": entries}, f, sort_keys=False)
        os.replace(tmp, path)           # never leave a half-written map if killed mid-save
        return len(entries)

    def on_save(self, _req, res: Trigger.Response) -> Trigger.Response:
        try:
            n = self.save()
        except OSError as e:
            res.success, res.message = False, f"could not write {self.save_path()}: {e}"
            return res
        res.success, res.message = True, f"saved {n} landmarks to {self.save_path()}"
        return res


def main() -> None:
    rclpy.init()
    node = LandmarkMap()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.mode == "mapping" or node.survey:   # otherwise only on request (~/save), to refined_file
            try:
                node.get_logger().info(f"saved {node.save()} landmarks to {node.file}")
            except OSError as e:
                node.get_logger().error(f"could not save landmarks on shutdown: {e}")
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
