"""pose_fusion: the robot's pose on the map, and the only publisher of the TF ``map -> odom``.

Three sources are combined in an EKF (:class:`qnav_localization.filters.PoseEKF`):

* legged odometry (TF ``odom -> base_footprint``) predicts smoothly at 30 Hz but drifts;
* AMCL (LiDAR scan matching against the occupancy map) corrects the drift but can jump or lock onto a
  wrong place in a repetitive corridor;
* ArUco markers with a known map pose give an independent, camera-based correction.

Everything measured in the past (AMCL and the camera have latency) is moved to "now" with the odometry that
happened since, otherwise a walking robot would be pulled backwards by every correction.

``map -> odom`` is ``fused_pose * inverse(odom -> base_footprint)``: odometry stays continuous for the local
planner while the map frame absorbs the corrections. When AMCL has been rejected repeatedly while markers
still agree with the fused pose, AMCL is probably lost, so the fused pose is sent to it on ``/initialpose``.
"""
from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
from qnav_interfaces.msg import LandmarkArray, MarkerObservationArray
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String

from .filters import MarkerConsensus, PoseEKF, camera_noise, relative_marker, robot_from_marker, se2
from .ros_utils import (cov3_to_6, cov6_to_3, planar, planar_to_matrix, pose_to_matrix, se2_to_planar,
                        transform_to_matrix, yaw_quat)


class PoseFusion(Node):
    def __init__(self) -> None:
        super().__init__("pose_fusion")
        d = self.declare_parameter
        d("map_frame", "map")
        d("odom_frame", "odom")
        d("base_frame", "base_footprint")
        d("rate", 30.0)                                  # Hz: predict + TF publication
        d("tf_future", 0.1)                              # s added to the TF stamp (same trick as AMCL)
        d("amcl_cov_floor", [0.05, 0.05, 0.03])          # std floor (m, m, rad): AMCL is often over-confident
        d("initial_std", [0.5, 0.5, 0.2])                # std used when seeded from AMCL with no covariance
        d("marker_min_observations", 3)                  # sightings before a landmark is trusted
        d("marker_max_sigma", 0.15)                      # m: skip landmarks that are still uncertain
        d("max_yaw_rate", 0.6)                           # rad/s: skip marker updates while turning faster
        d("max_measurement_age", 1.0)                    # s: older AMCL / marker data is dropped
        d("reseed_after_rejects", 10)                    # AMCL rejections in a row before re-seeding it
        d("reseed_marker_window", 5.0)                   # s: a marker update must have succeeded this recently
        d("reseed_holdoff", 10.0)                        # s between re-seeds
        d("min_obs_interval", 0.5)                       # s: at most one update per marker in this time
        d("meas_floor", [0.02, 0.02, 0.0175])            # std floor of a marker measurement (m, m, rad)
        d("recover_after_rejects", 15)                   # AMCL rejections in a row (no recent marker) -> EKF re-seeds from AMCL
        d("recover_marker_window", 5.0)                  # s without a marker update to allow that recovery
        d("odom_timeout", 0.5)                           # s: stop publishing when odometry is older than this
        # ablation switches (can be changed at run time with `ros2 param set`): which corrections are fused
        # marker relocalisation: rejected sightings that agree with each other but not with the filter
        d("relocalize", True)
        d("relocalize_window", 5.0)                      # s of rejected sightings kept (about one pass by a marker)
        d("relocalize_min_sightings", 4)                 # agreeing sightings needed ...
        d("relocalize_min_ids", 2)                       # ... from at least this many different markers
        d("relocalize_min_single", 6)                    # ... or this many from a single marker
        d("relocalize_max_spread", 0.3)                  # m: sightings must agree within this
        d("relocalize_max_yaw_deg", 10.0)                # deg
        d("relocalize_std", [0.15, 0.15, 0.05])          # std (m, m, rad) of the filter after a relocalisation
        d("relocalize_holdoff", 5.0)                     # s between relocalisations
        d("use_amcl", True)
        d("use_markers", True)
        g = lambda n: self.get_parameter(n).value        # noqa: E731
        self.map_f, self.odom_f, self.base_f = g("map_frame"), g("odom_frame"), g("base_frame")
        self.tf_future = Duration(seconds=float(g("tf_future")))
        self.floor = np.square(np.asarray(g("amcl_cov_floor"), float))
        self.init_cov = np.diag(np.square(np.asarray(g("initial_std"), float)))
        self.min_obs = int(g("marker_min_observations"))
        self.max_sigma = float(g("marker_max_sigma"))
        self.max_yaw_rate = float(g("max_yaw_rate"))
        self.max_age = float(g("max_measurement_age"))
        self.reseed_n = int(g("reseed_after_rejects"))
        self.reseed_window = float(g("reseed_marker_window"))
        self.reseed_holdoff = float(g("reseed_holdoff"))
        self.min_interval = float(g("min_obs_interval"))
        self.meas_floor = np.square(np.asarray(g("meas_floor"), float))
        self.recover_n = int(g("recover_after_rejects"))
        self.recover_window = float(g("recover_marker_window"))
        self.odom_timeout = float(g("odom_timeout"))
        self.last_update: dict[int, Time] = {}
        self.do_reloc = bool(g("relocalize"))
        self.reloc = MarkerConsensus(float(g("relocalize_window")), int(g("relocalize_min_sightings")),
                                     int(g("relocalize_min_ids")), int(g("relocalize_min_single")),
                                     float(g("relocalize_max_spread")), math.radians(float(g("relocalize_max_yaw_deg"))))
        self.reloc_cov = np.diag(np.square(np.asarray(g("relocalize_std"), float)))
        self.reloc_holdoff = float(g("relocalize_holdoff"))
        self.reloc_hold_until = 0.0
        self.odom_stale = False
        if self.meas_floor.shape != (3,):
            raise ValueError("meas_floor needs 3 values")
        if self.floor.shape != (3,) or self.init_cov.shape != (3, 3):
            raise ValueError("amcl_cov_floor and initial_std need 3 values each")

        self.ekf = PoseEKF()
        self.landmarks: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
        self.prev_odom: Optional[np.ndarray] = None       # 3x3 SE(2) odom->base at the last predict
        self.odom_now: Optional[np.ndarray] = None
        self.yaw_rate = 0.0
        self.last_marker_ok: Optional[Time] = None
        self.holdoff_until = Time(nanoseconds=0, clock_type=self.get_clock().clock_type)
        self.own_seed_stamp: Optional[tuple[int, int]] = None
        self.counters = {"reseeds": 0, "tf_lookup_failures": 0, "stale_dropped": 0, "turning_skipped": 0,
                         "marker_unknown": 0, "rate_limited": 0, "ekf_recoveries": 0, "marker_relocalizations": 0, "odom_stale_events": 0}

        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=30))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_pub = tf2_ros.TransformBroadcaster(self)
        self.pub_pose = self.create_publisher(PoseWithCovarianceStamped, "localization/pose", 10)
        self.pub_stats = self.create_publisher(String, "localization/stats", 10)
        self.pub_init = self.create_publisher(PoseWithCovarianceStamped, "initialpose", 1)
        self.create_subscription(PoseWithCovarianceStamped, "amcl_pose", self.on_amcl, 10)
        self.create_subscription(PoseWithCovarianceStamped, "initialpose", self.on_initialpose, 10)
        self.create_subscription(LandmarkArray, "landmarks", self.on_landmarks, 10)
        self.create_subscription(MarkerObservationArray, "aruco/observations", self.on_markers, 10)
        self.create_subscription(Odometry, "odom", lambda m: setattr(self, "yaw_rate", m.twist.twist.angular.z), 20)
        self.create_timer(1.0 / float(g("rate")), self.step)
        self.create_timer(1.0, self.publish_stats)
        self.get_logger().info("waiting for /initialpose or the first /amcl_pose")

    # ------------------------------------------------------------------------------------ odometry
    def odom_at(self, stamp: Time) -> Optional[np.ndarray]:
        """SE(2) odom->base at `stamp`; None if TF cannot provide it."""
        found = self.odom_with_stamp(stamp)
        return None if found is None else found[0]

    def odom_with_stamp(self, stamp: Time) -> Optional[tuple[np.ndarray, Time]]:
        """(SE(2) odom->base, its stamp) at `stamp`; None if TF cannot provide it."""
        try:
            try:
                tf = self.tf_buffer.lookup_transform(self.odom_f, self.base_f, stamp)
            except tf2_ros.ExtrapolationException:
                # stamp a hair newer than the latest odometry (age was already checked): use the latest
                tf = self.tf_buffer.lookup_transform(self.odom_f, self.base_f, Time())
        except tf2_ros.TransformException as e:
            self.counters["tf_lookup_failures"] += 1
            self.get_logger().warning(f"odom lookup failed: {e}", throttle_duration_sec=5.0)
            return None
        return planar_to_matrix(planar(transform_to_matrix(tf.transform))), Time.from_msg(tf.header.stamp)

    def age(self, stamp: Time) -> float:
        return (self.get_clock().now() - stamp).nanoseconds * 1e-9

    def to_now(self, stamp: Time) -> Optional[np.ndarray]:
        """SE(2) of base_now expressed in base_at_stamp (odometry travelled since `stamp`)."""
        if self.odom_now is None or self.odom_stale:
            return None
        if self.age(stamp) > self.max_age:
            self.counters["stale_dropped"] += 1
            return None
        past = self.odom_at(stamp)
        if past is None:
            return None
        return np.linalg.inv(past) @ self.odom_now

    def step(self) -> None:
        found = self.odom_with_stamp(Time())
        if found is None:
            return
        cur, odom_stamp = found
        if self.age(odom_stamp) > self.odom_timeout:
            # without fresh odometry map->odom would freeze the robot in place while it may be walking
            if not self.odom_stale:
                self.counters["odom_stale_events"] += 1
            self.odom_stale = True
            self.get_logger().error(f"odometry {self.age(odom_stamp):.1f} s old: not publishing map->odom",
                                    throttle_duration_sec=2.0)
            return
        if self.odom_stale:
            self.get_logger().info("odometry is back: resuming")
            self.odom_stale = False
        self.odom_now = cur
        if self.ekf.initialised and self.prev_odom is not None:
            delta = se2_to_planar(np.linalg.inv(self.prev_odom) @ cur)
            self.ekf.predict(*delta)
        self.prev_odom = cur
        if self.ekf.initialised:
            self.publish_tf_and_pose()

    # ------------------------------------------------------------------------------------ inputs
    def on_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        if (msg.header.stamp.sec, msg.header.stamp.nanosec) == self.own_seed_stamp:
            return                                          # our own re-seed echoing back
        pose = planar(pose_to_matrix(msg.pose.pose))
        cov = cov6_to_3(msg.pose.covariance)
        if np.all(np.diag(cov) > 0):
            for i in range(3):
                cov[i, i] = max(cov[i, i], self.floor[i])
        else:
            cov = self.init_cov                             # RViz sends zeros when none was dragged
        self.ekf.reset(pose, cov)
        self.get_logger().info(f"initial pose set to ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f})")

    def amcl_cov(self, msg) -> np.ndarray:
        cov = cov6_to_3(msg.pose.covariance)
        out = cov.copy()
        for i in range(3):
            out[i, i] = max(cov[i, i], self.floor[i])
        return out

    def on_amcl(self, msg: PoseWithCovarianceStamped) -> None:
        stamp = Time.from_msg(msg.header.stamp)
        move = self.to_now(stamp)
        if move is None:
            return
        # AMCL's pose was valid at `stamp`: bring it to now by the odometry since then
        z = se2_to_planar(planar_to_matrix(planar(pose_to_matrix(msg.pose.pose))) @ move)
        r = self.amcl_cov(msg)
        if not self.ekf.initialised:
            self.ekf.reset(z, r if np.all(np.diag(cov6_to_3(msg.pose.covariance)) > 0) else self.init_cov)
            self.get_logger().info(f"initialised from AMCL at ({z[0]:.2f}, {z[1]:.2f}, {z[2]:.2f})")
            return
        if not self.get_parameter("use_amcl").value:
            return
        self.ekf.update_pose(z, r)
        self.maybe_recover(z, r)
        self.maybe_reseed()

    def on_landmarks(self, msg: LandmarkArray) -> None:
        self.landmarks = {}
        for lm in msg.landmarks:
            cov = np.array(lm.covariance, float).reshape(4, 4)
            sigma = math.sqrt(max(np.linalg.eigvalsh(cov[:2, :2])))
            if lm.observations >= self.min_obs and sigma < self.max_sigma:
                self.landmarks[lm.id] = (np.array([lm.x, lm.y, lm.z, lm.yaw]), cov, lm.observations)

    def on_markers(self, msg: MarkerObservationArray) -> None:
        if not self.ekf.initialised or not msg.markers or not self.get_parameter("use_markers").value:
            return
        if abs(self.yaw_rate) > self.max_yaw_rate:
            self.counters["turning_skipped"] += len(msg.markers)
            return
        move = self.to_now(Time.from_msg(msg.header.stamp))
        if move is None:
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.base_f, msg.header.frame_id, Time())
        except tf2_ros.TransformException as e:
            self.counters["tf_lookup_failures"] += 1
            self.get_logger().warning(f"camera extrinsic unavailable: {e}", throttle_duration_sec=5.0)
            return
        t_base_cam = transform_to_matrix(tf.transform)
        inv_move = np.linalg.inv(move)
        for obs in msg.markers:
            lm = self.landmarks.get(obs.id)
            if lm is None:
                self.counters["marker_unknown"] += 1
                continue
            last = self.last_update.get(obs.id)
            stamp = Time.from_msg(msg.header.stamp)
            if last is not None and (stamp - last).nanoseconds * 1e-9 < self.min_interval:
                self.counters["rate_limited"] += 1        # consecutive frames share errors: not independent
                continue
            self.last_update[obs.id] = stamp
            z, r = relative_marker(t_base_cam, pose_to_matrix(obs.pose.pose),
                                   camera_noise(obs.distance, obs.view_angle))
            r = r + np.diag(np.maximum(self.meas_floor - np.diag(r), 0.0))
            # marker seen from the robot's old position -> seen from where the robot is now
            z_now = se2_to_planar(inv_move @ se2(*z))
            if self.ekf.update_marker(z_now, r, lm[0], lm[1]):
                self.last_marker_ok = self.get_clock().now()
                self.reloc.clear()                          # the filter agrees with the map: nothing to fix
            elif self.do_reloc:
                robot = robot_from_marker(z_now, lm[0])
                # store map->odom (stays valid while the robot walks), not the robot pose
                self.reloc.add(self.get_clock().now().nanoseconds * 1e-9, obs.id,
                               se2_to_planar(se2(*robot) @ np.linalg.inv(self.odom_now)))
        if self.do_reloc:
            self.maybe_relocalize()

    def maybe_relocalize(self) -> None:
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        if t < self.reloc_hold_until:
            return
        found = self.reloc.consensus(t)
        if found is None:
            return
        t_map_odom, n, ids = found
        pose = se2_to_planar(se2(*t_map_odom) @ self.odom_now)
        off = math.hypot(*(pose[:2] - self.ekf.x[:2]))
        dyaw = abs((pose[2] - self.ekf.x[2] + math.pi) % (2 * math.pi) - math.pi)
        if off < self.reloc.max_spread and dyaw < self.reloc.max_yaw_spread:
            return                                           # consistent with the filter after all
        old = self.ekf.x.copy()
        self.ekf.reset(pose, self.reloc_cov)
        self.last_marker_ok = now
        self.reloc.clear()
        self.reloc_hold_until = t + self.reloc_holdoff
        self.counters["marker_relocalizations"] += 1
        self.ekf.stats.consecutive_amcl_rejects = 0
        msg = self.pose_msg(now)
        self.own_seed_stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        self.pub_init.publish(msg)                           # AMCL follows the markers
        self.get_logger().warning(
            f"RELOCALISED from {n} rejected marker sightings of {ids} marker(s): "
            f"({old[0]:.2f}, {old[1]:.2f}) -> ({pose[0]:.2f}, {pose[1]:.2f}), {off:.2f} m jump")

    # ------------------------------------------------------------------------------------ outputs
    def publish_tf_and_pose(self) -> None:
        now = self.get_clock().now()
        t_map_base = planar_to_matrix(self.ekf.x)
        t_map_odom = se2_to_planar(t_map_base @ np.linalg.inv(self.odom_now))
        tf = TransformStamped()
        tf.header.stamp = (now + self.tf_future).to_msg()
        tf.header.frame_id, tf.child_frame_id = self.map_f, self.odom_f
        tf.transform.translation.x, tf.transform.translation.y = float(t_map_odom[0]), float(t_map_odom[1])
        q = yaw_quat(float(t_map_odom[2]))
        tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = q
        self.tf_pub.sendTransform(tf)
        self.pub_pose.publish(self.pose_msg(now))

    def pose_msg(self, now: Time, stamp=None) -> PoseWithCovarianceStamped:
        m = PoseWithCovarianceStamped()
        m.header.stamp = stamp if stamp is not None else now.to_msg()
        m.header.frame_id = self.map_f
        m.pose.pose.position.x, m.pose.pose.position.y = float(self.ekf.x[0]), float(self.ekf.x[1])
        q = yaw_quat(float(self.ekf.x[2]))
        m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z, \
            m.pose.pose.orientation.w = q
        m.pose.covariance = cov3_to_6(self.ekf.p)
        return m

    def maybe_recover(self, z: np.ndarray, r: np.ndarray) -> None:
        """AMCL rejected many times in a row and no marker backs the estimate: the EKF is the wrong one.

        Re-seed it from the latest AMCL pose (with an inflated covariance) instead of rejecting AMCL forever.
        """
        st = self.ekf.stats
        if st.consecutive_amcl_rejects < self.recover_n:
            return
        now = self.get_clock().now()
        if self.last_marker_ok is not None and (now - self.last_marker_ok).nanoseconds * 1e-9 <= self.recover_window:
            return                                         # markers support the EKF: AMCL is the suspect
        self.ekf.reset(z, r + np.diag(np.maximum(np.diag(self.init_cov) - np.diag(r), 0.0)))
        st.consecutive_amcl_rejects = 0
        self.counters["ekf_recoveries"] += 1
        self.get_logger().warning(f"AMCL rejected {self.recover_n} times with no marker support: "
                                  f"re-seeding the filter from AMCL at ({z[0]:.2f}, {z[1]:.2f})")

    def maybe_reseed(self) -> None:
        now = self.get_clock().now()
        st = self.ekf.stats
        if st.consecutive_amcl_rejects < self.reseed_n or now < self.holdoff_until:
            return
        if self.last_marker_ok is None or (now - self.last_marker_ok).nanoseconds * 1e-9 > self.reseed_window:
            return
        msg = self.pose_msg(now)
        self.own_seed_stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        # the covariance AMCL spreads its particles with: at least the AMCL floor, otherwise the fused one
        cov = self.ekf.p.copy()
        for i in range(3):
            cov[i, i] = max(cov[i, i], self.floor[i])
        msg.pose.covariance = cov3_to_6(cov)
        self.pub_init.publish(msg)
        self.holdoff_until = now + Duration(seconds=self.reseed_holdoff)
        st.consecutive_amcl_rejects = 0
        self.counters["reseeds"] += 1
        self.get_logger().warning(f"AMCL rejected {self.reseed_n} times while markers agree: "
                                  f"re-seeding it at ({self.ekf.x[0]:.2f}, {self.ekf.x[1]:.2f})")

    def publish_stats(self) -> None:
        st = self.ekf.stats
        out = {"initialised": self.ekf.initialised, "amcl_used": st.amcl_used, "amcl_rejected": st.amcl_rejected,
               "marker_used": st.marker_used, "marker_rejected": st.marker_rejected,
               "consecutive_amcl_rejects": st.consecutive_amcl_rejects, "landmarks_usable": len(self.landmarks),
               **self.counters}
        if self.ekf.initialised:
            out.update(x=round(float(self.ekf.x[0]), 3), y=round(float(self.ekf.x[1]), 3),
                       yaw=round(float(self.ekf.x[2]), 3),
                       sigma_xy=round(float(math.sqrt(max(np.linalg.eigvalsh(self.ekf.p[:2, :2])))), 4),
                       sigma_yaw=round(float(math.sqrt(self.ekf.p[2, 2])), 4))
        self.pub_stats.publish(String(data=json.dumps(out)))


def main() -> None:
    rclpy.init()
    node = PoseFusion()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
