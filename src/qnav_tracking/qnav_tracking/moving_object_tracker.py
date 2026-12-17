"""ROS node around `TrackingPipeline`: moving objects from /scan on a known /map.

Topics
  in : scan (LaserScan), map (OccupancyGrid, latched), TF map -> base frame
       camera/people (PersonDetectionArray, optional): people in the camera image, joined with the tracks
  out: scan_static   the scan with the beams of confirmed moving objects at +inf (AMCL ignores +inf beams)
       tracking/objects   qnav_interfaces/TrackedObjectArray, map frame, stamp of the scan
       tracking/markers   RViz markers of the confirmed tracks (magenta: person or moving object, pale: the rest)
       tracking/stats     JSON counters once per second

The node never leaves localisation without a scan: with no map, no usable transform, or a failure of the pipeline the
scan is republished unchanged (with a throttled warning or an error log) and counted in `passthrough_frames`.
"""
import json
import math
import time
from dataclasses import MISSING, fields

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from qnav_interfaces.msg import PersonDetectionArray, TrackedObject, TrackedObjectArray
from qnav_tracking.ml_ransac import TrackerParams
from qnav_tracking.pipeline import PipelineParams, TrackingPipeline
from qnav_tracking.scan_geometry import GridMap, ScanParams
from qnav_tracking.vision import Camera, VisionParams

PINK = (0.839, 0.2, 0.424)             # #d6336c
PALE = (0.96, 0.66, 0.78)              # same hue, lighter: everything else
CHI2_95_2DOF = 5.991

DESCRIPTIONS = {
    "occupied_threshold": "Occupancy value (0..100) from which a map cell is an obstacle",
    "map_tolerance": "m; a scan point farther than this from every obstacle is unexplained",
    "max_range": "m; beams beyond this are ignored",
    "cluster_gap": "m; consecutive unexplained points closer than this belong to one cluster",
    "merge_distance": "m; clusters with centroids closer than this are merged (the two legs of a person)",
    "min_points": "Beams a cluster needs to count",
    "max_object_extent": "m; larger clusters are never objects",
    "range_sigma": "m; range noise of the LiDAR",
    "bearing_sigma": "Degrees; bearing noise of the LiDAR",
    "centroid_sigma": "m; wander of the cluster centroid between scans",
    "max_unexplained_fraction": "Above this fraction of unexplained points the scan is passed through (mislocalised)",
    "max_removed_fraction": "Never blank more than this fraction of the valid beams",
    "accel_sigma": "m/s^2; white-noise acceleration of the constant-velocity model",
    "gate_chi2": "Mahalanobis gate on M^2 (2 dof, 99 %)",
    "gate_growth": "Gate factor per extra round, on M^2",
    "gate_rounds": "Rounds with a growing gate for what is still unassigned",
    "ransac_p": "Probability of drawing at least one outlier-free RANSAC sample",
    "ransac_outlier_ratio": "Assumed fraction of wrong pairs",
    "ransac_sample": "Pairs per random RANSAC sample",
    "max_hypotheses": "Upper bound of RANSAC hypotheses",
    "exhaustive_limit": "Enumerate every assignment when there are at most this many",
    "init_velocity_sigma": "m/s; std of the unknown initial velocity",
    "confirm_hits": "Detections needed to confirm a track",
    "tentative_timeout": "s without update before an unconfirmed track is dropped",
    "max_coast": "s without update before a confirmed track is dropped",
    "moving_speed": "m/s above which a confirmed track counts as moving",
    "consecutive_confirm": "Confirmation needs the detections in a row (a miss drops an unconfirmed track)",
    "moving_chi2": "Mahalanobis threshold (2 dof) of the velocity for a track to count as moving",
    "lost_after": "s unseen after which a track only comes back through a newly confirmed one",
    "coast_min_hits": "With consecutive_confirm, tracks with fewer detections are dropped at the first miss",
    "pose_xy_margin": "m; position error an object must be clear of the map by before its beams are removed",
    "pose_yaw_margin": "degrees; heading error an object must be clear of the map by before its beams are removed",
    "min_depth_jump": "m; depth gap needed on both sides of an object before its beams are removed",
    "seed": "Seed of the RANSAC sampling",
}


def rotation_of(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def stamp_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class MovingObjectTracker(Node):
    def __init__(self) -> None:
        super().__init__("moving_object_tracker")
        self.declare_parameter("map_frame", "map", ParameterDescriptor(description="Frame of the map and of the tracks"))
        self.declare_parameter("base_frame", "base_footprint", ParameterDescriptor(description="Frame of the scan"))
        self.declare_parameter("tf_fallback_s", 0.2, ParameterDescriptor(
            description="s; with no transform at the scan stamp, the latest one is used if it is at most this far"))
        self.declare_parameter("filter_enabled", True, ParameterDescriptor(
            description="False: /scan_static is always identical to /scan"))
        self.declare_parameter("filter_min_hits", 5, ParameterDescriptor(
            description="Detections a track needs before its beams are removed"))
        self.report_unseen = self.declare_parameter("report_unseen", 1.0, ParameterDescriptor(
            description="s; a track unseen for longer is remembered but published as not confirmed")).value
        self.declare_parameter("clear_scans", 5, ParameterDescriptor(
            description="A track nobody sees ends after this many scans that find its place empty"))
        self.declare_parameter("filter_people", True, ParameterDescriptor(
            description="Also remove people recognised by the camera while they stand still"))
        values = {}
        for cls in (ScanParams, TrackerParams, VisionParams):
            for f in fields(cls):
                if f.name in values:
                    continue
                # Every field of the two parameter classes becomes a node parameter, so a field added there needs no
                # change here (it only lacks a description until one is added to DESCRIPTIONS).
                default = f.default_factory() if f.default is MISSING else f.default
                self.declare_parameter(f.name, default, ParameterDescriptor(
                    description=DESCRIPTIONS.get(f.name, f"{cls.__name__}.{f.name} (see config/tracking.yaml)")))
                values[f.name] = self.get_parameter(f.name).value
        for k in ("filter_enabled", "filter_min_hits", "filter_people", "clear_scans"):
            values[k] = self.get_parameter(k).value
        self.params = PipelineParams.from_dict(values)
        self.map_frame = self.get_parameter("map_frame").value
        self.base_frame = self.get_parameter("base_frame").value
        self.tf_fallback = float(self.get_parameter("tf_fallback_s").value)

        self.grid = None
        self.pipeline = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.pub_scan = self.create_publisher(LaserScan, "scan_static", qos_profile_sensor_data)
        self.pub_objects = self.create_publisher(TrackedObjectArray, "tracking/objects", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "tracking/markers", 10)
        self.pub_stats = self.create_publisher(String, "tracking/stats", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, "map", self.on_map, latched)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PersonDetectionArray, "camera/people", self.on_people, 10)

        self.counts = dict(frames=0, filtered_frames=0, guard_unexplained=0, guard_removed=0, removed_beams=0,
                           passthrough_frames=0, duplicate_frames=0, clock_resets=0, pipeline_errors=0, images=0, boxes=0,
                           boxes_matched=0)
        self.last = dict(unexplained_fraction=0.0, tracks=0, confirmed=0, moving=0, people=0)
        self.proc_ms = []
        self.create_timer(1.0, self.publish_stats)

    # ------------------------------------------------------------------------------------------- map
    def on_map(self, msg: OccupancyGrid) -> None:
        o = msg.info.origin
        if abs(yaw_of(o.orientation)) > 1e-6:
            self.get_logger().error("map origin has a rotation, which is not supported: tracking stays in pass-through")
            self.grid = self.pipeline = None
            return
        try:
            self.grid = GridMap.from_occupancy_grid(msg.data, msg.info.width, msg.info.height, msg.info.resolution,
                                                    (o.position.x, o.position.y), self.params.scan.occupied_threshold)
        except ValueError as e:
            self.get_logger().error(f"unusable map ({e}): tracking stays in pass-through")
            self.grid = self.pipeline = None
            return
        self.pipeline = TrackingPipeline(self.params, self.grid)
        self.get_logger().info(f"map received: {msg.info.width}x{msg.info.height} at {msg.info.resolution} m")

    # ------------------------------------------------------------------------------------------- scan
    def lookup_pose(self, stamp):
        """(x, y, yaw) of the base in the map at the scan stamp, or None (reason logged, throttled)."""
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time.from_msg(stamp))
        except TransformException as e_exact:
            try:
                tf = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
            except TransformException as e:
                self.get_logger().warning(f"no transform {self.map_frame}->{self.base_frame}: {e}; scan passed through",
                                          throttle_duration_sec=5.0)
                return None
            age = abs(stamp_s(stamp) - stamp_s(tf.header.stamp))
            if age >= self.tf_fallback:
                self.get_logger().warning(
                    f"transform at the scan stamp unavailable ({e_exact}) and the latest is {age:.2f} s away; "
                    "scan passed through", throttle_duration_sec=5.0)
                return None
        t = tf.transform
        return t.translation.x, t.translation.y, yaw_of(t.rotation)

    def on_scan(self, msg: LaserScan) -> None:
        t0 = time.perf_counter()
        self.counts["frames"] += 1
        if self.pipeline is None:
            self.get_logger().warning("no map yet: scan passed through", throttle_duration_sec=5.0)
            self.passthrough(msg)
            return
        pose = self.lookup_pose(msg.header.stamp)
        if pose is None:
            self.passthrough(msg)
            return
        try:
            res = self.pipeline.process(stamp_s(msg.header.stamp), (msg.ranges, msg.angle_min, msg.angle_increment), pose)
        except Exception as e:                      # the localiser must never starve: log loudly, count, pass through
            self.counts["pipeline_errors"] += 1
            self.get_logger().error(f"tracking pipeline failed ({type(e).__name__}: {e}); scan passed through, "
                                    "tracker reset")
            self.pipeline.reset()
            self.passthrough(msg, count=False)
            return
        info = res.info
        if info["event"] == "duplicate":
            self.counts["duplicate_frames"] += 1
        elif info["event"] == "reset":
            self.counts["clock_resets"] += 1
            self.get_logger().warning("time went backwards (simulation clock restarted): tracker reset")
        if info["guard"] == "unexplained":
            self.counts["guard_unexplained"] += 1
        elif info["guard"] == "removed":
            self.counts["guard_removed"] += 1
        if info["removed_beams"] > 0:
            self.counts["filtered_frames"] += 1
            self.counts["removed_beams"] += info["removed_beams"]
        tracks = res.tracks
        self.last = dict(unexplained_fraction=float(info["unexplained_fraction"]), tracks=len(tracks),
                         confirmed=sum(1 for tr in tracks if tr.confirmed),
                         moving=sum(1 for tr in tracks if tr.confirmed and tr.moving), people=len(res.people))

        out = LaserScan()
        out.header = msg.header
        out.angle_min, out.angle_max, out.angle_increment = msg.angle_min, msg.angle_max, msg.angle_increment
        out.time_increment, out.scan_time = msg.time_increment, msg.scan_time
        out.range_min, out.range_max = msg.range_min, msg.range_max
        out.ranges = res.ranges_out.astype(np.float32).tolist()
        out.intensities = msg.intensities
        self.pub_scan.publish(out)
        self.publish_tracks(msg.header, stamp_s(msg.header.stamp), res)
        self.proc_ms.append((time.perf_counter() - t0) * 1000.0)

    def on_people(self, msg: PersonDetectionArray) -> None:
        if self.pipeline is None:
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.map_frame, msg.header.frame_id, Time.from_msg(msg.header.stamp))
        except TransformException as e:
            self.get_logger().warning(f"camera image skipped, no transform at its stamp: {e}", throttle_duration_sec=5.0)
            return
        p, q = tf.transform.translation, tf.transform.rotation
        camera = Camera(np.array(msg.k, float).reshape(3, 3), np.array(msg.d, float), msg.image_width,
                        msg.image_height, rotation_of(q), np.array([p.x, p.y, p.z]))
        owner = self.pipeline.see(stamp_s(msg.header.stamp), [(b.x, b.y, b.width, b.height) for b in msg.people], camera)
        self.counts["images"] += 1
        self.counts["boxes"] += len(owner)
        self.counts["boxes_matched"] += sum(o is not None for o in owner)

    def passthrough(self, msg: LaserScan, count: bool = True) -> None:
        if count:
            self.counts["passthrough_frames"] += 1
        self.pub_scan.publish(msg)

    # ------------------------------------------------------------------------------------------- output
    def reported(self, tr, t: float) -> bool:
        return bool(tr.confirmed and t - tr.last_update <= self.report_unseen)

    def publish_tracks(self, header, t: float, res) -> None:
        arr = TrackedObjectArray()
        arr.header.stamp = header.stamp
        arr.header.frame_id = self.map_frame
        for tr in res.tracks:
            o = TrackedObject()
            o.id = int(tr.id)
            o.position.x, o.position.y = float(tr.x[0]), float(tr.x[1])
            o.velocity.x, o.velocity.y = float(tr.x[2]), float(tr.x[3])
            o.covariance = [float(v) for v in tr.P.reshape(-1)]
            o.extent = float(res.extents.get(tr.id, 0.0))
            o.confirmed = self.reported(tr, t)
            o.moving = bool(o.confirmed and tr.moving)
            o.hits = int(tr.hits)
            o.age = float(t - tr.created)
            o.since_update = float(t - tr.last_update)
            o.person_probability = float(self.pipeline.classifier.probability(tr.id))
            o.person = tr.id in res.people
            arr.objects.append(o)
        self.pub_objects.publish(arr)

        markers = MarkerArray()
        clear = Marker()
        clear.header = arr.header
        clear.action = Marker.DELETEALL
        markers.markers.append(clear)
        for tr in res.tracks:
            if self.reported(tr, t):
                markers.markers.extend(self.track_markers(arr.header, tr, tr.id in res.people))
        self.pub_markers.publish(markers)

    def track_markers(self, header, tr, person: bool):
        moving = tr.moving
        # with the camera, the strong colour is for people; without it, for whatever moves
        strong = person if self.counts["images"] else moving
        rgb, alpha = (PINK, 0.7) if strong else (PALE, 0.4)
        x, y = float(tr.x[0]), float(tr.x[1])
        out = []

        def base(ns, kind):
            m = Marker()
            m.header = header
            m.ns, m.id, m.type, m.action = ns, int(tr.id), kind, Marker.ADD
            m.color.r, m.color.g, m.color.b = rgb
            m.color.a = alpha
            m.pose.orientation.w = 1.0
            return m

        body = base("body", Marker.CYLINDER)
        body.pose.position.x, body.pose.position.y, body.pose.position.z = x, y, 0.5
        body.scale.x = body.scale.y = 0.5            # r = 0.25 m
        body.scale.z = 1.0
        out.append(body)

        arrow = base("velocity", Marker.ARROW)
        arrow.color.a = 0.95 if moving else 0.5
        arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.05, 0.1, 0.1
        arrow.points = [Point(x=x, y=y, z=1.05), Point(x=x + float(tr.x[2]), y=y + float(tr.x[3]), z=1.05)]
        out.append(arrow)

        if moving and tr.confirmed:                  # where they will be in 1, 2 and 3 s: what the navigation plans with
            ahead = base("prediction", Marker.SPHERE_LIST)
            ahead.scale.x = ahead.scale.y = ahead.scale.z = 0.2
            ahead.color.a = 0.9
            ahead.points = [Point(x=x + k * float(tr.x[2]), y=y + k * float(tr.x[3]), z=0.2) for k in (1.0, 2.0, 3.0)]
            out.append(ahead)

        ell = base("position_95", Marker.LINE_STRIP)
        ell.color.a = 0.95
        ell.scale.x = 0.03
        w, v = np.linalg.eigh(tr.P[:2, :2])
        axes = v @ np.diag(np.sqrt(CHI2_95_2DOF * np.maximum(w, 0.0)))
        for a in np.linspace(0.0, 2.0 * math.pi, 33):
            d = axes @ np.array([math.cos(a), math.sin(a)])
            ell.points.append(Point(x=x + float(d[0]), y=y + float(d[1]), z=0.05))
        out.append(ell)

        text = base("label", Marker.TEXT_VIEW_FACING)
        text.color.r, text.color.g, text.color.b = 0.067, 0.094, 0.153
        text.color.a = 1.0
        text.pose.position.x, text.pose.position.y, text.pose.position.z = x, y + 0.6, 1.35
        text.scale.z = 0.26
        text.text = ("person\n" if person else "") + f"{tr.speed:.1f}m/s"         # no spaces: RViz draws them very wide
        out.append(text)
        return out

    def publish_stats(self) -> None:
        win = self.proc_ms
        self.proc_ms = []
        stats = dict(self.counts)
        stats.update(self.last)
        stats["proc_ms"] = float(np.median(win)) if win else 0.0     # median over the last second
        msg = String()
        msg.data = json.dumps(stats)
        self.pub_stats.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MovingObjectTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
