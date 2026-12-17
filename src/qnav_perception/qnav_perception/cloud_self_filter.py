"""Merge the robot's LiDAR clouds into one self-filtered cloud in base_footprint.

Why: the clouds contain hits on the robot's own body and on the ground. Left in, they show up as
phantom obstacles in SLAM and in the costmaps. Every consumer (laser scan, costmaps) therefore reads
/points_filtered instead of the raw sensor topics.
"""
from __future__ import annotations

import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener

from qnav_perception.cloud_ops import CloudRounds, box_from_footprint, cloud_xyz, crop_points, free_endpoints, inside_box, transform_points


def _quat_matrix(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class CloudSelfFilter(Node):
    def __init__(self):
        super().__init__("cloud_self_filter")
        d = self.declare_parameter
        self.input_topics = d("input_topics", ["/front_lidar/points"]).value
        self.output_topic = d("output_topic", "/points_filtered").value
        self.target_frame = d("target_frame", "base_footprint").value
        robot = d("robot", "").value
        # explicit box bounds override the footprint-derived ones; NaN means "derive from robot"
        names = ("box_x_min", "box_x_max", "box_y_min", "box_y_max")
        explicit = [d(n, float("nan")).value for n in names]
        self.margin = d("box_margin", 0.05).value
        self.box_z_max = d("box_z_max", 0.7).value
        self.min_z = d("min_z", 0.05).value
        self.max_z = d("max_z", 1.5).value
        self.max_range = d("max_range", 12.0).value

        box = None
        if robot:
            from qnav_description.urdf_builder import load_config
            cfg = load_config()
            if robot not in cfg:
                raise ValueError(f"unknown robot '{robot}', expected one of {sorted(cfg)}")
            box = box_from_footprint(cfg[robot]["footprint"], self.margin, self.box_z_max)
        if any(not np.isnan(v) for v in explicit):
            if box is None:
                if any(np.isnan(v) for v in explicit):
                    raise ValueError("without 'robot', all four box_* bounds must be given")
                box = np.array([*explicit, 0.0, self.box_z_max])
            else:
                for i, v in enumerate(explicit):
                    if not np.isnan(v):
                        box[i] = v
        if box is None:
            raise ValueError("set 'robot' or the four box_* bounds")
        self.box = box
        self.get_logger().info(f"body box x[{box[0]:.2f},{box[1]:.2f}] y[{box[2]:.2f},{box[3]:.2f}] z[{box[4]:.2f},{box[5]:.2f}]")

        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(PointCloud2, self.output_topic, qos_profile_sensor_data)
        # how far the way is proven free in each direction: what the costmaps use to erase obstacles that have left
        self.free_pub = self.create_publisher(PointCloud2, d("free_topic", "/points_free").value, qos_profile_sensor_data)
        self.rounds = CloudRounds()
        for topic in self.input_topics:
            self.create_subscription(PointCloud2, topic, lambda m, t=topic: self.on_cloud(m, t), qos_profile_sensor_data)
        self.last_ms = 0.0
        self.sum_ms = 0.0
        self.count = 0
        self.start = time.monotonic()
        self.last_seen: dict[str, float] = {}
        self.silent: set[str] = set()
        self.create_timer(10.0, self.report)
        self.create_timer(1.0, self.watchdog)

    def on_cloud(self, msg: PointCloud2, topic: str):
        t0 = time.perf_counter()
        self.last_seen[topic] = time.monotonic()
        if topic in self.silent:
            self.silent.discard(topic)
            self.get_logger().info(f"input {topic} is publishing again")
        try:
            # latest transform: the sensor mounts are fixed joints, so there is no motion to interpolate
            tr = self.tf.lookup_transform(self.target_frame, msg.header.frame_id, rclpy.time.Time(),
                                          Duration(seconds=0.05)).transform
        except TransformException as e:
            self.get_logger().warn(f"no transform {msg.header.frame_id}->{self.target_frame}: {e}", throttle_duration_sec=5.0)
            return
        fields = {f.name: (f.offset, f.datatype) for f in msg.fields}
        pts = cloud_xyz(msg.data, msg.point_step, fields, msg.width * msg.height, msg.is_bigendian)
        pts = pts[np.isfinite(pts).all(axis=1)]     # sensors report misses as inf/NaN; drop before the matmul
        pts = transform_points(pts, _quat_matrix(tr.rotation), [tr.translation.x, tr.translation.y, tr.translation.z])
        seen = pts[~inside_box(pts, self.box)]
        pts = crop_points(pts, self.box, self.min_z, self.max_z, self.max_range)
        complete = self.rounds.add(topic, (msg.header.stamp, pts, seen), [t for t in self.input_topics if t not in self.silent])
        if complete:
            # the first input gives the time of the merged cloud
            stamp = next(complete[t][0] for t in self.input_topics if t in complete)
            obstacles = np.concatenate([c[1] for c in complete.values()])
            self.publish(self.pub, stamp, obstacles)
            if self.free_pub.get_subscription_count():
                self.publish(self.free_pub, stamp, free_endpoints(np.concatenate([c[2] for c in complete.values()]), obstacles))
        self.last_ms = (time.perf_counter() - t0) * 1e3
        self.sum_ms += self.last_ms
        self.count += 1

    def publish(self, pub, stamp, pts: np.ndarray):
        out = PointCloud2()
        out.header.stamp = stamp
        out.header.frame_id = self.target_frame
        out.height, out.width = 1, len(pts)
        out.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
        out.is_bigendian, out.point_step, out.row_step, out.is_dense = False, 12, 12 * len(pts), True
        out.data = np.ascontiguousarray(pts, np.float32).tobytes()
        pub.publish(out)

    def watchdog(self):
        """Make a dead LiDAR visible: a silent input otherwise just shrinks the scan without any error."""
        now = time.monotonic()
        if now - max(self.last_seen.values(), default=self.start) > 2.0:
            self.get_logger().error("no cloud received on any input for 2 s", throttle_duration_sec=5.0)
            return
        for topic in self.input_topics:
            if now - self.last_seen.get(topic, self.start) > 2.0 and topic not in self.silent:
                self.silent.add(topic)
                self.get_logger().warn(f"input {topic} has gone silent (no cloud for 2 s)")

    def report(self):
        if self.count:
            self.get_logger().info(f"filter time per cloud: mean {self.sum_ms / self.count:.2f} ms over {self.count} clouds (last {self.last_ms:.2f} ms)")
            self.sum_ms, self.count = 0.0, 0


def main(args=None):
    rclpy.init(args=args)
    node = CloudSelfFilter()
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
