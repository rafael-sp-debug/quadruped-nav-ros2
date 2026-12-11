"""ArUco markers in the front camera image -> /aruco/observations (poses with covariance)."""
from __future__ import annotations

import time

import cv2
import numpy as np
import rclpy
from qnav_interfaces.msg import MarkerObservation, MarkerObservationArray
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from qnav_perception.aruco_core import detect_markers, make_detector, pose_covariance


def matrix_to_quat(r: np.ndarray):
    """Rotation matrix -> (x, y, z, w)."""
    tr = np.trace(r)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        return ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(r)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
    q = [0.0] * 4
    q[i] = 0.25 * s
    q[j] = (r[j, i] + r[i, j]) / s
    q[k] = (r[k, i] + r[i, k]) / s
    q[3] = (r[k, j] - r[j, k]) / s
    return tuple(q)


class ArucoDetector(Node):
    def __init__(self):
        super().__init__("aruco_detector")
        d = self.declare_parameter
        self.size = d("marker_size", 0.20).value
        self.max_distance = d("max_distance", 4.0).value
        self.max_view_angle = d("max_view_angle_deg", 70.0).value
        self.max_reproj = d("max_reproj_px", 2.0).value
        self.image_qos = d("image_qos", "reliable").value   # reliable | best_effort
        if self.image_qos not in ("reliable", "best_effort"):
            raise ValueError(f"image_qos must be reliable or best_effort, got {self.image_qos}")
        self.max_rate = d("max_rate", 10.0).value
        self.sigma_px = d("corner_sigma_px", 1.0).value
        self.image_topic = d("image_topic", "/front_camera/image_raw").value
        self.info_topic = d("info_topic", "/front_camera/camera_info").value
        self.debug_width = d("debug_width", 640).value
        self.detector = make_detector()
        self.n_img = self.n_det = 0
        self.create_timer(10.0, self.report)
        self.create_timer(1.0, self.watchdog)
        self.start = self.last_image_wall = time.monotonic()
        self.k = self.dist = None
        self.last = -1e9
        self.pub = self.create_publisher(MarkerObservationArray, "/aruco/observations", 10)
        self.pub_dbg = self.create_publisher(Image, "/aruco/debug_image", 1)
        self.create_subscription(CameraInfo, self.info_topic, self.on_info, qos_profile_sensor_data)
        # reliable is the default for the sim bridge: 3 MB frames lose fragments under best-effort
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE if self.image_qos == "reliable" else ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, self.image_topic, self.on_image, qos)

    def report(self):
        self.get_logger().info(f"{self.n_img} images processed, {self.n_det} marker detections accepted in the last 10 s")
        self.n_img = self.n_det = 0

    def watchdog(self):
        if time.monotonic() - self.last_image_wall > 5.0:
            self.get_logger().warn(f"no image on {self.image_topic} for 5 s (image_qos={self.image_qos}; check the QoS the camera driver publishes with)",
                                   throttle_duration_sec=5.0)

    def on_info(self, msg: CameraInfo):
        self.k = np.array(msg.k, float).reshape(3, 3)
        self.dist = np.array(msg.d, float) if len(msg.d) else np.zeros(5)

    def on_image(self, msg: Image):
        self.last_image_wall = time.monotonic()
        if self.k is None:
            self.get_logger().warn("waiting for camera_info", throttle_duration_sec=5.0)
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last < 1.0 / self.max_rate:
            return
        self.last = now
        self.n_img += 1
        buf = np.frombuffer(msg.data, np.uint8)
        if msg.encoding in ("rgb8", "bgr8"):
            img = buf.reshape(msg.height, msg.width, 3)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY if msg.encoding == "rgb8" else cv2.COLOR_BGR2GRAY)
        elif msg.encoding == "mono8":
            img = gray = buf.reshape(msg.height, msg.width)
        else:
            self.get_logger().error(f"unsupported image encoding '{msg.encoding}'", throttle_duration_sec=5.0)
            return
        dets = detect_markers(gray, self.k, self.dist, self.size, self.max_distance, self.max_view_angle,
                              self.max_reproj, self.detector)
        self.n_det += len(dets)
        out = MarkerObservationArray()
        out.header = msg.header
        for det in dets:
            o = MarkerObservation()
            o.id, o.size = det.id, float(self.size)
            o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = map(float, det.tvec)
            q = matrix_to_quat(det.rot)
            o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z, o.pose.pose.orientation.w = map(float, q)
            o.pose.covariance = pose_covariance(det.distance, det.view_angle, self.k[0, 0], self.size, self.sigma_px).reshape(-1).tolist()
            o.distance, o.view_angle, o.reprojection_error = det.distance, det.view_angle, det.reproj_error
            out.markers.append(o)
        self.pub.publish(out)
        if self.pub_dbg.get_subscription_count() > 0:
            self.publish_debug(msg, img, dets)

    def publish_debug(self, msg: Image, img: np.ndarray, dets):
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else (img.copy() if msg.encoding == "rgb8" else cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        for det in dets:
            pts = det.corners.astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, (0, 255, 0), 3)
            cv2.drawFrameAxes(vis, self.k, self.dist, det.rvec, det.tvec, self.size * 0.5, 3)
            cv2.putText(vis, f"id {det.id}  {det.distance:.2f} m", tuple(int(v) for v in det.corners[0] + [0, -12]),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        scale = self.debug_width / vis.shape[1]
        vis = cv2.resize(vis, (self.debug_width, int(vis.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        out = Image()
        out.header, out.height, out.width, out.encoding = msg.header, vis.shape[0], vis.shape[1], "rgb8"
        out.step = vis.shape[1] * 3
        out.data = np.ascontiguousarray(vis).tobytes()
        self.pub_dbg.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ArucoDetector()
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
