"""People in the front camera image -> /camera/people (boxes), and /camera/people_image for RViz.

The network runs in its own thread on the newest image, so a slow computer lowers the rate instead of adding delay.
Which network runs is a parameter (`detector`): any class that takes an image and returns boxes, see detectors.py.
Where each person stands is not decided here: the tracker joins the boxes with the LiDAR objects (qnav_tracking/vision.py).
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from qnav_interfaces.msg import PersonDetection, PersonDetectionArray
from qnav_perception.detectors import checked, find, options_of

COLOUR = (214, 51, 108)            # RGB, same magenta as the tracked people in RViz


def to_bgr(msg: Image) -> np.ndarray:
    """Image message -> BGR array; raises ValueError for an encoding that is not supported."""
    channels = {"rgb8": 3, "bgr8": 3, "mono8": 1}.get(msg.encoding)
    if channels is None:
        raise ValueError(f"unsupported image encoding '{msg.encoding}'")
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * channels]
    if channels == 1:
        return cv2.cvtColor(rows.copy(), cv2.COLOR_GRAY2BGR)
    img = rows.reshape(msg.height, msg.width, 3)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else img.copy()


class PersonDetectorNode(Node):
    def __init__(self):
        super().__init__("person_detector")
        d = self.declare_parameter
        name = d("detector", "qnav_perception.yolox:YoloxDetector").value
        cls = find(name)
        options = {k: d(f"options.{k}", v).value for k, v in options_of(cls).items()}
        self.detector = cls(**options)
        self.get_logger().info(f"person detector: {name} {options}")
        self.period = 1.0 / d("max_rate", 5.0).value
        self.debug_width = d("debug_width", 640).value
        self.image_topic = d("image_topic", "/front_camera/image_raw").value
        self.image_qos = d("image_qos", "reliable").value   # reliable | best_effort
        if self.image_qos not in ("reliable", "best_effort"):
            raise ValueError(f"image_qos must be reliable or best_effort, got {self.image_qos}")
        self.info = None
        self.newest = None
        self.ready = threading.Condition()
        self.stopping = False
        self.n_img = self.n_people = 0
        self.ms = []
        self.start = self.last_image = time.monotonic()
        self.pub = self.create_publisher(PersonDetectionArray, "/camera/people", 10)
        self.pub_image = self.create_publisher(Image, "/camera/people_image", 1)
        self.create_subscription(CameraInfo, d("info_topic", "/front_camera/camera_info").value,
                                 lambda m: setattr(self, "info", m), qos_profile_sensor_data)
        reliability = ReliabilityPolicy.RELIABLE if self.image_qos == "reliable" else ReliabilityPolicy.BEST_EFFORT
        self.create_subscription(Image, self.image_topic, self.on_image, QoSProfile(depth=1, reliability=reliability))
        self.create_timer(10.0, self.report)
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    def on_image(self, msg: Image) -> None:
        self.last_image = time.monotonic()
        if self.info is None:
            self.get_logger().warning("waiting for camera_info", throttle_duration_sec=5.0)
            return
        with self.ready:
            self.newest = msg
            self.ready.notify()

    def work(self) -> None:
        last = -1e9
        while True:
            with self.ready:
                while self.newest is None and not self.stopping:
                    self.ready.wait()
                if self.stopping:
                    return
                msg, self.newest = self.newest, None
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            if 0.0 <= stamp - last < self.period - 1e-3:
                continue
            last = stamp
            try:
                self.process(msg)
            except Exception as e:                      # one bad image must not end the detector
                if not self.stopping:
                    self.get_logger().error(f"image skipped ({type(e).__name__}: {e})", throttle_duration_sec=5.0)

    def process(self, msg: Image) -> None:
        bgr = to_bgr(msg)
        t0 = time.perf_counter()
        boxes = checked(self.detector(bgr), msg.width, msg.height)
        self.ms.append((time.perf_counter() - t0) * 1e3)
        self.n_img += 1
        self.n_people += len(boxes)
        out = PersonDetectionArray()
        out.header = msg.header
        out.image_width, out.image_height = msg.width, msg.height
        out.k = [float(v) for v in self.info.k]
        out.d = [float(v) for v in self.info.d]
        for b in boxes:
            out.people.append(PersonDetection(score=b.score, x=b.x, y=b.y, width=b.width, height=b.height))
        self.pub.publish(out)
        if self.pub_image.get_subscription_count() > 0:
            self.publish_image(msg, bgr, boxes)

    def publish_image(self, msg: Image, bgr: np.ndarray, boxes) -> None:
        scale = self.debug_width / bgr.shape[1]
        img = cv2.cvtColor(cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        for b in boxes:
            x0, y0 = int(b.x * scale), int(b.y * scale)
            x1, y1 = int((b.x + b.width) * scale), int((b.y + b.height) * scale)
            cv2.rectangle(img, (x0, y0), (x1, y1), COLOUR, 2, cv2.LINE_AA)
            text = f"person {100 * b.score:.0f}%"
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
            top = max(y0 - h - 8, 0)
            left = min(max(x0 - 1, 0), img.shape[1] - w - 8)
            cv2.rectangle(img, (left, top), (left + w + 8, top + h + 8), COLOUR, -1)
            cv2.putText(img, text, (left + 4, top + h + 4), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        out = Image()
        out.header, out.height, out.width, out.encoding = msg.header, img.shape[0], img.shape[1], "rgb8"
        out.step = img.shape[1] * 3
        out.data = np.ascontiguousarray(img).tobytes()
        self.pub_image.publish(out)

    def report(self) -> None:
        if time.monotonic() - self.last_image > 5.0:
            self.get_logger().warning(f"no image on {self.image_topic} for 5 s (image_qos={self.image_qos}; check the "
                                      "QoS the camera driver publishes with)")
        ms = self.ms
        self.ms = []
        took = f", {np.median(ms):.0f} ms each" if ms else ""
        self.get_logger().info(f"{self.n_img} images, {self.n_people} people found in the last 10 s{took}")
        self.n_img = self.n_people = 0

    def stop(self) -> None:
        with self.ready:
            self.stopping = True
            self.ready.notify()
        self.worker.join(timeout=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = PersonDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
