#!/usr/bin/env python3
"""Presentation overlay for the clips: landmark markers large enough to see at map scale.

landmark_map publishes physically true markers (a 20 cm plate, a 2-sigma ellipse of a few centimetres), which are
a couple of pixels in a top-down view of a whole building. This node republishes /landmarks as /doc/landmark_overlay
with a coloured dot per landmark and its 2-sigma x-y ellipse drawn 10 times larger, so the ellipse
visibly shrinks as sightings accumulate. Colour uses the same thresholds as landmark_map (green < 5 cm, amber < 15 cm,
red above, on the 1-sigma radius). It only reads /landmarks: nothing in the stack depends on it.
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray

from qnav_interfaces.msg import LandmarkArray
from qnav_localization.landmark_map import sigma_colour

MAGNIFY = 10.0


class Overlay(Node):
    def __init__(self):
        super().__init__("record_overlay")
        self.set_parameters([rclpy.parameter.Parameter("use_sim_time", value=True)])
        self.pub = self.create_publisher(MarkerArray, "/doc/landmark_overlay", 1)
        self.create_subscription(LandmarkArray, "/landmarks", self.on_landmarks, 1)

    def on_landmarks(self, msg):
        out = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        out.markers.append(clear)
        for lm in msg.landmarks:
            cov = np.array(lm.covariance).reshape(4, 4)[:2, :2]
            w, v = np.linalg.eigh(cov)
            r, g, b = sigma_colour(math.sqrt(max(w[1], 0.0)))

            def base(mid, kind, alpha):
                m = Marker()
                m.header = msg.header
                m.ns, m.id, m.type, m.action = "overlay", 2 * lm.id + mid, kind, Marker.ADD
                m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, alpha
                m.pose.position.x, m.pose.position.y = lm.x, lm.y
                return m

            dot = base(0, Marker.SPHERE, 0.95)
            dot.pose.position.z = 0.35
            dot.scale.x = dot.scale.y = dot.scale.z = 0.3
            ell = base(1, Marker.CYLINDER, 0.4)
            ell.pose.position.z = 0.02
            ang = math.atan2(v[1, 1], v[0, 1])
            ell.pose.orientation.z, ell.pose.orientation.w = math.sin(ang / 2), math.cos(ang / 2)
            ell.scale.x = float(max(MAGNIFY * 4 * math.sqrt(max(w[1], 0.0)), 0.06))
            ell.scale.y = float(max(MAGNIFY * 4 * math.sqrt(max(w[0], 0.0)), 0.06))
            ell.scale.z = 0.01
            out.markers += [dot, ell]
        self.pub.publish(out)


def main():
    rclpy.init()
    node = Overlay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()


if __name__ == "__main__":
    main()
