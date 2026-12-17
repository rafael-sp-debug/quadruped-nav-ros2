"""Geometry of the ArUco overlay (numpy + OpenCV, no ROS).

A camera sighting gives the marker's pose relative to the robot. Adding a belief about where the robot is puts that
marker on the map: if the belief is right, it lands on the mapped marker; if not, the offset is the pose error.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def quat_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def tag_in_base(r_base_cam, t_base_cam, r_cam_tag, t_cam_tag) -> tuple[float, float, float]:
    """Planar (x, y, yaw) of a sighted tag in the robot frame; yaw is the direction its face looks at (tag +z)."""
    r = np.asarray(r_base_cam) @ np.asarray(r_cam_tag)
    t = np.asarray(r_base_cam) @ np.asarray(t_cam_tag) + np.asarray(t_base_cam)
    return float(t[0]), float(t[1]), math.atan2(r[1, 2], r[0, 2])


def tag_bits(tag_id: int, dictionary: str = "DICT_4X4_50") -> np.ndarray:
    """Square boolean grid of the printed tag, border included: True = black cell."""
    name = getattr(cv2.aruco, dictionary)
    if hasattr(cv2.aruco, "getPredefinedDictionary"):
        d = cv2.aruco.getPredefinedDictionary(name)
    else:
        d = cv2.aruco.Dictionary_get(name)
    n = d.markerSize + 2
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    return draw(d, int(tag_id), n) < 128


def black_cells(bits: np.ndarray, side: float) -> list[tuple[float, float]]:
    """Centres of the black cells of a tag `side` metres wide, laid flat around the origin, top row towards +x."""
    n = bits.shape[0]
    cell = side / n
    return [(side / 2 - (r + 0.5) * cell, side / 2 - (c + 0.5) * cell)
            for r in range(n) for c in range(n) if bits[r, c]]


def square(side: float) -> list[tuple[float, float]]:
    """Closed outline of a square centred on the origin."""
    h = side / 2
    return [(h, h), (-h, h), (-h, -h), (h, -h), (h, h)]
