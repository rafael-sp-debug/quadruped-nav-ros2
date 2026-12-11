"""Conversions between ROS messages and the numpy matrices used by :mod:`qnav_localization.filters`."""
from __future__ import annotations

import math

import numpy as np

from .filters import matrix_to_quat, quat_to_matrix, se2, wrap, yaw_of


def pose_to_matrix(p) -> np.ndarray:
    """geometry_msgs/Pose -> 4x4."""
    t = np.eye(4)
    q = p.orientation
    t[:3, :3] = quat_to_matrix(q.x, q.y, q.z, q.w)
    t[:3, 3] = [p.position.x, p.position.y, p.position.z]
    return t


def transform_to_matrix(tf) -> np.ndarray:
    """geometry_msgs/Transform -> 4x4."""
    t = np.eye(4)
    q = tf.rotation
    t[:3, :3] = quat_to_matrix(q.x, q.y, q.z, q.w)
    t[:3, 3] = [tf.translation.x, tf.translation.y, tf.translation.z]
    return t


def planar(t: np.ndarray) -> np.ndarray:
    """(x, y, yaw) of a 4x4 transform."""
    return np.array([t[0, 3], t[1, 3], yaw_of(t[:3, :3])])


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def cov6_to_3(cov) -> np.ndarray:
    """6x6 row-major (x y z roll pitch yaw) covariance -> 3x3 over (x, y, yaw)."""
    c = np.asarray(cov, float).reshape(6, 6)
    return c[np.ix_([0, 1, 5], [0, 1, 5])]


def cov3_to_6(cov: np.ndarray) -> list[float]:
    out = np.zeros((6, 6))
    out[np.ix_([0, 1, 5], [0, 1, 5])] = cov
    out[2, 2] = out[3, 3] = out[4, 4] = 1e-6
    return out.flatten().tolist()


def planar_to_matrix(x: np.ndarray) -> np.ndarray:
    """(x, y, yaw) -> 3x3 SE(2)."""
    return se2(float(x[0]), float(x[1]), float(x[2]))


def se2_to_planar(m: np.ndarray) -> np.ndarray:
    return np.array([m[0, 2], m[1, 2], math.atan2(m[1, 0], m[0, 0])])


__all__ = ["pose_to_matrix", "transform_to_matrix", "planar", "yaw_quat", "cov6_to_3", "cov3_to_6",
           "planar_to_matrix", "se2_to_planar", "matrix_to_quat", "wrap"]
