"""Estimation maths, free of ROS so it can be unit-tested on its own.

Two filters live here:

* :class:`LandmarkKF` - a Kalman filter per ArUco marker that refines where the marker is on the map.
  Every sighting is turned into a map-frame measurement of the marker (robot pose x camera pose x marker
  pose), with its covariance propagated from both the robot pose uncertainty and the camera measurement.
  The marker does not move, so the filter only has a tiny process noise and its covariance shrinks with
  every independent sighting.

* :class:`PoseEKF` - an extended Kalman filter for the robot pose (x, y, yaw) on the map. It predicts with
  the odometry increments, corrects with the LiDAR localiser (AMCL) and corrects again with each mapped
  marker in view. Corrections that disagree too much (Mahalanobis gate) are rejected and counted, so a
  wrong AMCL particle cloud cannot drag the estimate away while the markers still agree.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

CHI2_3DOF_99 = 11.345
CHI2_2DOF_99 = 9.210


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_of(r: np.ndarray) -> float:
    return math.atan2(r[1, 0], r[0, 0])


def se2(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def pose3(x, y, z, yaw) -> np.ndarray:
    t = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    t[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    t[:3, 3] = [x, y, z]
    return t


def quat_to_matrix(qx, qy, qz, qw) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def matrix_to_quat(r: np.ndarray) -> tuple[float, float, float, float]:
    tr = np.trace(r)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(r)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k]) * 2
    q = [0.0, 0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = (r[j, i] + r[i, j]) / s
    q[k] = (r[k, i] + r[i, k]) / s
    q[3] = (r[k, j] - r[j, k]) / s
    return tuple(q)


# --------------------------------------------------------------------------------- marker measurement
def marker_yaw(t_map_marker: np.ndarray) -> float:
    """Heading of a wall marker on the map: the direction its outward normal (+z of the ArUco frame) faces."""
    n = t_map_marker[:3, 2]
    return math.atan2(n[1], n[0])


def camera_noise(distance: float, view_angle: float, sigma_px: float = 1.0, focal_px: float = 400.0,
                 size: float = 0.2) -> np.ndarray:
    """Covariance of a marker position/heading measured by PnP, in the camera frame (x, y, z, yaw).

    Lateral error grows with distance (one pixel covers ``d / f`` metres); depth error grows with the
    square of the distance over the marker size; heading error grows at grazing angles.
    """
    d = max(distance, 0.1)
    lateral = sigma_px * d / focal_px
    depth = sigma_px * d * d / (focal_px * size)
    yaw = sigma_px / (focal_px * size / d) / max(math.cos(view_angle), 0.2)
    return np.diag([lateral ** 2, lateral ** 2, depth ** 2, min(yaw, 1.0) ** 2])


def observation_in_map(robot: np.ndarray, t_base_cam: np.ndarray, t_cam_marker: np.ndarray,
                       p_robot: np.ndarray, r_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Marker (x, y, z, yaw) on the map from one sighting, with its covariance.

    robot: (x, y, yaw) of base_footprint on the map; p_robot its 3x3 covariance.
    t_base_cam: camera optical frame in base_footprint (4x4). t_cam_marker: marker in the camera (4x4).
    r_cam: 4x4 covariance of (x, y, z, yaw) of the marker in the camera frame (see camera_noise).
    """
    def f(rx, ry, ryaw, dx=0.0, dy=0.0, dz=0.0, dyaw=0.0):
        t_cm = t_cam_marker.copy()
        t_cm[:3, 3] += [dx, dy, dz]
        c, s = math.cos(dyaw), math.sin(dyaw)
        # a heading perturbation is a rotation about the camera's vertical axis (-y in the optical frame)
        rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        t_cm[:3, :3] = rot @ t_cm[:3, :3]
        t = pose3(rx, ry, 0.0, ryaw) @ t_base_cam @ t_cm
        return np.array([t[0, 3], t[1, 3], t[2, 3], marker_yaw(t)])

    x0 = f(*robot)
    eps = 1e-6
    j_r = np.zeros((4, 3))
    for i in range(3):
        d = np.zeros(3)
        d[i] = eps
        diff = f(*(np.asarray(robot) + d)) - x0
        diff[3] = wrap(diff[3])
        j_r[:, i] = diff / eps
    j_c = np.zeros((4, 4))
    for i in range(4):
        d = [0.0] * 4
        d[i] = eps
        diff = f(*robot, *d) - x0
        diff[3] = wrap(diff[3])
        j_c[:, i] = diff / eps
    cov = j_r @ p_robot @ j_r.T + j_c @ r_cam @ j_c.T
    return x0, cov


# ------------------------------------------------------------------------------------- landmark filter
@dataclass
class LandmarkKF:
    """Static landmark (x, y, z, yaw) on the map."""

    mean: np.ndarray
    cov: np.ndarray
    observations: int = 1
    fixed: bool = False
    process_std: float = 1e-4            # per update: the marker may be bumped, but barely
    floor_std: float = 0.0               # never let a diagonal std drop below this (repeated sightings are correlated)
    rejected: int = 0

    @classmethod
    def first(cls, z: np.ndarray, r: np.ndarray) -> "LandmarkKF":
        return cls(mean=np.asarray(z, float).copy(), cov=np.asarray(r, float).copy())

    def innovation(self, z: np.ndarray) -> np.ndarray:
        v = np.asarray(z, float) - self.mean
        v[3] = wrap(v[3])
        return v

    def mahalanobis(self, z: np.ndarray, r: np.ndarray) -> float:
        v = self.innovation(z)
        return float(v @ np.linalg.solve(self.cov + r, v))

    def update(self, z: np.ndarray, r: np.ndarray, gate: float = 16.27) -> bool:
        """Kalman update with H = I. Returns False when the sighting fails the gate (4 dof, 99.7 %)."""
        if self.fixed:
            return False
        self.cov = self.cov + np.eye(4) * self.process_std ** 2
        if self.mahalanobis(z, r) > gate:
            self.rejected += 1
            return False
        s = self.cov + r
        k = self.cov @ np.linalg.inv(s)
        self.mean = self.mean + k @ self.innovation(z)
        self.mean[3] = wrap(self.mean[3])
        i_k = np.eye(4) - k
        self.cov = i_k @ self.cov @ i_k.T + k @ r @ k.T          # Joseph form: stays symmetric, positive
        if self.floor_std > 0:
            # successive sightings of a static marker share errors (pose bias, camera calibration), so the
            # filter's 1/sqrt(n) shrinking is optimistic: add the missing variance on the diagonal (stays PSD)
            deficit = np.maximum(self.floor_std ** 2 - np.diag(self.cov), 0.0)
            self.cov = self.cov + np.diag(deficit)
        self.observations += 1
        return True

    def sigma_xy(self) -> float:
        """Radius of the 1-sigma position uncertainty (sqrt of the largest x-y eigenvalue)."""
        return float(math.sqrt(max(np.linalg.eigvalsh(self.cov[:2, :2]))))


# ------------------------------------------------------------------------------------ robot pose EKF
@dataclass
class FusionStats:
    amcl_used: int = 0
    amcl_rejected: int = 0
    marker_used: int = 0
    marker_rejected: int = 0
    consecutive_amcl_rejects: int = 0


@dataclass
class PoseEKF:
    """Robot (x, y, yaw) on the map."""

    x: np.ndarray = field(default_factory=lambda: np.zeros(3))
    p: np.ndarray = field(default_factory=lambda: np.diag([1.0, 1.0, 0.3]))
    # Odometry noise model. Variances grow with the DISTANCE walked / ANGLE turned (not with the number of
    # steps), so the result does not depend on the rate at which odometry is sampled:
    #   var_xy  = alpha_trans^2 * distance * (1 m)         -> sigma = alpha_trans metres after 1 m
    #   var_yaw = alpha_rot^2 * |dyaw| * (1 rad) + alpha_cross^2 * distance * (1 m)
    # Legged odometry slips, so the position error is isotropic in the robot frame (not just along the stride).
    alpha_trans: float = 0.05            # m after 1 m walked
    alpha_rot: float = 0.05              # rad after 1 rad turned
    alpha_cross: float = 0.02            # rad of heading error after 1 m walked
    stats: FusionStats = field(default_factory=FusionStats)
    initialised: bool = False

    def reset(self, x, p) -> None:
        self.x = np.asarray(x, float).copy()
        self.p = np.asarray(p, float).copy()
        self.initialised = True

    def predict(self, dx: float, dy: float, dyaw: float) -> None:
        """Move by an odometry increment expressed in the robot frame at the start of the step."""
        th = self.x[2]
        c, s = math.cos(th), math.sin(th)
        self.x = self.x + np.array([c * dx - s * dy, s * dx + c * dy, dyaw])
        self.x[2] = wrap(self.x[2])
        f = np.array([[1, 0, -s * dx - c * dy], [0, 1, c * dx - s * dy], [0, 0, 1.0]])
        g = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        dist = math.hypot(dx, dy)
        var_xy = self.alpha_trans ** 2 * dist
        var_yaw = self.alpha_rot ** 2 * abs(dyaw) + self.alpha_cross ** 2 * dist
        q = np.diag([var_xy, var_xy, var_yaw])
        self.p = f @ self.p @ f.T + g @ q @ g.T

    def _update(self, v: np.ndarray, h: np.ndarray, r: np.ndarray, gate: float) -> tuple[bool, float]:
        s = h @ self.p @ h.T + r
        d2 = float(v @ np.linalg.solve(s, v))
        if d2 > gate:
            return False, d2
        k = self.p @ h.T @ np.linalg.inv(s)
        self.x = self.x + k @ v
        self.x[2] = wrap(self.x[2])
        i_k = np.eye(3) - k @ h
        self.p = i_k @ self.p @ i_k.T + k @ r @ k.T
        return True, d2

    def update_pose(self, z, r, gate: float = CHI2_3DOF_99) -> bool:
        """Direct pose measurement (AMCL)."""
        v = np.asarray(z, float) - self.x
        v[2] = wrap(v[2])
        ok, _ = self._update(v, np.eye(3), np.asarray(r, float), gate)
        st = self.stats
        if ok:
            st.amcl_used += 1
            st.consecutive_amcl_rejects = 0
        else:
            st.amcl_rejected += 1
            st.consecutive_amcl_rejects += 1
        return ok

    @staticmethod
    def predict_marker(x: np.ndarray, landmark: np.ndarray) -> np.ndarray:
        """Expected marker (dx, dy, dyaw) in the robot frame."""
        c, s = math.cos(x[2]), math.sin(x[2])
        ex, ey = landmark[0] - x[0], landmark[1] - x[1]
        return np.array([c * ex + s * ey, -s * ex + c * ey, wrap(landmark[3] - x[2])])

    def update_marker(self, z_rel, r_rel, landmark_mean, landmark_cov, gate: float = CHI2_3DOF_99) -> bool:
        """Correction from one mapped marker seen at (dx, dy, dyaw) in the robot frame.

        The landmark's own map uncertainty (x, y, yaw block) is added to the measurement noise, so a
        freshly mapped marker pulls less than one seen a hundred times.
        """
        lm = np.asarray(landmark_mean, float)
        th = self.x[2]
        c, s = math.cos(th), math.sin(th)
        ex, ey = lm[0] - self.x[0], lm[1] - self.x[1]
        h = np.array([[-c, -s, -s * ex + c * ey], [s, -c, -c * ex - s * ey], [0, 0, -1.0]])
        h_l = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        lc = np.asarray(landmark_cov, float)[np.ix_([0, 1, 3], [0, 1, 3])]
        r = np.asarray(r_rel, float) + h_l @ lc @ h_l.T
        v = np.asarray(z_rel, float) - self.predict_marker(self.x, lm)
        v[2] = wrap(v[2])
        ok, _ = self._update(v, h, r, gate)
        if ok:
            self.stats.marker_used += 1
        else:
            self.stats.marker_rejected += 1
        return ok


def relative_marker(t_base_cam: np.ndarray, t_cam_marker: np.ndarray, r_cam: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Marker (dx, dy, dyaw) in base_footprint and its 3x3 covariance, from a camera sighting."""
    z, cov = observation_in_map(np.zeros(3), t_base_cam, t_cam_marker, np.zeros((3, 3)), r_cam)
    idx = [0, 1, 3]
    return z[idx], cov[np.ix_(idx, idx)]


# ----------------------------------------------------------------------------- marker relocalisation
def robot_from_marker(z_rel, landmark) -> np.ndarray:
    """Robot (x, y, yaw) on the map implied by one sighting: the inverse of :meth:`PoseEKF.predict_marker`.

    z_rel: marker (dx, dy, dyaw) in the robot frame; landmark: mapped marker (x, y, z, yaw).
    """
    yaw = wrap(float(landmark[3]) - float(z_rel[2]))
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([landmark[0] - (c * z_rel[0] - s * z_rel[1]),
                     landmark[1] - (s * z_rel[0] + c * z_rel[1]), yaw])


class MarkerConsensus:
    """Detects that several rejected marker sightings agree with each other but not with the EKF.

    When the filter is confident in a wrong place (a kidnapped robot in identical aisles), every marker
    sighting is rejected by the gate, so the filter can never learn. Each rejected sighting still implies a
    robot pose; if enough of them, from different markers, imply the same pose, that pose is far more likely
    right than the filter. A single odd sighting (a misread id, a bad PnP) never reaches the quorum.

    Poses are stored in any quantity that does not change while the robot walks (pose_fusion stores the
    ``map -> odom`` transform each sighting implies), so the buffer stays valid as time passes.
    """

    def __init__(self, window: float = 3.0, min_sightings: int = 4, min_ids: int = 2, min_single_id: int = 6,
                 max_spread: float = 0.3, max_yaw_spread: float = math.radians(10)) -> None:
        self.window, self.min_sightings, self.min_ids = window, min_sightings, min_ids
        self.min_single_id = min_single_id
        self.max_spread, self.max_yaw_spread = max_spread, max_yaw_spread
        self.buf: list[tuple[float, int, np.ndarray]] = []

    def clear(self) -> None:
        self.buf.clear()

    def add(self, t: float, marker_id: int, pose) -> None:
        self.buf.append((t, int(marker_id), np.asarray(pose, float)))

    def _agrees(self, pose: np.ndarray, centre: np.ndarray) -> bool:
        return (math.hypot(pose[0] - centre[0], pose[1] - centre[1]) < self.max_spread
                and abs(wrap(pose[2] - centre[2])) < self.max_yaw_spread)

    @staticmethod
    def _mean(poses: list[np.ndarray]) -> np.ndarray:
        a = np.array(poses)
        return np.array([a[:, 0].mean(), a[:, 1].mean(), math.atan2(np.sin(a[:, 2]).mean(), np.cos(a[:, 2]).mean())])

    def consensus(self, now: float) -> tuple[np.ndarray, int, int] | None:
        """(mean pose, sightings, distinct ids) of the largest agreeing group, or None if there is no quorum."""
        self.buf = [b for b in self.buf if now - b[0] <= self.window]
        best = None
        for _, _, seed in self.buf:
            group = [b for b in self.buf if self._agrees(b[2], seed)]
            centre = self._mean([b[2] for b in group])
            group = [b for b in group if self._agrees(b[2], centre)]     # re-check against the real centre
            if best is None or len(group) > len(best[0]):
                best = (group, centre)
        if best is None:
            return None
        group, centre = best
        ids = len({b[1] for b in group})
        if len(group) < self.min_sightings:
            return None
        if ids < self.min_ids and len(group) < self.min_single_id:
            return None
        return centre, len(group), ids
