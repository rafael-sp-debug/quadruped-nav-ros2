"""Unit tests for the estimation maths (no ROS needed)."""
import math

import numpy as np
import pytest

from qnav_localization.filters import (LandmarkKF, MarkerConsensus, PoseEKF, robot_from_marker, camera_noise, observation_in_map, pose3,
                                       relative_marker, wrap, marker_yaw)

# camera optical frame (x right, y down, z forward) mounted on a robot looking along +x of base_footprint
R_OPT = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])        # columns: optical x/y/z in the base frame


def t_base_cam() -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = R_OPT
    t[:3, 3] = [0.3, 0.0, 0.4]
    return t


def marker_on_wall(x, y, z, yaw) -> np.ndarray:
    """Marker pose on the map: +z of the marker frame is the outward normal facing `yaw`."""
    n = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    down = np.array([0, 0, -1.0])
    t = np.eye(4)
    t[:3, 0] = np.cross(down, n)
    t[:3, 1] = down
    t[:3, 2] = n
    t[:3, 3] = [x, y, z]
    return t


def see(robot, marker_map) -> np.ndarray:
    """Marker pose in the camera, as the detector would report it."""
    t_map_cam = pose3(robot[0], robot[1], 0.0, robot[2]) @ t_base_cam()
    return np.linalg.inv(t_map_cam) @ marker_map


MARKER = marker_on_wall(4.0, 1.0, 0.45, -math.pi / 2)        # on the left wall, facing -y (towards the robot)
ROBOT = np.array([1.0, 0.2, 0.1])


def sighting(rng, noise=True):
    t_cm = see(ROBOT, MARKER)
    d = float(np.linalg.norm(t_cm[:3, 3]))
    r_cam = camera_noise(d, 0.3)
    if noise:
        t_cm = t_cm.copy()
        t_cm[:3, 3] += rng.multivariate_normal(np.zeros(3), r_cam[:3, :3])
    return t_cm, r_cam


TRUTH = np.array([4.0, 1.0, 0.45, -math.pi / 2])
P_ROBOT = np.diag([0.03 ** 2, 0.03 ** 2, 0.01 ** 2])


def test_observation_in_map_round_trip():
    z, cov = observation_in_map(ROBOT, t_base_cam(), see(ROBOT, MARKER), P_ROBOT, camera_noise(3.0, 0.3))
    assert np.allclose(z[:3], TRUTH[:3], atol=1e-9)
    assert abs(wrap(z[3] - TRUTH[3])) < 1e-9
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    assert marker_yaw(MARKER) == pytest.approx(-math.pi / 2)


def test_landmark_covariance_shrinks_monotonically():
    rng = np.random.default_rng(1)
    t_cm, r_cam = sighting(rng)
    z, r = observation_in_map(ROBOT, t_base_cam(), t_cm, P_ROBOT, r_cam)
    kf = LandmarkKF.first(z, r)
    last = kf.sigma_xy()
    for _ in range(30):
        t_cm, r_cam = sighting(rng)
        z, r = observation_in_map(ROBOT, t_base_cam(), t_cm, P_ROBOT, r_cam)
        assert kf.update(z, r)
        now = kf.sigma_xy()
        assert now < last
        last = now
    assert kf.observations == 31


def test_landmark_converges_to_truth():
    rng = np.random.default_rng(2)
    kf = None
    for _ in range(200):
        t_cm, r_cam = sighting(rng)
        z, r = observation_in_map(ROBOT, t_base_cam(), t_cm, P_ROBOT, r_cam)
        if kf is None:
            kf = LandmarkKF.first(z, r)
        else:
            kf.update(z, r)
    assert np.linalg.norm(kf.mean[:2] - TRUTH[:2]) < 0.03
    assert abs(wrap(kf.mean[3] - TRUTH[3])) < 0.05
    assert kf.sigma_xy() < 0.03


def test_landmark_gate_rejects_outlier_one_metre_away():
    rng = np.random.default_rng(3)
    kf = None
    for _ in range(10):
        t_cm, r_cam = sighting(rng)
        z, r = observation_in_map(ROBOT, t_base_cam(), t_cm, P_ROBOT, r_cam)
        if kf is None:
            kf = LandmarkKF.first(z, r)
        else:
            kf.update(z, r)
    before = kf.mean.copy()
    outlier = TRUTH + np.array([1.0, 0.0, 0.0, 0.0])
    assert not kf.update(outlier, r)
    assert kf.rejected == 1
    assert np.allclose(kf.mean, before)


def test_fixed_landmark_is_not_updated():
    kf = LandmarkKF.first(TRUTH, np.eye(4) * 1e-4)
    kf.fixed = True
    assert not kf.update(TRUTH + 0.01, np.eye(4) * 1e-4)


def test_ekf_predict_grows_covariance():
    ekf = PoseEKF()
    ekf.reset([0, 0, 0], np.diag([0.01, 0.01, 0.01]))
    tr0 = np.trace(ekf.p)
    for _ in range(50):
        ekf.predict(0.05, 0.0, 0.01)
    assert np.trace(ekf.p) > tr0
    assert ekf.x[2] == pytest.approx(0.5, abs=1e-9)
    assert 2.3 < ekf.x[0] < 2.5          # walked 2.5 m along an arc that bends towards +y
    assert ekf.x[1] > 0.3


def test_ekf_update_pose_pulls_toward_measurement():
    ekf = PoseEKF()
    ekf.reset([0, 0, 0], np.diag([0.25, 0.25, 0.05]))
    assert ekf.update_pose([0.3, -0.2, 0.1], np.diag([0.05 ** 2, 0.05 ** 2, 0.03 ** 2]))
    assert abs(ekf.x[0] - 0.3) < 0.1 * 0.3 + 0.01 and ekf.x[0] > 0.2
    assert ekf.x[1] < -0.15 and ekf.x[2] > 0.05
    assert ekf.stats.amcl_used == 1


def test_ekf_marker_updates_fix_a_half_metre_offset():
    rng = np.random.default_rng(4)
    markers = [marker_on_wall(4.0, 1.0, 0.45, -math.pi / 2), marker_on_wall(3.0, -1.2, 0.45, math.pi / 2)]
    true = np.array([1.5, 0.0, 0.0])
    ekf = PoseEKF()
    ekf.reset(true + [0.5 * math.cos(0.5), 0.5 * math.sin(0.5), math.radians(10)], np.diag([0.5, 0.5, 0.1]))
    lm_cov = np.diag([1e-4, 1e-4, 1e-4, 1e-3])
    for _ in range(10):
        for m in markers:
            t_cm = see(true, m)
            r_cam = camera_noise(float(np.linalg.norm(t_cm[:3, 3])), 0.3)
            t_cm[:3, 3] += rng.multivariate_normal(np.zeros(3), r_cam[:3, :3])
            z, r = relative_marker(t_base_cam(), t_cm, r_cam)
            lm = np.array([m[0, 3], m[1, 3], m[2, 3], marker_yaw(m)])
            assert ekf.update_marker(z, r, lm, lm_cov)
    assert np.linalg.norm(ekf.x[:2] - true[:2]) < 0.05
    assert abs(wrap(ekf.x[2] - true[2])) < math.radians(1)
    assert ekf.stats.marker_used == 20


def test_ekf_gate_rejects_three_metre_amcl_jump():
    ekf = PoseEKF()
    ekf.reset([0, 0, 0], np.diag([0.01, 0.01, 0.01]))
    assert not ekf.update_pose([3.0, 0.0, 0.0], np.diag([0.05 ** 2, 0.05 ** 2, 0.03 ** 2]))
    assert np.allclose(ekf.x, 0)
    assert ekf.stats.amcl_rejected == 1 and ekf.stats.consecutive_amcl_rejects == 1
    assert ekf.update_pose([0.01, 0.0, 0.0], np.diag([0.05 ** 2, 0.05 ** 2, 0.03 ** 2]))
    assert ekf.stats.consecutive_amcl_rejects == 0


def test_ekf_predict_variance_does_not_depend_on_step_size():
    def run(steps):
        ekf = PoseEKF()
        ekf.reset([0, 0, 0], np.diag([1e-6, 1e-6, 1e-6]))
        for _ in range(steps):
            ekf.predict(1.0 / steps, 0.0, 0.0)
        return ekf.p
    one, many = run(1), run(100)
    for i in range(3):
        assert 0.5 < many[i, i] / one[i, i] < 2.0
    # 1 m of walking: about 5 cm of position std, not the 5 mm a per-step model gives at 100 steps/m
    assert 0.035 < math.sqrt(many[1, 1]) < 0.12


def test_ekf_does_not_lock_out_amcl_with_biased_odometry():
    """30 Hz odometry that over-reports distance by 10 %, AMCL every 0.15 m: the gate must keep accepting."""
    rng = np.random.default_rng(6)
    ekf = PoseEKF()
    ekf.reset([0, 0, 0], np.diag([0.05 ** 2, 0.05 ** 2, 0.03 ** 2]))
    r_amcl = np.diag([0.05 ** 2, 0.05 ** 2, 0.03 ** 2])
    step, true_x, since = 0.01, 0.0, 0.0
    for _ in range(int(12.0 / step)):                 # 12 m at 0.3 m/s
        true_x += step
        since += step
        ekf.predict(step * 1.10, 0.0, 0.0)            # biased odometry
        if since >= 0.15:
            since = 0.0
            z = np.array([true_x, 0.0, 0.0]) + rng.normal(0, [0.03, 0.03, 0.01])
            ekf.update_pose(z, r_amcl)
    assert np.linalg.norm(ekf.x[:2] - [true_x, 0.0]) < 0.3
    assert ekf.stats.amcl_rejected <= 0.05 * (ekf.stats.amcl_used + ekf.stats.amcl_rejected)
    assert ekf.stats.consecutive_amcl_rejects < 3


def test_landmark_floor_keeps_covariance_from_collapsing():
    rng = np.random.default_rng(7)
    kf = None
    for _ in range(300):
        t_cm, r_cam = sighting(rng)
        z, r = observation_in_map(ROBOT, t_base_cam(), t_cm, P_ROBOT, r_cam)
        if kf is None:
            kf = LandmarkKF.first(z, r)
            kf.floor_std = 0.01
        else:
            kf.update(z, r)
    assert np.all(np.sqrt(np.diag(kf.cov)) >= 0.01 - 1e-9)


def test_robot_from_marker_inverts_predict_marker():
    lm = np.array([4.0, 1.0, 0.45, -math.pi / 2])
    robot = np.array([1.3, -0.4, 0.7])
    z = PoseEKF.predict_marker(robot, lm)
    back = robot_from_marker(z, lm)
    assert np.allclose(back[:2], robot[:2], atol=1e-9)
    assert abs(wrap(back[2] - robot[2])) < 1e-9


def test_consensus_fires_on_agreeing_sightings_of_two_markers():
    mc = MarkerConsensus()
    rng = np.random.default_rng(8)
    for k in range(6):
        mc.add(0.4 * k, k % 2, np.array([3.3, 0.0, 0.0]) + rng.normal(0, [0.05, 0.05, 0.01]))
    pose, n, ids = mc.consensus(2.5)
    assert n >= 4 and ids == 2
    assert np.linalg.norm(pose[:2] - [3.3, 0.0]) < 0.1


def test_consensus_does_not_fire_on_a_single_outlier_or_scattered_sightings():
    mc = MarkerConsensus()
    mc.add(0.0, 3, np.array([3.3, 0.0, 0.0]))
    assert mc.consensus(0.1) is None
    for k, p in enumerate([(0, 0, 0), (2, 1, 0), (-3, 2, 1.0), (5, -2, 2.0), (1, 4, -1.0)]):
        mc.add(0.1 * k, k, np.array(p, float))
    assert mc.consensus(1.0) is None                    # five markers, five different answers
    one = MarkerConsensus()
    for k in range(5):                                  # 5 sightings of ONE marker: below min_single_id (6)
        one.add(0.2 * k, 7, np.array([1.0, 1.0, 0.0]))
    assert one.consensus(1.0) is None
    one.add(1.0, 7, np.array([1.0, 1.0, 0.0]))
    assert one.consensus(1.1) is not None


def test_consensus_forgets_old_sightings_and_needs_yaw_agreement():
    mc = MarkerConsensus(window=3.0)
    for k in range(4):
        mc.add(0.1 * k, k % 2, np.array([1.0, 1.0, 0.0]))
    assert mc.consensus(2.0) is not None
    assert mc.consensus(10.0) is None                   # older than the window
    mc2 = MarkerConsensus()
    for k in range(4):
        mc2.add(0.1 * k, k % 2, np.array([1.0, 1.0, 0.0 if k < 2 else math.radians(40)]))
    assert mc2.consensus(1.0) is None                   # same place, headings disagree: only 2 in a group
