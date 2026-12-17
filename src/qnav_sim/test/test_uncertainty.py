import math

import numpy as np

from qnav_sim.uncertainty import CHI2_2DOF_95, cov_ellipse, expected_error, inside_ellipse, mahalanobis2


def rot(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def test_axes_of_diagonal_covariance():
    major, minor, ang = cov_ellipse(np.diag([4.0, 1.0]))
    assert abs(major - 2 * math.sqrt(CHI2_2DOF_95 * 4)) < 1e-6
    assert abs(minor - 2 * math.sqrt(CHI2_2DOF_95)) < 1e-6
    assert min(ang % math.pi, math.pi - ang % math.pi) < 1e-6


def test_rotated_covariance_angle():
    r = rot(math.radians(30))
    _, _, ang = cov_ellipse(r @ np.diag([4.0, 1.0]) @ r.T)
    d = (ang - math.radians(30)) % math.pi
    assert min(d, math.pi - d) < 1e-6


def test_axis_swap_when_y_is_larger():
    major, minor, ang = cov_ellipse(np.diag([1.0, 4.0]))
    assert major > minor
    assert abs((ang % math.pi) - math.pi / 2) < 1e-6


def test_monte_carlo_coverage_is_95_percent():
    cov = np.array([[2.0, 0.8], [0.8, 0.5]])
    samples = np.random.default_rng(1234).multivariate_normal([0, 0], cov, size=20000)
    frac = np.mean([inside_ellipse(s, cov) for s in samples])
    assert abs(frac - 0.95) < 0.01


def test_singular_covariance_is_not_inside_and_does_not_raise():
    cov = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert inside_ellipse(np.zeros(2), cov) is False
    assert mahalanobis2(np.array([0.1, 0.0]), cov) == math.inf


def test_small_negative_eigenvalue_does_not_raise():
    cov = np.array([[1.0, 0.0], [0.0, -1e-12]])
    major, minor, _ = cov_ellipse(cov)
    assert minor == 0.0 and major > 0.0


def test_expected_error():
    assert abs(expected_error(np.diag([0.09, 0.16])) - 0.5) < 1e-9


def test_expected_error_uses_only_position_block_of_6x6():
    c = np.zeros((6, 6))
    c[0, 0], c[1, 1], c[5, 5] = 0.09, 0.16, 9.0
    assert abs(expected_error(c) - 0.5) < 1e-9
