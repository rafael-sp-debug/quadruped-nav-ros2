"""Covariance-ellipse maths for the uncertainty overlay (numpy only, no ROS).

A 2-D Gaussian with covariance ``C`` has constant-density contours that are ellipses: the points ``e`` with
``e^T C^-1 e = k``. The squared Mahalanobis distance of a sample follows a chi-square law with 2 degrees of freedom,
so choosing ``k`` from that law gives an ellipse that holds a known share of the samples (95 % by default).
"""
from __future__ import annotations

import math

import numpy as np

CHI2_2DOF_95 = 5.991          # chi-square (2 dof) quantile at 95 %: squared Mahalanobis radius of the 95 % ellipse

_SINGULAR_RTOL = 1e-12        # eigenvalue below this fraction of the largest one counts as zero


def _sym2(cov) -> np.ndarray:
    """Top-left 2x2 block, symmetrised: rounding in a 6x6 pose covariance can leave it slightly asymmetric."""
    c = np.asarray(cov, float)[:2, :2]
    return 0.5 * (c + c.T)


def cov_ellipse(cov, chi2: float = CHI2_2DOF_95) -> tuple[float, float, float]:
    """Return (major axis, minor axis, major-axis angle in rad) of the ellipse holding `chi2` of a 2-D Gaussian.

    Axes are full lengths (diameters), ready to use as marker scales. Tiny negative eigenvalues, which appear
    from rounding in nearly singular covariances, are clipped to zero instead of raising in ``sqrt``.
    """
    vals, vecs = np.linalg.eigh(_sym2(cov))          # ascending eigenvalues
    vals = np.clip(vals, 0.0, None)
    major = 2.0 * math.sqrt(chi2 * vals[1])
    minor = 2.0 * math.sqrt(chi2 * vals[0])
    return major, minor, math.atan2(vecs[1, 1], vecs[0, 1])


def mahalanobis2(err_xy, cov) -> float:
    """Squared Mahalanobis distance of `err_xy` under `cov`; ``inf`` if the covariance is singular.

    Returning infinity (instead of raising) means a degenerate covariance reads as "cannot vouch for this error".
    """
    c = _sym2(cov)
    vals = np.linalg.eigvalsh(c)
    if not np.all(np.isfinite(vals)) or vals[0] <= _SINGULAR_RTOL * max(vals[1], 0.0) or vals[1] <= 0.0:
        return math.inf
    e = np.asarray(err_xy, float)[:2]
    return float(e @ np.linalg.solve(c, e))


def inside_ellipse(err_xy, cov, chi2: float = CHI2_2DOF_95) -> bool:
    """True if the error lies inside the `chi2` ellipse of `cov` (the filter's confidence region).

    A singular covariance gives False: a filter that claims zero uncertainty in some direction is not consistent.
    """
    return mahalanobis2(err_xy, cov) <= chi2


def expected_error(cov) -> float:
    """Root-sum of the x and y variances: the position error (m) the filter expects, comparable to a measured one."""
    c = np.asarray(cov, float)
    return math.sqrt(max(c[0, 0] + c[1, 1], 0.0))
