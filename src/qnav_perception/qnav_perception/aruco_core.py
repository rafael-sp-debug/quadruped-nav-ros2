"""ArUco detection and pose maths, free of ROS so it can be unit-tested on a synthetic image."""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

DICTIONARY = "DICT_4X4_50"


@dataclass
class Detection:
    id: int
    corners: np.ndarray          # (4, 2) pixels, TL, TR, BR, BL
    rvec: np.ndarray             # (3,) Rodrigues, marker -> camera
    tvec: np.ndarray             # (3,) marker centre in the camera frame (m)
    rot: np.ndarray              # (3, 3) marker -> camera; +z is the outward normal
    distance: float
    view_angle: float            # rad, between the ray marker->camera and the marker normal
    reproj_error: float          # mean corner error (px)


def marker_object_points(size: float) -> np.ndarray:
    """Corners in the marker frame in ArUco order (TL, TR, BR, BL); x right, y up, z out of the face."""
    h = size / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)


def make_detector(dictionary: str = DICTIONARY):
    """Return a callable gray -> (corners, ids), tuned for small, far markers.

    A wide adaptive-threshold window range (3..53, step 4) keeps markers detectable both when they are
    a few pixels across and when they fill the frame; sub-pixel refinement is what makes the pose
    accurate enough to be used for localisation.
    """
    aruco = cv2.aruco
    dic_id = getattr(aruco, dictionary)
    if hasattr(aruco, "ArucoDetector"):                       # OpenCV >= 4.7
        params = aruco.DetectorParameters()
        dic = aruco.getPredefinedDictionary(dic_id)
    else:                                                     # OpenCV 4.5 API
        params = aruco.DetectorParameters_create()
        dic = aruco.Dictionary_get(dic_id)
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 4
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    if hasattr(aruco, "ArucoDetector"):
        det = aruco.ArucoDetector(dic, params)

        def run(gray):
            c, i, _ = det.detectMarkers(gray)
            return c, i
    else:
        def run(gray):
            c, i, _ = aruco.detectMarkers(gray, dic, parameters=params)
            return c, i
    return run


def estimate_pose(corners: np.ndarray, size: float, k: np.ndarray, dist: np.ndarray):
    """PnP pose of one marker. Returns (rvec, tvec, mean reprojection error in px) or None.

    Candidates come from IPPE_SQUARE (both planar solutions) and from the iterative solver; each is
    polished with Levenberg-Marquardt and the lowest reprojection error wins. The extra iterative
    candidate is there because OpenCV 4.5's IPPE returns badly wrong poses for some tilted views
    (errors of tens of pixels), which would otherwise silently reject a perfectly good marker.
    Solutions that put the marker behind the camera or facing away from it are discarded.
    """
    obj = marker_object_points(size).astype(np.float64)
    img = np.asarray(corners, np.float64).reshape(4, 2)
    cands = []
    for flag in (cv2.SOLVEPNP_IPPE_SQUARE, cv2.SOLVEPNP_ITERATIVE):
        try:
            n, rvs, tvs, _ = cv2.solvePnPGeneric(obj, img, k, dist, flags=flag)
        except cv2.error:
            continue
        cands += list(zip(rvs, tvs))
    best = None
    for rv, tv in cands:
        rv, tv = cv2.solvePnPRefineLM(obj, img, k, dist, rv.copy(), tv.copy())
        tv = tv.reshape(3)
        rot, _ = cv2.Rodrigues(rv)
        if tv[2] <= 0 or np.dot(-tv, rot[:, 2]) <= 0:
            continue
        proj, _ = cv2.projectPoints(obj, rv, tv, k, dist)
        err = float(np.linalg.norm(proj.reshape(4, 2) - img, axis=1).mean())
        if best is None or err < best[2]:
            best = (rv.reshape(3), tv, err)
    return best


def detect_markers(gray: np.ndarray, k: np.ndarray, dist: np.ndarray, size: float = 0.20,
                   max_distance: float = 4.0, max_view_angle_deg: float = 70.0, max_reproj_px: float = 2.0,
                   detector=None) -> list[Detection]:
    """Detect markers and keep only the poses that are trustworthy enough to localise with.

    Rejected: reprojection error above max_reproj_px (bad corners), range above max_distance (depth
    error grows with distance squared) and grazing views above max_view_angle_deg (the IPPE
    ambiguity makes the heading unreliable there).
    """
    detector = detector or make_detector()
    corners, ids = detector(gray)
    out = []
    if ids is None:
        return out
    for c, i in zip(corners, ids.reshape(-1)):
        pose = estimate_pose(c, size, k, dist)
        if pose is None:
            continue
        rvec, tvec, err = pose
        rot, _ = cv2.Rodrigues(rvec)
        d = float(np.linalg.norm(tvec))
        cosang = float(np.clip(np.dot(-tvec / d, rot[:, 2]), -1.0, 1.0))
        ang = math.acos(cosang)
        if err > max_reproj_px or d > max_distance or math.degrees(ang) > max_view_angle_deg:
            continue
        out.append(Detection(int(i), np.asarray(c, float).reshape(4, 2), rvec, tvec, rot, d, ang, err))
    return out


def camera_noise(distance: float, view_angle: float, sigma_px: float = 1.0, focal_px: float = 400.0,
                 size: float = 0.2) -> np.ndarray:
    """Covariance (x, y, z, yaw) of a PnP marker pose in the camera frame.

    Local copy of the model in qnav_localization.filters.camera_noise (kept here so this package has no
    dependency on the localisation one): one pixel spans d/f metres laterally, depth error grows with
    d^2/(f*size), and heading degrades at grazing angles.
    """
    d = max(distance, 0.1)
    lateral = sigma_px * d / focal_px
    depth = sigma_px * d * d / (focal_px * size)
    yaw = sigma_px / (focal_px * size / d) / max(math.cos(view_angle), 0.2)
    return np.diag([lateral ** 2, lateral ** 2, depth ** 2, min(yaw, 1.0) ** 2])


def pose_covariance(distance: float, view_angle: float, focal_px: float, size: float, sigma_px: float = 1.0) -> np.ndarray:
    """6x6 covariance (x, y, z, roll, pitch, yaw); the yaw variance is used for all three angles."""
    r = camera_noise(distance, view_angle, sigma_px, focal_px, size)
    cov = np.zeros((6, 6))
    cov[:3, :3] = r[:3, :3]
    cov[3, 3] = cov[4, 4] = cov[5, 5] = r[3, 3]
    return cov
