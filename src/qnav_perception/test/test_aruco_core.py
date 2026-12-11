import math

import cv2
import numpy as np

from qnav_perception.aruco_core import detect_markers, pose_covariance

W, H, F = 1280, 800, 640.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
SIZE = 0.20


def render(marker_id, rvec, tvec):
    """Draw the marker face on a white wall and warp it through the exact pinhole projection."""
    aruco = cv2.aruco
    dic = aruco.Dictionary_get(aruco.DICT_4X4_50) if hasattr(aruco, "Dictionary_get") else aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    side = 400
    tag = aruco.drawMarker(dic, marker_id, side) if hasattr(aruco, "drawMarker") else aruco.generateImageMarker(dic, marker_id, side)
    tag = cv2.copyMakeBorder(tag, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)   # white quiet zone
    half = SIZE / 2 * (side + 100) / side
    obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], np.float32)
    px, _ = cv2.projectPoints(obj, np.array(rvec, float), np.array(tvec, float), K, np.zeros(5))
    src = np.array([[0, 0], [side + 99, 0], [side + 99, side + 99], [0, side + 99]], np.float32)
    m = cv2.getPerspectiveTransform(src, px.reshape(4, 2).astype(np.float32))
    return cv2.warpPerspective(tag, m, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)


def pose_from(yaw_deg, t):
    # marker frame -> camera: face toward the camera (diag(1,-1,-1)), then turn about the wall's vertical axis
    base = np.diag([1.0, -1.0, -1.0])
    a = math.radians(yaw_deg)
    turn = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    rot = turn @ base
    return cv2.Rodrigues(rot)[0].reshape(3), np.array(t, float), rot


def angle_between(r1, r2):
    return math.degrees(math.acos(np.clip((np.trace(r1.T @ r2) - 1) / 2, -1, 1)))


def test_recovers_id_and_pose():
    for yaw, t in [(0, [0.1, 0.05, 1.5]), (30, [-0.3, 0.0, 2.0]), (-45, [0.4, 0.1, 1.2])]:
        rvec, tvec, rot = pose_from(yaw, t)
        dets = detect_markers(render(7, rvec, tvec), K, np.zeros(5), SIZE)
        assert [d.id for d in dets] == [7]
        d = dets[0]
        assert np.linalg.norm(d.tvec - tvec) < 0.02, (yaw, d.tvec, tvec)
        assert angle_between(d.rot, rot) < 2.0
        assert d.reproj_error < 2.0


def test_rejections():
    rvec, tvec, _ = pose_from(0, [0, 0, 5.0])
    assert detect_markers(render(3, rvec, tvec), K, np.zeros(5), SIZE, max_distance=4.0) == []
    rvec, tvec, _ = pose_from(78, [0, 0, 1.5])
    assert detect_markers(render(3, rvec, tvec), K, np.zeros(5), SIZE, max_view_angle_deg=70.0) == []


def test_covariance_grows_with_distance():
    near, far = pose_covariance(1.0, 0.0, F, SIZE), pose_covariance(3.0, 0.0, F, SIZE)
    assert far[2, 2] > near[2, 2] and far[0, 0] > near[0, 0]
    assert near[3, 3] == near[4, 4] == near[5, 5]
