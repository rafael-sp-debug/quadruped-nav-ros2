import numpy as np

from qnav_perception.cloud_ops import box_from_footprint, cloud_xyz, crop_points, transform_points

FOOTPRINT = [[0.39, 0.23], [0.39, -0.23], [-0.49, -0.23], [-0.49, 0.23]]


def test_crop_removes_body_ground_and_keeps_wall():
    box = box_from_footprint(FOOTPRINT, 0.05, 0.7)
    pts = np.array([
        [0.0, 0.0, 0.3],      # inside the body
        [0.42, 0.0, 0.2],     # inside the margin
        [2.0, 0.0, 0.01],     # ground
        [2.0, 0.0, 2.0],      # overhead
        [20.0, 0.0, 0.5],     # too far
        [np.nan, 0.0, 0.5],   # invalid
        [3.0, 1.0, 0.5],      # wall
        [0.0, 0.0, 0.9],      # above the body box: kept (e.g. a person leaning over)
    ], np.float32)
    out = crop_points(pts, box, 0.05, 1.5, 12.0)
    assert np.allclose(out, [[3.0, 1.0, 0.5], [0.0, 0.0, 0.9]])


def test_transform_and_parse_roundtrip():
    pts = np.array([[1, 0, 0], [0, 2, 0]], np.float32)
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])  # +90 deg yaw
    out = transform_points(pts, rot, [1, 1, 1])
    assert np.allclose(out, [[1, 2, 1], [-1, 1, 1]])
    # an xyz + intensity buffer with 16-byte stride
    raw = np.zeros((2, 4), np.float32)
    raw[:, :3] = pts
    got = cloud_xyz(raw.tobytes(), 16, {"x": (0, 7), "y": (4, 7), "z": (8, 7)}, 2)
    assert np.array_equal(got, pts)


def test_speed_10k_points():
    import time
    rng = np.random.default_rng(0)
    pts = rng.uniform(-10, 10, (12000, 3)).astype(np.float32)
    box = box_from_footprint(FOOTPRINT)
    t = time.perf_counter()
    for _ in range(20):
        crop_points(transform_points(pts, np.eye(3), [0, 0, 0.1]), box)
    assert (time.perf_counter() - t) / 20 < 0.015
