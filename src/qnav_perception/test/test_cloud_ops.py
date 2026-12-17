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


def test_rounds_join_every_lidar_in_any_order():
    from qnav_perception.cloud_ops import CloudRounds
    r, both = CloudRounds(), ["front", "rear"]
    assert r.add("front", 1, both) is None
    assert r.add("rear", 2, both) == {"front": 1, "rear": 2}
    assert r.add("rear", 3, both) is None
    assert r.add("front", 4, both) == {"rear": 3, "front": 4}


def test_rounds_recover_after_a_lost_cloud():
    from qnav_perception.cloud_ops import CloudRounds
    r, both = CloudRounds(), ["front", "rear"]
    r.add("front", 1, both)                                     # the rear cloud of this turn is lost
    assert r.add("front", 2, both) == {"front": 1}
    assert r.add("rear", 3, both) == {"front": 2, "rear": 3}


def test_rounds_do_not_wait_for_a_silent_lidar():
    from qnav_perception.cloud_ops import CloudRounds
    r = CloudRounds()
    assert r.add("front", 1, ["front"]) == {"front": 1}
    assert r.add("front", 2, ["front"]) == {"front": 2}


def ring(r, z, a0=-np.pi, a1=np.pi, n=720):
    a = np.linspace(a0, a1, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a), np.full(n, z)], 1)


def reach_at(free, angle):
    a = np.arctan2(free[:, 1], free[:, 0])
    k = int(np.argmin(np.abs(a - angle)))
    return float(np.hypot(*free[k, :2])) if abs(a[k] - angle) < 0.02 else None


def test_floor_seen_beyond_proves_the_way_is_free():
    from qnav_perception.cloud_ops import free_endpoints
    free = free_endpoints(ring(5.0, 0.0), np.zeros((0, 3)))
    assert len(free) == 720 and abs(reach_at(free, 1.0) - 5.0) < 1e-3


def test_an_obstacle_ends_the_free_way_even_with_floor_behind_it():
    from qnav_perception.cloud_ops import free_endpoints
    person = ring(2.0, 0.8, -0.1, 0.1, 40)
    free = free_endpoints(np.concatenate([ring(5.0, 0.0), person]), person)
    assert abs(reach_at(free, 0.0) - 1.9) < 1e-3
    assert abs(reach_at(free, 0.5) - 5.0) < 1e-3


def test_high_returns_and_hidden_directions_prove_nothing():
    from qnav_perception.cloud_ops import free_endpoints
    assert len(free_endpoints(ring(5.0, 2.0), np.zeros((0, 3)))) == 0
    half = free_endpoints(ring(5.0, 0.0, 0.0, np.pi, 400), np.zeros((0, 3)))
    assert reach_at(half, -1.5) is None and reach_at(half, 1.5) is not None
