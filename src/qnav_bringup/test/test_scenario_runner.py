import math

from qnav_bringup.scenario_runner import TOURS, body_command, wrap


def test_turns_in_place_before_driving():
    vx, vy, wz = body_command((0, 0, 0), (0, 5), 0.5, 0.5, 0.25)
    assert vx == 0.0 and vy == 0.0 and 0 < wz <= 0.5


def test_drives_forward_when_aligned_and_tapers():
    far = body_command((0, 0, 0), (10, 0), 0.5, 0.5, 0.25)
    near = body_command((0, 0, 0), (0.5, 0), 0.5, 0.5, 0.25)
    assert far[0] == 0.5 and 0 < near[0] < far[0] and far[2] == 0.0


def test_reached_returns_none_and_limits_hold():
    assert body_command((1, 1, 0), (1.1, 1.1), 0.5, 0.5, 0.25) is None
    vx, _, wz = body_command((0, 0, math.pi), (3, 0.1), 0.5, 0.5, 0.25)
    assert abs(wz) <= 0.5 and vx == 0.0


def test_wrap():
    assert abs(abs(wrap(3 * math.pi)) - math.pi) < 1e-9


def test_tours_start_at_spawn():
    assert all(t[0] == (0, 0) for t in TOURS.values())
