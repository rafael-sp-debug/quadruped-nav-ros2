import math
import os

import pytest

from qnav_navigation.route_logic import (RouteError, RouteProgress, all_legs, load_routes, next_leg,
                                         parse_routes, split_legs, yaw_to_quaternion)

HERE = os.path.dirname(os.path.abspath(__file__))
ROUTES_DIR = os.path.join(os.path.dirname(HERE), "routes")


def route_data(n=7, loop=False):
    return {"frame": "map", "routes": {"r": {"loop": loop, "waypoints": [
        {"name": f"p{i}", "x": float(i), "y": 0.0, "yaw": 0.1 * i} for i in range(n)]}}}


def make(n=7, loop=False):
    _, routes = parse_routes(route_data(n, loop))
    return RouteProgress(routes["r"], loop)


def test_parse_ok_and_defaults():
    frame, routes = parse_routes({"routes": {"a": {"waypoints": [{"x": 1, "y": 2}]}}})
    assert frame == "map"
    wp = routes["a"].waypoints[0]
    assert (wp.name, wp.x, wp.y, wp.yaw) == ("wp0", 1.0, 2.0, 0.0) and routes["a"].loop is False


@pytest.mark.parametrize("bad", [
    None, {}, {"routes": {}}, {"routes": {"a": {}}}, {"routes": {"a": {"waypoints": []}}},
    {"routes": {"a": {"waypoints": [{"x": 1}]}}},
    {"routes": {"a": {"waypoints": [{"x": "1", "y": 0}]}}},
    {"routes": {"a": {"waypoints": [{"x": True, "y": 0}]}}},
    {"routes": {"a": {"waypoints": [{"x": float("nan"), "y": 0}]}}},
    {"routes": {"a": {"loop": "yes", "waypoints": [{"x": 1, "y": 0}]}}},
    {"routes": {"a": {"waypoints": [{"name": "d", "x": 1, "y": 0}, {"name": "d", "x": 2, "y": 0}]}}},
])
def test_parse_rejects(bad):
    with pytest.raises(RouteError):
        parse_routes(bad)


def test_leg_splitting():
    assert all_legs(12) == [(0, 5), (5, 10), (10, 12)]
    assert all_legs(5) == [(0, 5)] and all_legs(1) == [(0, 1)]
    assert split_legs(3, 7) == (3, 7)
    with pytest.raises(ValueError):
        split_legs(7, 7)


def test_success_path_non_loop():
    p = make(7)
    assert p.current_leg() == (0, 5)
    p.on_leg_succeeded()
    assert p.next_index == 5 and not p.finished
    assert p.current_leg() == (5, 7)
    p.on_leg_succeeded()
    assert p.state == "done" and p.failures == []


def test_feedback_moves_next_index_and_retry_resumes_there():
    p = make(7)
    p.current_leg()
    p.on_feedback(2)               # 3 of 5 reached
    assert p.next_index == 3
    assert p.on_leg_failed() == "retry"
    assert p.current_leg() == (3, 7)      # resumes from the first unreached waypoint
    p.on_feedback(3)                      # reached p3 on the retry
    assert p.next_index == 4


def test_second_failure_skips_waypoint_and_reports():
    p = make(7)
    p.current_leg()
    p.on_feedback(4)               # p0 reached; blocked at p1
    assert p.on_leg_failed() == "retry"
    p.current_leg()
    assert p.on_leg_failed() == "skip"
    assert p.failures == [{"index": 1, "name": "p1", "lap": 0}] and p.next_index == 2
    assert p.current_leg() == (2, 7)
    p.on_leg_succeeded()
    assert p.state == "done_with_failures"


def test_loop_wraps_and_counts_laps():
    p = make(3, loop=True)
    p.current_leg()
    p.on_leg_succeeded()
    assert p.state == "running" and p.next_index == 0 and p.laps == 1
    assert p.current_leg() == (0, 3)


def test_loop_with_nothing_reachable_stops():
    p = make(2, loop=True)
    for _ in range(4):
        if p.finished:
            break
        p.current_leg()
        p.on_leg_failed()
    assert p.state == "done_with_failures" and len(p.failures) == 2


def test_cancel_and_status():
    p = make(4)
    p.cancel()
    assert p.finished and p.status()["state"] == "cancelled"
    with pytest.raises(RuntimeError):
        p.current_leg()
    s = make(4).status()
    assert s["route"] == "r" and s["total"] == 4 and s["waypoint_name"] == "p0"


def test_quaternion_unit_and_yaw():
    x, y, z, w = yaw_to_quaternion(math.pi / 2)
    assert abs(x * x + y * y + z * z + w * w - 1) < 1e-12 and abs(z - math.sqrt(0.5)) < 1e-12


def test_shipped_routes_parse():
    found = [f for f in os.listdir(ROUTES_DIR) if f.endswith(".yaml")]
    assert found, "no routes shipped"
    for f in found:
        frame, routes = load_routes(os.path.join(ROUTES_DIR, f))
        assert frame == "map" and routes


def test_end_leg_closes_the_goal_early():
    data = route_data(8)
    data["routes"]["r"]["waypoints"][2]["end_leg"] = True
    _, routes = parse_routes(data)
    wps = routes["r"].waypoints
    assert next_leg(wps, 0) == (0, 3)
    assert next_leg(wps, 3) == (3, 8)
    p = RouteProgress(routes["r"], False)
    assert p.current_leg() == (0, 3)
    p.on_leg_succeeded()
    assert p.current_leg() == (3, 8)


def test_end_leg_must_be_boolean():
    data = route_data(2)
    data["routes"]["r"]["waypoints"][0]["end_leg"] = "yes"
    with pytest.raises(RouteError):
        parse_routes(data)
