"""Check the shipped routes and mapping tours against the world layouts: every waypoint at least 0.6 m
from walls and obstacles, and every straight segment of the mapping tours collision-free."""
import importlib.util
import math
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
MAKE_WORLDS = os.path.join(SRC, "qnav_sim", "tools", "make_worlds.py")

pytest.importorskip("cv2")
pytest.importorskip("yaml")
if not os.path.isfile(MAKE_WORLDS):
    pytest.skip("qnav_sim sources not next to this package", allow_module_level=True)

from qnav_navigation.route_logic import load_routes  # noqa: E402

spec = importlib.util.spec_from_file_location("make_worlds", MAKE_WORLDS)
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)

CLEARANCE = 0.6


def rects(world):
    walls, boxes, _ = mw.WORLDS[world]()
    out = []
    for (x0, y0), (x1, y1) in walls:   # axis-aligned walls, thickened like the SDF does
        t = mw.WALL_T / 2
        out.append((min(x0, x1) - t, min(y0, y1) - t, max(x0, x1) + t, max(y0, y1) + t))
    for cx, cy, sx, sy, _h in boxes:
        out.append((cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2))
    return out


def point_rect_distance(px, py, r):
    dx = max(r[0] - px, 0.0, px - r[2])
    dy = max(r[1] - py, 0.0, py - r[3])
    return math.hypot(dx, dy)


def min_distance(world, px, py):
    return min(point_rect_distance(px, py, r) for r in rects(world))


@pytest.mark.parametrize("world", ["office", "warehouse", "corridor"])
def test_route_waypoints_clear(world):
    _, routes = load_routes(os.path.join(os.path.dirname(HERE), "routes", f"{world}.yaml"))
    for route in routes.values():
        for w in route.waypoints:
            assert min_distance(world, w.x, w.y) >= CLEARANCE, (world, route.name, w.name)


@pytest.mark.parametrize("world", ["office", "warehouse", "corridor"])
def test_mapping_tour_segments_clear(world):
    bringup = os.path.join(SRC, "qnav_bringup", "qnav_bringup", "scenario_runner.py")
    spec2 = importlib.util.spec_from_file_location("scenario_runner_geo", bringup)
    try:
        sr = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(sr)
    except ImportError:
        pytest.skip("rclpy not importable here")
    tour = sr.TOURS[world]
    for (ax, ay), (bx, by) in zip(tour, tour[1:]):
        n = max(2, int(math.hypot(bx - ax, by - ay) / 0.1))
        for i in range(n + 1):
            x, y = ax + (bx - ax) * i / n, ay + (by - ay) * i / n
            assert min_distance(world, x, y) >= 0.45, (world, (ax, ay), (bx, by), (x, y))
