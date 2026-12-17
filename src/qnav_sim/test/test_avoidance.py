"""Pedestrians keep off the robot, the walls and each other (no ROS needed)."""
import math
import os

import numpy as np
import pytest
import yaml

from qnav_sim.avoidance import BODY_RADIUS, Robot, Walker, WallMap, footprint_gap
from qnav_sim.people import Person, load_people

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOX = (-0.49, 0.39, -0.23, 0.23)               # the widest robot (A2)
ROUTES = os.path.join(os.path.dirname(PKG), "qnav_navigation", "routes")


def walls(world):
    return WallMap.from_yaml(os.path.join(PKG, "maps", f"{world}_plan.yaml"))


def people(world):
    return load_people(os.path.join(PKG, "worlds", f"{world}_people.yaml"))


def simulate(persons, wall_map, robot_path, seconds, robot_speed=0.8, dt=0.05, loop=False):
    """A robot that never gives way walks robot_path (and stops at its end unless loop) among the people.

    Returns the smallest gaps seen (robot, person, wall), the farthest anybody got from their leg and the distance each person walked."""
    walkers = [Walker(p, wall_map, patience=4.0 + i) for i, p in enumerate(persons)]
    state = [[*p.waypoints[0], 0.0] for p in persons]
    walked = [0.0] * len(persons)
    gaps = {"robot": np.inf, "person": np.inf, "wall": np.inf, "stray": 0.0}
    rx, ry = robot_path[0]
    ryaw, leg = 0.0, 1
    for k in range(int(seconds / dt)):
        robot = Robot(rx, ry, ryaw, box=BOX)
        if leg < len(robot_path):
            tx, ty = robot_path[leg]
            d = math.hypot(tx - rx, ty - ry)
            turn = math.remainder(math.atan2(ty - ry, tx - rx) - ryaw, 2 * math.pi) if d > 1e-6 else 0.0
            if abs(turn) > 0.1:                                 # turn on the spot at 1 rad/s, then walk
                robot.wz = math.copysign(1.0, turn)
                ryaw += robot.wz * dt
            else:
                ryaw += turn
                robot.vx = robot_speed
                move = min(d, robot_speed * dt)
                rx, ry = rx + move * math.cos(ryaw), ry + move * math.sin(ryaw)
                leg += d <= robot_speed * dt
                leg = leg % len(robot_path) if loop else leg
        before = [(s[0], s[1], *w.velocity) for s, w in zip(state, walkers)]
        for i, (s, w) in enumerate(zip(state, walkers)):
            vx, vy, wz = w.step(k * dt, *s, robot, before[:i] + before[i + 1:])
            c, n = math.cos(s[2]), math.sin(s[2])
            s[0] += (c * vx - n * vy) * dt
            s[1] += (n * vx + c * vy) * dt
            s[2] += wz * dt
            a, b = w.follower.start or s[:2], w.person.waypoints[w.follower.index]
            off = abs((s[0] - a[0]) * (b[1] - a[1]) - (s[1] - a[1]) * (b[0] - a[0])) / max(math.dist(a, b), 1e-6)
            gaps["stray"] = max(gaps["stray"], off)
            walked[i] += math.hypot(vx, vy) * dt
            gaps["wall"] = min(gaps["wall"], float(wall_map.clearance(s[0], s[1])) - BODY_RADIUS)
            gaps["robot"] = min(gaps["robot"], float(footprint_gap(s[0], s[1], rx, ry, ryaw, BOX)) - BODY_RADIUS)
        for i in range(len(state)):
            for j in range(i):
                gaps["person"] = min(gaps["person"], math.dist(state[i][:2], state[j][:2]) - 2 * BODY_RADIUS)
    return gaps, walked


def test_footprint_gap_of_a_turned_rectangle():
    assert footprint_gap(1.39, 0.0, 0.0, 0.0, 0.0, BOX) == pytest.approx(1.0)
    assert footprint_gap(0.0, 1.39, 0.0, 0.0, math.pi / 2, BOX) == pytest.approx(1.0)
    assert footprint_gap(0.1, 0.1, 0.0, 0.0, 0.3, BOX) == 0.0


def test_wall_map_measures_the_corridor():
    m = walls("corridor")
    assert float(m.clearance(0.0, 0.0)) == pytest.approx(1.22, abs=0.05)
    assert float(m.clearance(4.0, -0.45)) == pytest.approx(0.40, abs=0.05)     # pillar
    assert float(m.clearance(100.0, 0.0)) == 0.0


def test_lanes_leave_room_for_the_robot_on_its_line():
    """Passing must fit by design in the corridor: person beside a robot on y = 0, walls included."""
    m = walls("corridor")
    for p in people("corridor"):
        for x, y in p.waypoints:
            if abs(x - 4.0) < 1.0:
                continue                                                  # bend around the pillar
            assert abs(y) - BODY_RADIUS - BOX[3] >= 0.2, f"{p.name} at ({x}, {y}) brushes the robot"
            assert float(m.clearance(x, y)) - BODY_RADIUS >= 0.15, f"{p.name} at ({x}, {y}) brushes the wall"


@pytest.mark.parametrize("offset", [0.0, 0.1, -0.1, 0.3])
def test_head_on_meeting_in_the_corridor(offset):
    p = Person("a", 1.2, [(8.0, offset), (-8.0, offset)])
    gaps, walked = simulate([p], walls("corridor"), [(-8.0, 0.0), (2.5, 0.0)], 20.0)
    assert gaps["robot"] > 0.05 and gaps["wall"] > 0.0, gaps
    assert walked[0] > 14.0


def test_person_turns_back_when_the_robot_fills_the_doorway():
    p = Person("v", 0.8, [(-3.5, -3.0), (-3.5, -0.5)])
    gaps, walked = simulate([p], walls("office"), [(-3.5, -1.2), (-3.5, -1.2)], 30.0)
    assert gaps["robot"] > 0.05 and gaps["wall"] > 0.0, gaps
    assert walked[0] > 3.0                                                # it left instead of waiting for ever


@pytest.mark.parametrize("world,route", [("corridor", "end_to_end"), ("office", "patrol"), ("warehouse", "aisles")])
def test_whole_script_with_a_robot_that_never_gives_way(world, route):
    with open(os.path.join(ROUTES, f"{world}.yaml")) as f:
        path = [(w["x"], w["y"]) for w in yaml.safe_load(f)["routes"][route]["waypoints"]]
    scripts = people(world)
    gaps, walked = simulate(scripts, walls(world), path, 120.0, loop=world == "office")
    assert gaps["robot"] > 0.0 and gaps["wall"] > 0.0 and gaps["person"] > 0.0, gaps
    assert gaps["stray"] < 1.8, f"somebody left their lane for another room: {gaps}"
    for p, d in zip(scripts, walked):
        assert d > 0.4 * p.speed * (120.0 - p.start_delay), f"{p.name} walked only {d:.0f} m"


def test_somebody_waiting_steps_aside_and_returns():
    waiting = Person("w", 1.0, [(0.0, 0.0), (9.0, 0.0)], start_delay=60.0)
    gaps, walked = simulate([waiting], walls("corridor"), [(-6.0, 0.0), (6.0, 0.0)], 10.0)
    assert gaps["robot"] > 0.0 and 0.3 < walked[0] < 4.0, (gaps, walked)


def test_turning_back_twice_stays_on_the_same_leg():
    w = Walker(Person("t", 1.0, [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)]))
    w.follower.goal_velocity(0.0, 0.0, 0.0)
    w.follower.turn_back()
    w.follower.turn_back()
    assert w.follower.index == 1 and w.follower.start == (0.0, 0.0)
