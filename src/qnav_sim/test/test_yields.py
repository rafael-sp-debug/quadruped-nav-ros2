import os

import numpy as np
import pytest

from qnav_sim.avoidance import Robot, Walker, WallMap
from qnav_sim.people import Person, load_people

HERE = os.path.dirname(os.path.abspath(__file__))


def closest(yields):
    """Distance kept from a robot standing in the way."""
    w = Walker(Person("p", 1.0, [(0.0, 0.0), (6.0, 0.0)], yields=yields))
    x = y = yaw = 0.0
    best = 9.0
    for k in range(140):
        w.step(0.05 * k, x, y, yaw, Robot(3.0, 0.0, 0.0))
        x, y = x + 0.05 * w.velocity[0], y + 0.05 * w.velocity[1]
        best = min(best, np.hypot(x - 3.0, y))
    return best


def test_who_does_not_yield_walks_straight_through():
    assert closest(False) < 0.1
    assert closest(True) > 0.4


def test_yields_must_be_a_boolean(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("frame: map\npeople:\n  - {name: a, speed: 1.0, yields: maybe, waypoints: [[0, 0], [1, 0]]}\n")
    with pytest.raises(ValueError, match="yields"):
        load_people(str(f))


def test_hall_people_have_a_free_way():
    walls = WallMap.from_yaml(os.path.join(HERE, "..", "maps", "hall_plan.yaml"))
    people = load_people(os.path.join(HERE, "..", "worlds", "hall_people.yaml"))
    assert people and not any(p.yields for p in people)
    for p in people:
        a, b = np.array(p.waypoints[0]), np.array(p.waypoints[1])
        line = a + np.linspace(0, 1, 60)[:, None] * (b - a)
        assert walls.clearance(line[:, 0], line[:, 1]).min() > 0.4, p.name
