"""Pedestrian scripts, SDF model, bridge entries and the waypoint follower (no ROS needed)."""
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml
from scipy.ndimage import distance_transform_edt

import qnav_sim.people as people_module
from qnav_sim.people import Person, ScriptFollower, bridge_entries, load_people, person_sdf

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_SRC = os.path.dirname(PKG)
WORLDS = ["office", "corridor", "warehouse"]
START = {"office": (-8.0, 0.0), "corridor": (-16.5, 0.0), "warehouse": (-8.0, -3.35)}
ROUTE = {"office": "patrol", "corridor": "end_to_end", "warehouse": "aisles"}
CLEARANCE = 0.35


def people_path(world):
    return os.path.join(PKG, "worlds", f"{world}_people.yaml")


def read_plan(world):
    """(distance to the nearest occupied cell in m, origin x, origin y, resolution); image row 0 is the top."""
    with open(os.path.join(PKG, "maps", f"{world}_plan.yaml")) as f:
        meta = yaml.safe_load(f)
    with open(os.path.join(PKG, "maps", meta["image"]), "rb") as f:
        data = f.read()
    tokens, pos = [], 0
    while len(tokens) < 4:                       # P5 <w> <h> <maxval>, whitespace separated
        while data[pos:pos + 1].isspace():
            pos += 1
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        tokens.append(data[pos:end])
        pos = end
    assert tokens[0] == b"P5"
    w, h = int(tokens[1]), int(tokens[2])
    img = np.frombuffer(data[pos + 1:pos + 1 + w * h], np.uint8).reshape(h, w)
    res = meta["resolution"]
    dist = distance_transform_edt(img != 0) * res
    return dist, meta["origin"][0], meta["origin"][1], res


def clearance_at(plan, x, y):
    dist, ox, oy, res = plan
    col = int((x - ox) / res)
    row = dist.shape[0] - 1 - int((y - oy) / res)
    assert 0 <= col < dist.shape[1] and 0 <= row < dist.shape[0], f"({x}, {y}) is outside the map"
    return dist[row, col]


def segments(person):
    pts = person.waypoints
    n = len(pts)
    return [(pts[i], pts[(i + 1) % n]) for i in range(n if person.loop else n - 1)]


@pytest.mark.parametrize("world", WORLDS)
def test_scripts_keep_clear_of_walls_and_furniture(world):
    plan = read_plan(world)
    people = load_people(people_path(world))
    for p in people:
        for (ax, ay), (bx, by) in segments(p):
            n = max(2, int(math.hypot(bx - ax, by - ay) / 0.05) + 1)
            for s in np.linspace(0.0, 1.0, n):
                x, y = ax + s * (bx - ax), ay + s * (by - ay)
                c = clearance_at(plan, x, y)
                assert c >= CLEARANCE, f"{world}/{p.name}: {c:.2f} m clear at ({x:.2f}, {y:.2f})"


@pytest.mark.parametrize("world", WORLDS)
def test_first_waypoint_is_away_from_the_robot_start(world):
    for p in load_people(people_path(world)):
        d = math.hypot(p.waypoints[0][0] - START[world][0], p.waypoints[0][1] - START[world][1])
        assert d >= 1.5, f"{world}/{p.name} spawns {d:.2f} m from the robot"


@pytest.mark.parametrize("world", WORLDS)
def test_somebody_crosses_the_robot_route(world):
    with open(os.path.join(REPO_SRC, "qnav_navigation", "routes", f"{world}.yaml")) as f:
        route = yaml.safe_load(f)["routes"][ROUTE[world]]["waypoints"]
    best = np.inf
    for p in load_people(people_path(world)):
        for (ax, ay), (bx, by) in segments(p):
            n = max(2, int(math.hypot(bx - ax, by - ay) / 0.05) + 1)
            line = np.stack([np.linspace(ax, bx, n), np.linspace(ay, by, n)], 1)
            for w in route:
                best = min(best, np.hypot(line[:, 0] - w["x"], line[:, 1] - w["y"]).min())
    assert best <= 1.0, f"closest approach to a route waypoint is {best:.2f} m"


def test_every_script_has_unique_valid_people():
    for world in WORLDS:
        people = load_people(people_path(world))
        assert len({p.name for p in people}) == len(people)
    assert len(load_people(people_path("office"))) == 4
    assert len(load_people(people_path("warehouse"))) == 3
    assert 2 <= len(load_people(people_path("corridor"))) <= 3


GOOD = {"name": "a", "speed": 1.0, "waypoints": [[0, 0], [2, 0]]}


def write(tmp_path, people, frame="map"):
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump({"frame": frame, "people": people}))
    return str(path)


def test_valid_minimal_script_loads_with_defaults(tmp_path):
    (p,) = load_people(write(tmp_path, [GOOD]))
    assert p.loop is True and p.start_delay == 0.0 and p.waypoints == [(0.0, 0.0), (2.0, 0.0)]


@pytest.mark.parametrize("people,field", [
    ([GOOD, dict(GOOD)], "name"),
    ([{**GOOD, "waypoints": [[0, 0]]}], "waypoints"),
    ([{**GOOD, "speed": 3.0}], "speed"),
    ([{k: v for k, v in GOOD.items() if k != "waypoints"}], "waypoints"),
    ([{k: v for k, v in GOOD.items() if k != "speed"}], "speed"),
    ([{**GOOD, "loop": "yes"}], "loop"),
    ([{**GOOD, "start_delay": -1}], "start_delay"),
    ([{**GOOD, "name": "Bad Name"}], "name"),
    ([{**GOOD, "waypoints": [[0, 0], [1]]}], "waypoints"),
])
def test_invalid_scripts_name_the_field(tmp_path, people, field):
    with pytest.raises(ValueError) as e:
        load_people(write(tmp_path, people))
    assert f"'{field}'" in str(e.value)


def test_invalid_frame_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="'frame'"):
        load_people(write(tmp_path, [GOOD], frame="odom"))


def test_error_names_the_person(tmp_path):
    with pytest.raises(ValueError, match="walker_9"):
        load_people(write(tmp_path, [{**GOOD, "name": "walker_9", "speed": 3.0}]))


# ----------------------------------------------------------------------------------- follower
def drive(follower, pos, seconds=10.0, dt=0.02):
    """Walk exactly as the script asks; yields (t, x, y, velocity)."""
    (x, y), t = pos, 0.0
    for _ in range(int(seconds / dt)):
        vx, vy = follower.goal_velocity(t, x, y)
        x, y, t = x + vx * dt, y + vy * dt, t + dt
        yield t, x, y, (vx, vy)


def dist_to_polyline(x, y, pts):
    best = np.inf
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        s = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(x - ax - s * dx, y - ay - s * dy))
    return best


SQUARE = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]


def test_follower_three_laps_of_a_square():
    f = ScriptFollower(Person("sq", 1.0, SQUARE, loop=True))
    worst, finished = 0.0, None
    for t, x, y, _v in drive(f, (0.0, 0.0), seconds=60.0):
        worst = max(worst, dist_to_polyline(x, y, SQUARE + [SQUARE[0]]))
        if finished is None and f.laps >= 3:
            finished = t
    assert worst < 0.3, f"path error {worst:.3f} m"
    assert finished is not None and finished <= 1.15 * 48.0, f"3 laps took {finished}"


def test_follower_stops_at_the_end_without_loop():
    f = ScriptFollower(Person("end", 1.0, [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0)], loop=False))
    *_, (_t, x, y, v) = drive(f, (0.0, 0.0), seconds=20.0)
    assert math.hypot(x - 4.0, y - 4.0) < 0.15 and v == (0.0, 0.0)


def test_follower_waits_for_start_delay():
    f = ScriptFollower(Person("late", 1.0, SQUARE, loop=True, start_delay=5.0))
    assert f.goal_velocity(4.9, 0.0, 0.0) == (0.0, 0.0)
    assert f.goal_velocity(5.0, 0.0, 0.0)[0] > 0.0


def test_follower_returns_to_its_lane():
    f = ScriptFollower(Person("lane", 1.0, [(0.0, 0.0), (20.0, 0.0)]))
    f.goal_velocity(0.0, 0.0, 0.0)
    *_, (_t, _x, y, _v) = drive(f, (2.0, 0.8), seconds=5.0)      # pushed 0.8 m off the lane
    assert abs(y) < 0.05


def test_follower_accepts_walking_past_a_waypoint():
    f = ScriptFollower(Person("by", 1.0, [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)]))
    f.goal_velocity(0.0, 0.0, 0.0)
    assert f.index == 1
    f.goal_velocity(1.0, 5.05, 0.5)                              # somebody stands on the corner
    assert f.index == 2


def test_turn_back_returns_to_the_previous_waypoint_and_then_retries():
    f = ScriptFollower(Person("back", 1.0, [(0.0, 0.0), (5.0, 0.0), (5.0, 5.0)]))
    f.goal_velocity(0.0, 0.0, 0.0)
    f.turn_back()
    assert f.index == 0 and f.goal_velocity(1.0, 2.0, 0.0)[0] < 0
    assert f.goal_velocity(2.0, 0.1, 0.0)[0] > 0 and f.index == 1


# ------------------------------------------------------------------------------------- SDF
def test_person_sdf_is_visual_only_and_wired_to_the_right_topics():
    p = Person("walker_1", 1.0, [(1.0, 2.0), (3.0, 2.0)])
    root = ET.fromstring(person_sdf(p).split("?>", 1)[1])
    assert root.find("model").get("name") == "walker_1"
    assert list(root.iter("collision")) == []
    assert root.find("model/link/gravity").text == "false"
    plugins = {pl.get("name").split("::")[-1]: pl for pl in root.iter("plugin")}
    assert plugins["VelocityControl"].find("topic").text == "/model/walker_1/cmd_vel"
    assert plugins["OdometryPublisher"].find("odom_topic").text == "/model/walker_1/odometry"
    zs = [float(v.find("pose").text.split()[2]) for v in root.iter("visual")]
    assert any(0.1 <= z <= 1.2 for z in zs)
    # legs 0.20 m apart, so the LiDAR sees two separate cylinders
    legs = [v for v in root.iter("visual") if v.get("name").startswith("leg")]
    ys = sorted(float(v.find("pose").text.split()[1]) for v in legs)
    assert ys == pytest.approx([-0.10, 0.10])
    assert float(root.find("model/link/inertial/mass").text) > 0


def test_person_sdf_spawns_at_first_waypoint_facing_the_second():
    p = Person("w", 1.0, [(1.0, 2.0), (1.0, 5.0)])
    pose = [float(v) for v in ET.fromstring(person_sdf(p).split("?>", 1)[1]).find("model/pose").text.split()]
    assert pose[:2] == [1.0, 2.0] and pose[5] == pytest.approx(math.pi / 2, abs=1e-3)


def test_bridge_entries_use_the_launch_file_format():
    entries = bridge_entries(["a", "b"])
    assert len(entries) == 4
    keys = {"ros_topic_name", "gz_topic_name", "ros_type_name", "gz_type_name", "direction"}
    assert all(set(e) == keys for e in entries)
    assert entries[0] == {"ros_topic_name": "/people/a/cmd_vel", "gz_topic_name": "/model/a/cmd_vel",
                          "ros_type_name": "geometry_msgs/msg/Twist", "gz_type_name": "ignition.msgs.Twist",
                          "direction": "ROS_TO_GZ"}
    assert entries[1] == {"ros_topic_name": "/people/a/odom", "gz_topic_name": "/model/a/odometry",
                          "ros_type_name": "nav_msgs/msg/Odometry", "gz_type_name": "ignition.msgs.Odometry",
                          "direction": "GZ_TO_ROS"}


def test_3d_person_when_the_mesh_exists_and_plain_shapes_otherwise(tmp_path):
    folder, mesh, _ = people_module.MESHES[0]
    (tmp_path / folder / "meshes").mkdir(parents=True)
    (tmp_path / folder / "meshes" / mesh).write_text("")
    p = Person("ana", 1.0, [(0.0, 0.0), (3.0, 0.0)])
    with_mesh = ET.fromstring(person_sdf(p, str(tmp_path)))
    assert [u.text for u in with_mesh.iter("uri")] == [f"file://{tmp_path}/{folder}/meshes/{mesh}"]
    assert with_mesh.find(".//collision") is None
    assert len(ET.fromstring(person_sdf(p, str(tmp_path / "missing"))).findall(".//visual")) == 4
