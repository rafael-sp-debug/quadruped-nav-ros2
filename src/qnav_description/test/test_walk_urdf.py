"""The walking simulation URDF keeps the leg joints movable; the default simulation URDF stays frozen."""
import xml.etree.ElementTree as ET

import pytest

from qnav_description.urdf_builder import LEGS, DescriptionBuilder

ROBOTS = ["go2", "a2", "as2"]
JOINTS = [f"{leg}_{p}_joint" for leg in LEGS for p in ("hip", "thigh", "calf")]


def parse(robot, **kw):
    return ET.fromstring(DescriptionBuilder(robot).build("sim", name="robot", **kw).xml.split("-->", 1)[1])


@pytest.mark.parametrize("robot", ROBOTS)
def test_default_sim_urdf_has_no_movable_joints(robot):
    root = parse(robot)
    assert not [j for j in root.findall("joint") if j.get("type") != "fixed"]
    assert "JointPositionController" not in DescriptionBuilder(robot).build("sim").xml


@pytest.mark.parametrize("robot", ROBOTS)
def test_walk_urdf_keeps_twelve_revolute_leg_joints(robot):
    root = parse(robot, walk=True)
    moving = {j.get("name"): j for j in root.findall("joint") if j.get("type") != "fixed"}
    assert sorted(moving) == sorted(JOINTS)
    assert all(j.get("type") == "revolute" and j.find("limit") is not None for j in moving.values())
    plugins = [p for p in root.iter("plugin") if p.get("name", "").endswith("JointPositionController")]
    assert sorted(p.find("joint_name").text for p in plugins) == sorted(JOINTS)
    for p in plugins:
        assert p.find("use_velocity_commands").text == "true"
        assert p.find("topic").text == f"/model/robot/joint/{p.find('joint_name').text}/cmd_pos"
        assert float(p.find("initial_position").text) == pytest.approx(
            DescriptionBuilder(robot).stand_angle(p.find("joint_name").text), abs=1e-5)


@pytest.mark.parametrize("robot", ROBOTS)
def test_walk_urdf_has_no_leg_collisions_and_weightless_legs(robot):
    root = parse(robot, walk=True)
    colliding = [l.get("name") for l in root.findall("link") if l.find("collision") is not None]
    assert colliding == ["base_footprint"]                     # contact feet + trunk stay on the one rigid body
    moving_children = {j.find("child").get("link") for j in root.findall("joint") if j.get("type") == "revolute"}
    for link in root.findall("link"):
        if link.get("name") in moving_children:
            assert float(link.find("inertial/mass").get("value")) <= 0.05
    # the sensors keep their frames
    base = DescriptionBuilder(robot).build("sim", name="robot")
    assert {l.get("name") for l in ET.fromstring(base.xml.split("-->", 1)[1]).findall("link")} <= \
        {l.get("name") for l in root.findall("link")}


def test_real_mode_ignores_walk():
    b = DescriptionBuilder("go2")
    assert b.build("real", walk=True).xml == b.build("real").xml
