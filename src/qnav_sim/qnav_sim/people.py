"""Simulated pedestrians, ROS-free part: scripts, SDF model, bridge entries and the waypoint follower.

A script (``worlds/<world>_people.yaml``) lists people that walk between waypoints in the map frame. Each person is
a visual-only Gazebo model (a 3D person, or plain shapes if the meshes were not fetched; no collision, no gravity) that moves with the VelocityControl plugin and publishes
its true pose with OdometryPublisher, the same pattern as the robot. ``ScriptFollower`` turns the current position
into the velocity the script asks for; ``avoidance.Walker`` makes it safe.
"""
import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import yaml

NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
SPEED_RANGE = (0.3, 1.8)       # m/s
MIN_WAYPOINTS = 2
WAYPOINT_TOL = 0.15            # m, a waypoint counts as reached closer than this
CORNER, PASS_BY = 0.3, 0.6     # m, or this close along the leg and sideways (people cut corners)
LOOKAHEAD = 1.0                # m, how far ahead on the leg a person aims
TURN_GAIN = 2.5                # 1/s, yaw rate per radian of heading error
MAX_YAW_RATE = 2.0             # rad/s

# 3D people fetched by scripts/fetch_perception_models.sh: folder, mesh, and the yaw that turns the mesh to face +x
MESHES = [("walking_man", "walking.dae", math.pi / 2), ("casual_woman", "casual_female.dae", math.pi / 2)]
# fallback body dimensions [m]
LEG_RADIUS, LEG_SEPARATION, LEG_HEIGHT = 0.07, 0.20, 0.85
TORSO_RADIUS, TORSO_HEIGHT = 0.18, 0.60
HEAD_RADIUS = 0.11
# muted clothing colours (r, g, b), one per person in turn
PALETTE = [(0.35, 0.42, 0.55), (0.55, 0.38, 0.35), (0.38, 0.5, 0.4), (0.5, 0.45, 0.3),
           (0.45, 0.38, 0.5), (0.3, 0.45, 0.5)]

_ALLOWED_KEYS = {"name", "speed", "loop", "start_delay", "waypoints", "yields"}


@dataclass
class Person:
    name: str
    speed: float
    waypoints: List[Tuple[float, float]]
    loop: bool = True
    start_delay: float = 0.0
    yields: bool = True            # False: walks as if the robot were not there
    colour_index: int = field(default=0, compare=False)


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _parse_person(i: int, raw, seen: set) -> Person:
    where = f"people[{i}]"
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(raw).__name__}")
    name = raw.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ValueError(f"{where}: field 'name' must match {NAME_RE.pattern}, got {name!r}")
    if name in seen:
        raise ValueError(f"person '{name}': field 'name' is repeated")
    seen.add(name)
    who = f"person '{name}'"
    unknown = set(raw) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(f"{who}: unknown field(s) {sorted(unknown)}")
    if "speed" not in raw:
        raise ValueError(f"{who}: field 'speed' is missing")
    speed = raw["speed"]
    if not _is_number(speed) or not SPEED_RANGE[0] <= speed <= SPEED_RANGE[1]:
        raise ValueError(f"{who}: field 'speed' must be a number in {SPEED_RANGE} m/s, got {speed!r}")
    loop = raw.get("loop", True)
    if not isinstance(loop, bool):
        raise ValueError(f"{who}: field 'loop' must be true or false, got {loop!r}")
    yields = raw.get("yields", True)
    if not isinstance(yields, bool):
        raise ValueError(f"{who}: field 'yields' must be true or false, got {yields!r}")
    delay = raw.get("start_delay", 0.0)
    if not _is_number(delay) or delay < 0:
        raise ValueError(f"{who}: field 'start_delay' must be a number >= 0, got {delay!r}")
    if "waypoints" not in raw:
        raise ValueError(f"{who}: field 'waypoints' is missing")
    wps = raw["waypoints"]
    if not isinstance(wps, list) or len(wps) < MIN_WAYPOINTS:
        raise ValueError(f"{who}: field 'waypoints' needs at least {MIN_WAYPOINTS} [x, y] points")
    pts = []
    for k, p in enumerate(wps):
        if not (isinstance(p, (list, tuple)) and len(p) == 2 and all(_is_number(c) for c in p)):
            raise ValueError(f"{who}: field 'waypoints'[{k}] must be [x, y] numbers, got {p!r}")
        pts.append((float(p[0]), float(p[1])))
    n = len(pts)
    for k in range(n if loop else n - 1):
        a, b = pts[k], pts[(k + 1) % n]
        if math.hypot(b[0] - a[0], b[1] - a[1]) <= WAYPOINT_TOL:
            raise ValueError(f"{who}: field 'waypoints': points {k} and {(k + 1) % n} are closer than "
                             f"{WAYPOINT_TOL} m")
    return Person(name=name, speed=float(speed), waypoints=pts, loop=loop, start_delay=float(delay), yields=yields)


def load_people(path: str) -> List[Person]:
    """Read and validate a people script; raise ValueError naming the person and the field on any problem."""
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping with 'frame' and 'people'")
    if data.get("frame") != "map":
        raise ValueError(f"{path}: field 'frame' must be 'map', got {data.get('frame')!r}")
    raw = data.get("people")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: field 'people' must be a non-empty list")
    seen: set = set()
    people = [_parse_person(i, r, seen) for i, r in enumerate(raw)]
    for i, p in enumerate(people):
        p.colour_index = i
    return people


def _fmt(*v) -> str:
    return " ".join(f"{c:.4g}" for c in v)


def _visual(link, name, xyz, geometry, colour) -> None:
    v = ET.SubElement(link, "visual", name=name)
    ET.SubElement(v, "pose").text = _fmt(*xyz, 0, 0, 0)
    g = ET.SubElement(v, "geometry")
    kind, dims = geometry
    shape = ET.SubElement(g, kind)
    if kind == "cylinder":
        ET.SubElement(shape, "radius").text = _fmt(dims[0])
        ET.SubElement(shape, "length").text = _fmt(dims[1])
    else:
        ET.SubElement(shape, "radius").text = _fmt(dims[0])
    m = ET.SubElement(v, "material")
    rgba = _fmt(*colour, 1)
    ET.SubElement(m, "ambient").text = rgba
    ET.SubElement(m, "diffuse").text = rgba


def _plain_body(link, base) -> None:
    legs = tuple(0.6 * c for c in base)
    skin = (0.72, 0.58, 0.48)
    for side, sy in (("left", 1), ("right", -1)):
        _visual(link, f"leg_{side}", (0, sy * LEG_SEPARATION / 2, LEG_HEIGHT / 2),
                ("cylinder", (LEG_RADIUS, LEG_HEIGHT)), legs)
    _visual(link, "torso", (0, 0, LEG_HEIGHT + TORSO_HEIGHT / 2), ("cylinder", (TORSO_RADIUS, TORSO_HEIGHT)), base)
    _visual(link, "head", (0, 0, LEG_HEIGHT + TORSO_HEIGHT + HEAD_RADIUS), ("sphere", (HEAD_RADIUS,)), skin)


def mesh_of(person: Person, meshes_dir: str) -> Optional[Tuple[str, float]]:
    """(mesh file, yaw offset) of a person, taking turns through MESHES; None when it was not fetched."""
    folder, name, yaw = MESHES[person.colour_index % len(MESHES)]
    path = os.path.join(meshes_dir, folder, "meshes", name)
    return (path, yaw) if meshes_dir and os.path.isfile(path) else None


def person_sdf(person: Person, meshes_dir: str = "") -> str:
    """SDF of one pedestrian (visuals only), spawned at the first waypoint: a 3D person, or plain shapes."""
    (x0, y0), (x1, y1) = person.waypoints[0], person.waypoints[1]
    yaw = math.atan2(y1 - y0, x1 - x0)
    root = ET.Element("sdf", version="1.8")
    model = ET.SubElement(root, "model", name=person.name)
    ET.SubElement(model, "pose").text = _fmt(x0, y0, 0, 0, 0, yaw)
    link = ET.SubElement(model, "link", name="body")
    ET.SubElement(link, "gravity").text = "false"
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "pose").text = _fmt(0, 0, 0.9, 0, 0, 0)
    ET.SubElement(inertial, "mass").text = "1"
    inertia = ET.SubElement(inertial, "inertia")
    for k, val in (("ixx", 0.1), ("iyy", 0.1), ("izz", 0.1), ("ixy", 0), ("ixz", 0), ("iyz", 0)):
        ET.SubElement(inertia, k).text = str(val)
    mesh = mesh_of(person, meshes_dir)
    if mesh is not None:
        v = ET.SubElement(link, "visual", name="person")
        ET.SubElement(v, "pose").text = _fmt(0, 0, 0, 0, 0, mesh[1])
        ET.SubElement(ET.SubElement(ET.SubElement(v, "geometry"), "mesh"), "uri").text = "file://" + mesh[0]
    else:
        _plain_body(link, PALETTE[person.colour_index % len(PALETTE)])
    p = ET.SubElement(model, "plugin", filename="ignition-gazebo-velocity-control-system",
                      name="ignition::gazebo::systems::VelocityControl")
    ET.SubElement(p, "topic").text = f"/model/{person.name}/cmd_vel"
    p = ET.SubElement(model, "plugin", filename="ignition-gazebo-odometry-publisher-system",
                      name="ignition::gazebo::systems::OdometryPublisher")
    ET.SubElement(p, "odom_frame").text = "world"
    ET.SubElement(p, "robot_base_frame").text = person.name
    ET.SubElement(p, "odom_topic").text = f"/model/{person.name}/odometry"
    ET.SubElement(p, "odom_publish_frequency").text = "50"
    ET.SubElement(p, "dimensions").text = "3"
    ET.indent(root)
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode")


def bridge_entries(names) -> List[dict]:
    """ros_gz_bridge config entries: velocity command in, ground-truth odometry out, per person."""
    out = []
    for n in names:
        out.append({"ros_topic_name": f"/people/{n}/cmd_vel", "gz_topic_name": f"/model/{n}/cmd_vel",
                    "ros_type_name": "geometry_msgs/msg/Twist", "gz_type_name": "ignition.msgs.Twist",
                    "direction": "ROS_TO_GZ"})
        out.append({"ros_topic_name": f"/people/{n}/odom", "gz_topic_name": f"/model/{n}/odometry",
                    "ros_type_name": "nav_msgs/msg/Odometry", "gz_type_name": "ignition.msgs.Odometry",
                    "direction": "GZ_TO_ROS"})
    return out


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class ScriptFollower:
    """Walk a person along its waypoints: which way to go next, staying on the line between two waypoints."""

    def __init__(self, person: Person, tol: float = WAYPOINT_TOL):
        self.person, self.tol = person, tol
        self.index = 0           # waypoint being walked to
        self.start = None        # where the current leg began
        self.returning = False   # walking back to the start of the leg
        self.laps = 0            # completed loops of the waypoint list
        self.done = False

    def _advance(self, reached: Tuple[float, float]) -> None:
        n = len(self.person.waypoints)
        if self.index == n - 1 and not self.person.loop:
            self.done = True
            return
        self.start, self.returning = reached, False
        self.index = (self.index + 1) % n
        if self.index == 0:
            self.laps += 1

    def turn_back(self) -> None:
        """Give up on the current leg for now: return to the waypoint it started from, then try again.

        Blocked on the way back too: turn round once more. Always along the same leg, which is free of walls."""
        if self.start is None or self.done:
            return
        pts = self.person.waypoints
        self.start = pts[self.index]
        self.index = (self.index + (1 if self.returning else -1)) % len(pts)
        self.returning = not self.returning

    def goal_velocity(self, t: float, x: float, y: float) -> Tuple[float, float]:
        """Wanted velocity (map frame) at simulation time t; (0, 0) before the start delay and after the last point."""
        p = self.person
        if self.done or t < p.start_delay:
            return 0.0, 0.0
        for _ in range(len(p.waypoints)):              # skip every waypoint already reached
            tx, ty = p.waypoints[self.index]
            sx, sy = self.start if self.start is not None else (x, y)
            length = math.hypot(tx - sx, ty - sy)
            left = math.hypot(tx - x, ty - y)          # distance still to walk along the leg
            off = 0.0                                  # and sideways distance to it
            if length > 1e-6:
                ux, uy = (tx - sx) / length, (ty - sy) / length
                left = (tx - x) * ux + (ty - y) * uy
                off = abs((x - tx) * uy - (y - ty) * ux)
            # somebody standing on the waypoint must not stop the walk: passing next to it is enough
            last = self.index == len(p.waypoints) - 1 and not p.loop
            if math.hypot(tx - x, ty - y) >= self.tol and (last or left > CORNER or off > PASS_BY):
                break
            self._advance((tx, ty))
            if self.done:
                return 0.0, 0.0
        else:
            raise ValueError(f"person '{p.name}': every waypoint is within {self.tol} m of ({x:.2f}, {y:.2f})")
        if length > 1e-6 and left > LOOKAHEAD:         # aim at a point on the leg, not at its far end
            tx, ty = tx - (left - LOOKAHEAD) * ux, ty - (left - LOOKAHEAD) * uy
        d = math.hypot(tx - x, ty - y)
        return p.speed * (tx - x) / d, p.speed * (ty - y) / d
