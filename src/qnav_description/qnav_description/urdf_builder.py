"""Build a robot description from the official Unitree URDF plus the sensor mounts in config/robots.yaml.

Two flavours:

* ``real``: the official kinematic tree (12 revolute leg joints) with the sensor frames added. This is what
  ``robot_state_publisher`` serves on a real robot, where ``/joint_states`` moves the legs.
* ``sim``: the same body for Gazebo, standing still: the leg joints are frozen at the stand pose, the whole
  robot becomes one rigid body on frictionless feet, and Gazebo plugins drive it from ``cmd_vel`` and
  simulate the LiDARs and the camera at exactly the same frames as ``real``.

The legs are not simulated on purpose: this repo is about navigation (maps, routes, localisation), and
Unitree's own locomotion controller is what walks the real robot from a velocity command.

``build("sim", walk=True)`` is the visual exception: the leg joints stay revolute with Gazebo position
controllers on them, so that ``qnav_sim``'s leg animator can make the legs trot while the body is still moved by
the velocity controller. The legs have no collisions and negligible mass; they change nothing about the motion.
"""
from __future__ import annotations

import copy
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import yaml

LEGS = ("FL", "FR", "RL", "RR")
# frames of the official URDFs that this package replaces with its own, identically placed, sensor frames
OFFICIAL_SENSOR_LINKS = {"radar", "front_lidar_link", "rear_lidar_link", "camera_link", "front_camera",
                         "camera_optical_frame", "hesai_lidar"}


# ---------------------------------------------------------------------------------------------- maths
def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_rpy(m: np.ndarray) -> tuple[float, float, float]:
    p = math.asin(max(-1.0, min(1.0, -m[2, 0])))
    if abs(m[2, 0]) < 0.999999:
        return math.atan2(m[2, 1], m[2, 2]), p, math.atan2(m[1, 0], m[0, 0])
    return 0.0, p, math.atan2(-m[0, 1], m[1, 1])


def axis_angle(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def transform(xyz, rpy) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rpy_matrix(*rpy)
    t[:3, 3] = xyz
    return t


def _vec(text: str | None, default=(0.0, 0.0, 0.0)) -> list[float]:
    return [float(v) for v in text.split()] if text else list(default)


def _fmt(values) -> str:
    return " ".join(f"{v:.6g}" for v in values)


def origin_of(joint: ET.Element) -> np.ndarray:
    o = joint.find("origin")
    if o is None:
        return np.eye(4)
    return transform(_vec(o.get("xyz")), _vec(o.get("rpy")))


# --------------------------------------------------------------------------------------------- config
def package_dir() -> str:
    """Source or install share directory holding config/ and models/."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.dirname(here)
    if os.path.isdir(os.path.join(src, "config")):
        return src
    from ament_index_python.packages import get_package_share_directory  # installed

    return get_package_share_directory("qnav_description")


def load_config(path: str | None = None) -> dict:
    with open(path or os.path.join(package_dir(), "config", "robots.yaml")) as f:
        return yaml.safe_load(f)


@dataclass
class Built:
    xml: str
    stand_height: float          # base link height above the ground at the stand pose
    footprint: list               # 2D polygon in base_footprint, from the meshes at the stand pose


# -------------------------------------------------------------------------------------------- builder
class DescriptionBuilder:
    def __init__(self, robot: str, models_dir: str | None = None, config: dict | None = None):
        self.robot = robot
        self.cfg = (config or load_config())[robot]
        self.models = models_dir or os.path.join(package_dir(), "models", "unitree")
        self.root = ET.parse(os.path.join(self.models, self.cfg["urdf"])).getroot()
        self.base = self.cfg["base_link"]

    # -- official tree helpers
    def joints(self):
        return {j.get("name"): j for j in self.root.findall("joint")}

    def links(self):
        return {l.get("name"): l for l in self.root.findall("link")}

    def _child_joint(self, link: str):
        for j in self.root.findall("joint"):
            if j.find("child").get("link") == link:
                return j
        return None

    def stand_angle(self, joint_name: str) -> float:
        leg, part = joint_name.split("_")[0], joint_name.split("_")[1]
        q = float(self.cfg["stand"][part])
        if part == "hip" and leg in ("FR", "RR"):
            q = -q
        return q

    def link_pose(self, link: str, stand: bool = True) -> np.ndarray:
        """Pose of ``link`` in the base link frame at the stand pose (or zero pose)."""
        chain = []
        while link != self.base:
            j = self._child_joint(link)
            if j is None:
                raise KeyError(f"{link} is not below {self.base}")
            chain.append(j)
            link = j.find("parent").get("link")
        t = np.eye(4)
        for j in reversed(chain):
            t = t @ origin_of(j)
            if j.get("type") in ("revolute", "continuous") and stand:
                r = np.eye(4)
                r[:3, :3] = axis_angle(_vec(j.find("axis").get("xyz")), self.stand_angle(j.get("name")))
                t = t @ r
        return t

    def stand_height(self) -> float:
        feet = [self.link_pose(f"{leg}_foot")[2, 3] for leg in LEGS]
        return -float(np.mean(feet)) + float(self.cfg["foot_radius"])

    # -- mesh paths
    def _mesh_path(self, filename: str, uri: str) -> str:
        for prefix, rel in self.cfg["mesh_dirs"].items():
            if filename.startswith(prefix):
                path = os.path.join(self.models, rel, filename[len(prefix):])
                if uri == "file":
                    return "file://" + os.path.abspath(path)
                return "package://qnav_description/models/unitree/" + os.path.relpath(path, self.models)
        raise ValueError(f"unknown mesh prefix in {filename}")

    def footprint_from_meshes(self) -> list[list[float]]:
        """Axis-aligned bound of every visual mesh at the stand pose, as a rectangle (x, y)."""
        import struct

        pts = []
        for link in self.root.findall("link"):
            for vis in link.findall("visual"):
                mesh = vis.find("geometry/mesh")
                if mesh is None or link.get("name") in OFFICIAL_SENSOR_LINKS:
                    continue
                path = self._mesh_path(mesh.get("filename"), "file")[len("file://"):]
                try:
                    v = _mesh_vertices(path)
                except (OSError, ValueError, struct.error):
                    continue
                scale = _vec(mesh.get("scale"), (1, 1, 1))
                v = v * np.asarray(scale)
                t = self.link_pose(link.get("name")) @ origin_of(vis)
                pts.append(v @ t[:3, :3].T + t[:3, 3])
        p = np.vstack(pts)
        x0, y0 = p[:, :2].min(0)
        x1, y1 = p[:, :2].max(0)
        return [[round(float(x1), 3), round(float(y1), 3)], [round(float(x1), 3), round(float(y0), 3)],
                [round(float(x0), 3), round(float(y0), 3)], [round(float(x0), 3), round(float(y1), 3)]]

    # -- build
    def build(self, mode: str = "real", rear_lidar: bool = True, uri: str = "file",
              name: str | None = None, walk: bool = False) -> Built:
        if mode not in ("real", "sim"):
            raise ValueError(mode)
        root = copy.deepcopy(self.root)
        root.set("name", name or self.robot)
        height = self.stand_height()

        # drop the official sensor frames; ours below reuse the same transforms
        for j in list(root.findall("joint")):
            if j.find("child").get("link") in OFFICIAL_SENSOR_LINKS:
                root.remove(j)
        for l in list(root.findall("link")):
            if l.get("name") in OFFICIAL_SENSOR_LINKS or l.get("name") == "world":
                root.remove(l)
        for j in list(root.findall("joint")):
            if j.find("parent").get("link") == "world":
                root.remove(j)
        for g in list(root.findall("gazebo")) + list(root.findall("transmission")):
            root.remove(g)

        for mesh in root.iter("mesh"):
            mesh.set("filename", self._mesh_path(mesh.get("filename"), uri))

        # base_footprint: on the ground under the base link, the frame Nav2 moves
        fp = ET.SubElement(root, "link", name="base_footprint")
        if mode == "sim":
            _inertial(fp, 1.0, 0.01)
        ET.SubElement(root, "joint", name="base_footprint_joint", type="fixed")
        jf = root.findall("joint")[-1]
        ET.SubElement(jf, "origin", xyz=_fmt([0, 0, height]), rpy="0 0 0")
        ET.SubElement(jf, "parent", link="base_footprint")
        ET.SubElement(jf, "child", link=self.base)

        # REP 105 base_link: the Go2's official body link is called "base"; give it the usual alias so tools
        # that default to base_link (several Nav2 servers do) find it. Identity transform, no new geometry.
        if self.base != "base_link":
            _fixed(root, "base_link_alias_joint", self.base, "base_link", [0, 0, 0], [0, 0, 0])

        # sensors, exactly at the configured (official or estimated) frames
        sensors = []
        for lidar in self.cfg["lidars"]:
            if lidar.get("optional") and not rear_lidar:
                continue
            parent = lidar["parent"]
            if parent not in (self.base,) and not any(s["name"] == parent for s in sensors):
                if parent not in self.links():
                    raise KeyError(f"{lidar['name']}: parent {parent} not found")
            parent_link = parent if parent in self.links() else f"{parent}_link"
            _fixed(root, f"{lidar['name']}_joint", parent_link, f"{lidar['name']}_link", lidar["xyz"], lidar["rpy"])
            sensors.append(lidar)
        cam = self.cfg["camera"]
        _fixed(root, f"{cam['name']}_joint", cam["parent"], f"{cam['name']}_link", cam["xyz"], cam["rpy"])
        # optical frame: z forward, x right, y down (REP 103)
        _fixed(root, f"{cam['name']}_optical_joint", f"{cam['name']}_link", f"{cam['name']}_optical_frame",
               [0, 0, 0], [-math.pi / 2, 0, -math.pi / 2])

        if mode == "sim":
            if walk:
                self._walking_legs(root)
            else:
                self._freeze_legs(root)
            self._sim_collisions(root, height)
            self._gazebo(root, sensors, cam, name or self.robot)
            if walk:
                self._leg_controllers(root)
        ET.indent(root, "  ")
        xml = '<?xml version="1.0"?>\n<!-- generated by qnav_description from the official Unitree URDF '
        xml += f"(unitree_ros) and config/robots.yaml; mode={mode} -->\n" + ET.tostring(root, encoding="unicode")
        return Built(xml=xml, stand_height=height, footprint=self.cfg["footprint"])

    def _freeze_legs(self, root: ET.Element) -> None:
        for j in root.findall("joint"):
            if j.get("type") not in ("revolute", "continuous"):
                continue
            t = origin_of(j)
            r = axis_angle(_vec(j.find("axis").get("xyz")), self.stand_angle(j.get("name")))
            t[:3, :3] = t[:3, :3] @ r
            j.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics", "safety_controller"):
                for e in j.findall(tag):
                    j.remove(e)
            o = j.find("origin")
            if o is None:
                o = ET.SubElement(j, "origin")
            o.set("xyz", _fmt(t[:3, 3]))
            o.set("rpy", _fmt(matrix_rpy(t[:3, :3])))

    def _walking_legs(self, root: ET.Element) -> None:
        """Keep the 12 leg joints revolute, but make the legs weightless decoration.

        The body stays the one rigid body of the frozen build (contact feet on base_footprint, moved by the
        velocity controller); every link below a leg joint only gets a tiny mass so that Gazebo's joint
        controllers can swing it without disturbing the body. Collisions are removed in ``_sim_collisions``.
        """
        moving = set()
        for j in root.findall("joint"):
            if j.get("type") in ("revolute", "continuous"):
                moving.add(j.find("child").get("link"))
        grew = True
        while grew:                                  # fixed children (rotors, foot, ...) move with their parent
            grew = False
            for j in root.findall("joint"):
                if j.find("parent").get("link") in moving and j.find("child").get("link") not in moving:
                    moving.add(j.find("child").get("link"))
                    grew = True
        for link in root.findall("link"):
            if link.get("name") in moving:
                for old in link.findall("inertial"):
                    link.remove(old)
                _inertial(link, 0.01, 1e-6)

    def _leg_controllers(self, root: ET.Element) -> None:
        """One Gazebo position controller per leg joint, fed by ``/model/<name>/joint/<joint>/cmd_pos``.

        The controller turns the position error into a joint *velocity* command (``use_velocity_commands``): the
        physics engine imposes that velocity, so the legs follow the commanded trajectory kinematically and
        neither sag nor push on the body. The joints start at the stand pose.
        """
        model = root.get("name")
        g = ET.SubElement(root, "gazebo")
        for j in root.findall("joint"):
            if j.get("type") != "revolute":
                continue
            jn = j.get("name")
            v = float(j.find("limit").get("velocity"))
            p = ET.SubElement(g, "plugin", filename="ignition-gazebo-joint-position-controller-system",
                              name="ignition::gazebo::systems::JointPositionController")
            ET.SubElement(p, "joint_name").text = jn
            ET.SubElement(p, "topic").text = f"/model/{model}/joint/{jn}/cmd_pos"
            ET.SubElement(p, "p_gain").text = "150"
            ET.SubElement(p, "i_gain").text = "0"
            ET.SubElement(p, "d_gain").text = "0"
            ET.SubElement(p, "cmd_max").text = f"{v:g}"
            ET.SubElement(p, "cmd_min").text = f"{-v:g}"
            ET.SubElement(p, "use_velocity_commands").text = "true"
            ET.SubElement(p, "initial_position").text = f"{self.stand_angle(jn):.6g}"

    def _sim_collisions(self, root: ET.Element, height: float) -> None:
        """One rigid body: a box for the trunk and four frictionless spheres for the feet."""
        for link in root.findall("link"):
            for c in link.findall("collision"):
                link.remove(c)
        fp = next(l for l in root.findall("link") if l.get("name") == "base_footprint")
        r = float(self.cfg["foot_radius"])
        for leg in LEGS:
            p = self.link_pose(f"{leg}_foot")[:3, 3]
            c = ET.SubElement(fp, "collision", name=f"{leg}_foot_contact")
            ET.SubElement(c, "origin", xyz=_fmt([p[0], p[1], r]), rpy="0 0 0")
            ET.SubElement(ET.SubElement(c, "geometry"), "sphere", radius=str(r))
        (x1, y1), _, (x0, y0), _ = self.cfg["footprint"]
        c = ET.SubElement(fp, "collision", name="trunk")
        ET.SubElement(c, "origin", xyz=_fmt([(x0 + x1) / 2 * 0.8, 0, height]), rpy="0 0 0")
        ET.SubElement(ET.SubElement(c, "geometry"), "box", size=_fmt([(x1 - x0) * 0.7, (y1 - y0) * 0.6, 0.12]))

    def _gazebo(self, root: ET.Element, lidars: list, cam: dict, model: str) -> None:
        g = ET.SubElement(root, "gazebo", reference="base_footprint")
        ET.SubElement(g, "mu1").text = "0.0"
        ET.SubElement(g, "mu2").text = "0.0"
        for lidar in lidars:
            g = ET.SubElement(root, "gazebo", reference=f"{lidar['name']}_link")
            s = ET.SubElement(g, "sensor", name=lidar["name"], type="gpu_lidar")
            ET.SubElement(s, "topic").text = f"/{lidar['name']}/scan"
            ET.SubElement(s, "ignition_frame_id").text = f"{lidar['name']}_link"
            ET.SubElement(s, "update_rate").text = str(lidar["rate_hz"])
            ET.SubElement(s, "always_on").text = "1"
            ray = ET.SubElement(s, "lidar")
            scan = ET.SubElement(ray, "scan")
            h = ET.SubElement(scan, "horizontal")
            ET.SubElement(h, "samples").text = str(lidar["rays"][0])
            ET.SubElement(h, "min_angle").text = f"{-math.radians(lidar['fov_h_deg']) / 2:.5f}"
            ET.SubElement(h, "max_angle").text = f"{math.radians(lidar['fov_h_deg']) / 2:.5f}"
            v = ET.SubElement(scan, "vertical")
            ET.SubElement(v, "samples").text = str(lidar["rays"][1])
            ET.SubElement(v, "min_angle").text = f"{math.radians(lidar['elev_deg'][0]):.5f}"
            ET.SubElement(v, "max_angle").text = f"{math.radians(lidar['elev_deg'][1]):.5f}"
            rng = ET.SubElement(ray, "range")
            ET.SubElement(rng, "min").text = str(lidar["range"][0])
            ET.SubElement(rng, "max").text = str(lidar["range"][1])
            noise = ET.SubElement(ray, "noise")
            ET.SubElement(noise, "type").text = "gaussian"
            ET.SubElement(noise, "stddev").text = "0.01"

        g = ET.SubElement(root, "gazebo", reference=f"{cam['name']}_link")
        s = ET.SubElement(g, "sensor", name=cam["name"], type="camera")
        ET.SubElement(s, "topic").text = f"/{cam['name']}/image"
        ET.SubElement(s, "ignition_frame_id").text = f"{cam['name']}_optical_frame"
        ET.SubElement(s, "update_rate").text = "15"
        ET.SubElement(s, "always_on").text = "1"
        c = ET.SubElement(s, "camera")
        ET.SubElement(c, "horizontal_fov").text = f"{math.radians(cam['hfov_deg']):.5f}"
        img = ET.SubElement(c, "image")
        ET.SubElement(img, "width").text = str(cam["size"][0])
        ET.SubElement(img, "height").text = str(cam["size"][1])
        clip = ET.SubElement(c, "clip")
        ET.SubElement(clip, "near").text = "0.05"
        ET.SubElement(clip, "far").text = "30"
        noise = ET.SubElement(c, "noise")
        ET.SubElement(noise, "type").text = "gaussian"
        ET.SubElement(noise, "stddev").text = "0.005"

        g = ET.SubElement(root, "gazebo")
        p = ET.SubElement(g, "plugin", filename="ignition-gazebo-velocity-control-system",
                          name="ignition::gazebo::systems::VelocityControl")
        ET.SubElement(p, "topic").text = f"/model/{model}/cmd_vel"
        p = ET.SubElement(g, "plugin", filename="ignition-gazebo-odometry-publisher-system",
                          name="ignition::gazebo::systems::OdometryPublisher")
        ET.SubElement(p, "odom_frame").text = "world"
        ET.SubElement(p, "robot_base_frame").text = "base_footprint"
        ET.SubElement(p, "odom_topic").text = f"/model/{model}/ground_truth"
        ET.SubElement(p, "odom_publish_frequency").text = "50"
        ET.SubElement(p, "dimensions").text = "3"


def _inertial(link: ET.Element, mass: float, i: float) -> None:
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=str(mass))
    ET.SubElement(inertial, "inertia", ixx=str(i), ixy="0", ixz="0", iyy=str(i), iyz="0", izz=str(i))


def _fixed(root, name, parent, child, xyz, rpy) -> None:
    ET.SubElement(root, "link", name=child)
    j = ET.SubElement(root, "joint", name=name, type="fixed")
    ET.SubElement(j, "origin", xyz=_fmt(xyz), rpy=_fmt(rpy))
    ET.SubElement(j, "parent", link=parent)
    ET.SubElement(j, "child", link=child)


def _mesh_vertices(path: str) -> np.ndarray:
    """Vertices of a binary/ASCII STL or a Collada file (enough for a bounding box)."""
    import struct

    low = path.lower()
    data = open(path, "rb").read()
    if low.endswith(".stl"):
        if data[:5] == b"solid" and b"facet" in data[:400]:
            vals = [l.split()[1:] for l in data.decode(errors="ignore").splitlines() if l.strip().startswith("vertex")]
            return np.array(vals, float)
        n = struct.unpack("<I", data[80:84])[0]
        rec = np.frombuffer(data[84:84 + n * 50], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
        return rec["v"].reshape(-1, 3).astype(float)
    if low.endswith(".dae"):
        tree = ET.fromstring(data)
        ns = {"c": tree.tag.split("}")[0].strip("{")}
        unit = tree.find("c:asset/c:unit", ns)
        scale = float(unit.get("meter")) if unit is not None else 1.0
        arrays = [np.array(a.text.split(), float) for a in tree.iterfind(".//c:mesh/c:source/c:float_array", ns)
                  if "position" in a.get("id", "").lower()]
        return np.vstack([a.reshape(-1, 3) for a in arrays]) * scale
    raise ValueError(path)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("robot", choices=sorted(load_config()))
    ap.add_argument("--mode", choices=["real", "sim"], default="real")
    ap.add_argument("--no-rear-lidar", action="store_true")
    ap.add_argument("--uri", choices=["file", "package"], default="file")
    ap.add_argument("--name")
    ap.add_argument("--walk", action="store_true", help="sim mode: keep the leg joints movable (visual walking)")
    ap.add_argument("-o", "--output")
    a = ap.parse_args()
    built = DescriptionBuilder(a.robot).build(a.mode, not a.no_rear_lidar, a.uri, a.name, a.walk)
    if a.output:
        open(a.output, "w").write(built.xml)
    else:
        print(built.xml)


if __name__ == "__main__":
    main()
