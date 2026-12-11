"""Turn the simulation URDF into the SDF that Gazebo spawns, with one change URDF cannot express.

On the Go2 and the AS2 the LiDAR (and the camera) sit inside the closed body mesh: on the real robot that
part of the shell is the sensor's own window. Rendered in Gazebo, the shell is opaque and every ray stops
on it. Gazebo's visibility flags fix that: the robot's visuals get their own bit, the robot's own sensors
leave that bit out of their mask, and so they see the world through the body. Other cameras (the GUI, the
video camera) still see the robot.

On the A2 the official mount sits outside the dome and the real sensors do see parts of the robot, so the
body stays visible to them (``sensors_see_body: true`` in robots.yaml) and the self-filter has real work.

Second change: the contact feet must be frictionless (the body slides at the commanded velocity). The URDF says so
with ``<gazebo reference="base_footprint"><mu1>0</mu1>``, but the URDF -> SDF conversion lumps the fixed links into
one and drops those surface settings, which left the feet with default friction: the velocity controller then
fought the floor, turning in place reached under half the commanded rate, and with the walking legs not at all.
``frictionless_contacts`` writes the surface into every collision of the model explicitly.
"""
from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET

ROBOT_BIT = 0x2
ALL_BUT_ROBOT = 0xFFFFFFFF & ~ROBOT_BIT


def urdf_to_sdf(urdf_path: str) -> str:
    out = subprocess.run(["ign", "sdf", "-p", urdf_path], check=True, capture_output=True, text=True).stdout
    return out[out.index("<sdf"):] if "<sdf" in out else out


def frictionless_contacts(sdf_xml: str) -> str:
    """Zero sliding and torsional friction on every collision of the robot model."""
    root = ET.fromstring(sdf_xml)
    for col in root.iter("collision"):
        old = col.find("surface")
        if old is not None:
            col.remove(old)
        fr = ET.SubElement(ET.SubElement(col, "surface"), "friction")
        ode = ET.SubElement(fr, "ode")
        ET.SubElement(ode, "mu").text = "0"
        ET.SubElement(ode, "mu2").text = "0"
        tor = ET.SubElement(fr, "torsional")
        ET.SubElement(tor, "coefficient").text = "0"
        bul = ET.SubElement(fr, "bullet")
        ET.SubElement(bul, "friction").text = "0"
        ET.SubElement(bul, "friction2").text = "0"
        ET.SubElement(bul, "rolling_friction").text = "0"
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode")


def hide_body_from_own_sensors(sdf_xml: str) -> str:
    root = ET.fromstring(sdf_xml)
    for visual in root.iter("visual"):
        flags = visual.find("visibility_flags")
        if flags is None:
            flags = ET.SubElement(visual, "visibility_flags")
        flags.text = str(ROBOT_BIT)
    for sensor in root.iter("sensor"):
        holder = sensor.find("lidar") if sensor.get("type") in ("gpu_lidar", "gpu_ray") else sensor.find("camera")
        if holder is None:
            continue
        mask = holder.find("visibility_mask")
        if mask is None:
            mask = ET.SubElement(holder, "visibility_mask")
        mask.text = str(ALL_BUT_ROBOT)
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode")
