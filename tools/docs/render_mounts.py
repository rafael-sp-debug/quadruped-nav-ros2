#!/usr/bin/env python3
"""Render docs/sensor_mounts.png: each robot in Gazebo with its LiDAR and camera frames drawn on top.

Runs inside the simulation image (needs the built workspace):
    docker/run.sh "python3 /ws/src/repo/tools/docs/render_mounts.py"

For every robot it spawns the model in an empty room with two fixed cameras (side and three-quarter view),
grabs one frame from each, and projects the sensor frames from config/robots.yaml into the images with the
cameras' known pose and intrinsics. What you see is therefore the same transform the stack uses, drawn on
the same model the simulator renders: if a dot is not on the sensor, the configuration is wrong.
"""
from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from qnav_description.urdf_builder import DescriptionBuilder, rpy_matrix, transform

OUT = sys.argv[1] if len(sys.argv) > 1 else "/ws/src/repo/docs/sensor_mounts.png"
W, H, HFOV = 900, 640, 0.75
ROBOTS = [("go2", "Unitree Go2"), ("a2", "Unitree A2"), ("as2", "Unitree AS2")]
CAMS = {"side": (0.0, -1.75, 0.38, 0.0, 0.04, math.pi / 2), "front": (1.35, -0.95, 0.70, 0.0, 0.24, 2.55)}
LIDAR_COL = (214, 96, 30)
CAM_COL = (40, 110, 220)
INK, MUTED = (30, 33, 38), (95, 100, 110)


def world_sdf() -> str:
    cams = ""
    for name, (x, y, z, r, p, yaw) in CAMS.items():
        cams += f"""
    <model name="cam_{name}"><static>true</static><pose>{x} {y} {z} {r} {p} {yaw}</pose>
      <link name="l"><sensor name="c" type="camera"><topic>/doc/{name}</topic><update_rate>2</update_rate>
        <always_on>1</always_on><camera><horizontal_fov>{HFOV}</horizontal_fov>
        <image><width>{W}</width><height>{H}</height></image><clip><near>0.05</near><far>20</far></clip>
        </camera></sensor></link></model>"""
    return f"""<?xml version="1.0"?><sdf version="1.8"><world name="mounts">
    <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
    <plugin filename="ignition-gazebo-user-commands-system" name="ignition::gazebo::systems::UserCommands"/>
    <plugin filename="ignition-gazebo-scene-broadcaster-system" name="ignition::gazebo::systems::SceneBroadcaster"/>
    <plugin filename="ignition-gazebo-sensors-system" name="ignition::gazebo::systems::Sensors">
      <render_engine>ogre2</render_engine></plugin>
    <scene><ambient>0.75 0.75 0.75 1</ambient><background>0.96 0.96 0.97 1</background><shadows>false</shadows></scene>
    <light type="directional" name="sun"><cast_shadows>false</cast_shadows><diffuse>0.9 0.9 0.9 1</diffuse>
      <direction>-0.3 0.5 -1</direction></light>
    <model name="ground"><static>true</static><link name="l">
      <collision name="c"><geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry></collision>
      <visual name="v"><geometry><plane><normal>0 0 1</normal><size>20 20</size></plane></geometry>
        <material><ambient>0.9 0.9 0.9 1</ambient><diffuse>0.9 0.9 0.9 1</diffuse></material></visual>
    </link></model>{cams}
  </world></sdf>"""


def grab(robot: str) -> dict:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image as RosImage

    wpath = os.path.join(tempfile.gettempdir(), "mounts.sdf")
    open(wpath, "w").write(world_sdf())
    launch = subprocess.Popen(["ros2", "launch", "qnav_sim", "sim.launch.py", f"robot:={robot}", f"world:={wpath}"],
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              start_new_session=True)
    bridge = subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge"]
                              + [f"/doc/{n}@sensor_msgs/msg/Image[ignition.msgs.Image" for n in CAMS],
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              start_new_session=True)
    got = {}
    try:
        rclpy.init()
        node = Node("doc_grab")
        for n in CAMS:
            node.create_subscription(RosImage, f"/doc/{n}", lambda m, n=n: got.__setitem__(n, m), 2)
        t0 = time.time()
        while time.time() - t0 < 60 and (len(got) < len(CAMS) or time.time() - t0 < 14):
            rclpy.spin_once(node, timeout_sec=0.2)
        node.destroy_node()
        rclpy.shutdown()
    finally:
        for p in (launch, bridge):
            os.killpg(p.pid, signal.SIGINT)
        time.sleep(3)
        subprocess.run(["pkill", "-9", "-f", "ign gazebo"], check=False)
    return {n: Image.frombytes("RGB", (m.width, m.height), bytes(m.data)) for n, m in got.items()}


def frames(robot: str) -> dict:
    """Sensor frames in the world (robot spawned at the origin): name -> 4x4."""
    b = DescriptionBuilder(robot)
    h = b.stand_height()
    t_fp_base = transform([0, 0, h], [0, 0, 0])
    out = {}
    for lidar in b.cfg["lidars"]:
        parent = t_fp_base if lidar["parent"] == b.cfg["base_link"] else out[lidar["parent"]]
        out[lidar["name"]] = parent @ transform(lidar["xyz"], lidar["rpy"])
    cam = b.cfg["camera"]
    out[cam["name"]] = t_fp_base @ transform(cam["xyz"], cam["rpy"])
    return out


def project(p, cam) -> tuple[float, float]:
    x, y, z, r, pt, yaw = cam
    t = transform([x, y, z], [r, pt, yaw])
    pc = t[:3, :3].T @ (np.asarray(p) - t[:3, 3])
    f = (W / 2) / math.tan(HFOV / 2)
    return W / 2 - f * pc[1] / pc[0], H / 2 - f * pc[2] / pc[0]


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for d in ("/usr/share/fonts/truetype/dejavu/",):
        if os.path.exists(d + name):
            return ImageFont.truetype(d + name, size)
    return ImageFont.load_default()


def annotate(img: Image.Image, robot: str, view: str) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    cam = CAMS[view]
    for name, t in frames(robot).items():
        o = t[:3, 3]
        is_cam = "camera" in name
        col = CAM_COL if is_cam else LIDAR_COL
        # the direction the sensor looks: +z of a Hesai-style dome frame, +x of the camera link,
        # -z of the downward-facing L1 dome is shown as its dome axis too (+z)
        axis = t[:3, 0] if is_cam else t[:3, 2]
        u0, v0 = project(o, cam)
        u1, v1 = project(o + 0.22 * axis, cam)
        d.line([(u0, v0), (u1, v1)], fill=col, width=5)
        ang = math.atan2(v1 - v0, u1 - u0)
        head = [(u1, v1), (u1 - 14 * math.cos(ang - 0.45), v1 - 14 * math.sin(ang - 0.45)),
                (u1 - 14 * math.cos(ang + 0.45), v1 - 14 * math.sin(ang + 0.45))]
        d.polygon(head, fill=col)
        d.ellipse([u0 - 9, v0 - 9, u0 + 9, v0 + 9], fill=col, outline=(255, 255, 255), width=3)
    return img


def main() -> None:
    tiles = []
    for robot, title in ROBOTS:
        shots = grab(robot)
        if len(shots) < len(CAMS):
            print(f"{robot}: missing camera frames", file=sys.stderr)
            sys.exit(1)
        tiles.append((robot, title, [annotate(shots[v], robot, v).resize((W // 2, H // 2)) for v in CAMS]))
        print(f"rendered {robot}")
    tw, th = W // 2, H // 2
    pad, top, gap = 24, 92, 46
    fig = Image.new("RGB", (pad * 2 + 2 * tw + 12, top + len(tiles) * (th + gap) + 110), "white")
    d = ImageDraw.Draw(fig)
    d.text((pad, 18), "Sensor mounts on the simulated robots", font=font(24, True), fill=INK)
    d.text((pad, 52), "Side and three-quarter view of each robot in Gazebo. Dots: the sensor frames the stack uses.",
           font=font(14), fill=MUTED)
    d.text((pad, 70), "Arrows: where each sensor looks.", font=font(14), fill=MUTED)
    y = top
    for robot, title, (side, front) in tiles:
        b = DescriptionBuilder(robot)
        srcs = ", ".join(f"{l['name']}: {l['source']}" for l in b.cfg["lidars"])
        d.text((pad, y), title, font=font(17, True), fill=INK)
        d.text((pad + 150, y + 3), f"LiDAR {srcs};  camera: {b.cfg['camera']['source']}", font=font(13), fill=MUTED)
        fig.paste(side, (pad, y + 24))
        fig.paste(front, (pad + tw + 12, y + 24))
        y += th + gap
    y += 4
    d.text((pad, y), "Colour key:", font=font(14, True), fill=INK)
    x = pad + 110
    for col, label in ((LIDAR_COL, "LiDAR frame and the axis of its field of view"),
                       (CAM_COL, "front camera frame and its viewing direction")):
        d.ellipse([x, y + 2, x + 14, y + 16], fill=col)
        d.text((x + 20, y), label, font=font(14), fill=INK)
        x += 20 + d.textlength(label, font=font(14)) + 30
    d.text((pad, y + 30), "official = joint of the official Unitree URDF (unitree_ros).", font=font(12), fill=MUTED)
    d.text((pad, y + 48), "estimated = not published by Unitree; placed on the LiDAR dome of the official body mesh (AS2).",
           font=font(12), fill=MUTED)
    d.text((pad, y + 66), "Legs frozen at the stand pose: the simulator slides the body; Unitree's controller walks the real robot.", font=font(12), fill=MUTED)
    fig.save(OUT)
    print(f"wrote {OUT} {fig.size}")


if __name__ == "__main__":
    main()
