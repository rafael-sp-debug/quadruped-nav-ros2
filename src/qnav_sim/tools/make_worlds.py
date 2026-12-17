#!/usr/bin/env python3
"""Generate the Gazebo test worlds, their ArUco marker models and the true marker poses.

Each world is a plain floor plan (walls, shelves, furniture) described below as data, so the layouts stay
easy to read and change. Markers are DICT_4X4_50 ArUco tags, 0.20 m black square on a 0.26 m white plate,
mounted on walls at 0.45 m (the height of the robots' front cameras). The true marker poses are written
next to each world: they are only used to score the landmark filter, never fed to the robot.

    python3 tools/make_worlds.py [world ...]      # needs OpenCV (cv2.aruco); no names = all

It also rasterises every layout into maps/<world>_plan.pgm/.yaml (nav2 map_server format, map frame ==
world frame). These "floor-plan" maps are exact, so a localisation benchmark that uses them measures the
localiser and not the errors of a SLAM-built map.
"""
from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
MARKER = 0.20           # black square side (what the detector is told)
PLATE = 0.26            # printed sheet incl. white quiet zone
MARKER_Z = 0.45
WALL_T = 0.15
WALL_H = 2.0


def segments_with_gaps(a, b, gaps, width=1.2):
    """Split the wall a->b (axis-aligned) around door centres given along its main axis."""
    (x0, y0), (x1, y1) = a, b
    horizontal = abs(y1 - y0) < 1e-9
    lo, hi = (min(x0, x1), max(x0, x1)) if horizontal else (min(y0, y1), max(y0, y1))
    cuts = [lo]
    for g in sorted(gaps):
        cuts += [g - width / 2, g + width / 2]
    cuts.append(hi)
    out = []
    for s, e in zip(cuts[::2], cuts[1::2]):
        if e - s > 0.05:
            out.append(((s, y0), (e, y0)) if horizontal else ((x0, s), (x0, e)))
    return out


# --------------------------------------------------------------------------------------------- layouts
def office():
    walls = [((-10, -6), (10, -6)), ((-10, 6), (10, 6)), ((-10, -6), (-10, 6)), ((10, -6), (10, 6))]
    walls += segments_with_gaps((-10, 1.2), (10, 1.2), [-6.5, 0, 6.5])
    walls += segments_with_gaps((-10, -1.2), (10, -1.2), [-3.5, 3.5])
    walls += [((-3, 1.2), (-3, 6)), ((3, 1.2), (3, 6)), ((0, -6), (0, -1.2))]
    boxes = [  # tables, cabinets: (cx, cy, sx, sy, h)
        (-6.5, 4.0, 1.6, 0.8, 0.75), (-8.8, 2.4, 0.5, 1.6, 1.8), (0.0, 4.2, 2.2, 0.9, 0.75),
        (6.5, 3.8, 1.2, 1.2, 0.75), (8.9, 5.0, 0.5, 1.2, 1.8), (-5.0, -4.2, 1.8, 0.9, 0.75),
        (5.0, -3.8, 1.0, 2.0, 0.75), (-8.8, -4.8, 0.6, 1.4, 1.8), (2.2, -5.4, 1.4, 0.5, 1.8),
    ]
    # markers: (id, x, y, facing yaw) on wall faces
    w = WALL_T / 2 + 0.006
    markers = [
        (0, -8.0, 1.2 - w, -math.pi / 2), (1, -2.0, 1.2 - w, -math.pi / 2), (2, 3.5, 1.2 - w, -math.pi / 2),
        (3, 8.5, 1.2 - w, -math.pi / 2), (4, -7.0, -1.2 + w, math.pi / 2), (5, 0.0, -1.2 + w, math.pi / 2),
        (6, 7.0, -1.2 + w, math.pi / 2), (7, -10 + w, 0.0, 0.0), (8, 10 - w, 0.0, math.pi),
        (9, -6.5, 6 - w, -math.pi / 2), (10, 0.0, 6 - w, -math.pi / 2), (11, 6.5, 6 - w, -math.pi / 2),
        (12, -5.0, -6 + w, math.pi / 2), (13, 5.0, -6 + w, math.pi / 2),
        (14, -3 + w, 3.6, 0.0), (15, 3 - w, 3.6, math.pi),
    ]
    return walls, boxes, markers


def warehouse():
    walls = [((-12, -8), (12, -8)), ((-12, 8), (12, 8)), ((-12, -8), (-12, 8)), ((12, -8), (12, 8))]
    boxes = []
    # four identical rows of shelving, split by a cross aisle at x = 0: a deliberately repetitive layout
    for y in (-5.0, -1.7, 1.7, 5.0):
        for cx in (-6.0, 6.0):
            boxes.append((cx, y, 8.0, 0.9, 2.2))
    boxes += [(-10.5, -7.0, 1.2, 1.2, 1.0), (10.5, 7.0, 1.2, 1.2, 1.0), (0.0, 7.2, 2.0, 0.8, 1.2)]
    markers = []
    mid = 0
    for y in (-5.0, -1.7, 1.7, 5.0):
        for cx in (-6.0, 6.0):
            for side in (-1, 1):   # both ends of every shelf row, facing out
                x = cx + side * (4.0 + 0.006)
                markers.append((mid, x, y, 0.0 if side > 0 else math.pi))
                mid += 1
    return walls, boxes, markers


def corridor():
    # 40 m long, 2.6 m wide, smooth walls: along the corridor every LiDAR scan looks the same
    walls = [((-20, -1.3), (20, -1.3)), ((-20, 1.3), (20, 1.3)), ((-20, -1.3), (-20, 1.3)),
             ((20, -1.3), (20, 1.3))]
    boxes = [(-12.0, 1.05, 0.4, 0.4, 2.0), (4.0, -1.05, 0.4, 0.4, 2.0)]
    w = WALL_T / 2 + 0.006
    markers = []
    for i, x in enumerate(np.arange(-16, 17, 8.0)):
        markers.append((2 * i, float(x), 1.3 - w, -math.pi / 2))
        markers.append((2 * i + 1, float(x) + 4.0, -1.3 + w, math.pi / 2))
    return walls, boxes, markers


def hall():
    # 24 x 11 m open lobby with four pillars: room to walk around somebody, so it tests how the robot deals with people
    # who cross its way
    walls = [((-12, -5.5), (12, -5.5)), ((-12, 5.5), (12, 5.5)), ((-12, -5.5), (-12, 5.5)), ((12, -5.5), (12, 5.5))]
    boxes = [(x, y, 0.6, 0.6, 2.0) for x in (-4.0, 4.0) for y in (-3.6, 3.6)]
    w = WALL_T / 2 + 0.006
    markers = [(0, -12 + w, -1.2, 0.0), (1, -12 + w, 1.2, 0.0), (2, 12 - w, -1.2, math.pi), (3, 12 - w, 1.2, math.pi)]
    for i, x in enumerate((-8.0, 0.0, 8.0)):
        markers += [(4 + 2 * i, x, 5.5 - w, -math.pi / 2), (5 + 2 * i, x, -5.5 + w, math.pi / 2)]
    return walls, boxes, markers


PLAN_RES = 0.05         # floor-plan map resolution [m/cell]
PLAN_MARGIN = 0.5       # free space kept around the outer walls [m]


def rasterise_plan(walls, boxes):
    """Occupancy grid of a layout: (image uint8 rows top=north, origin (x, y)), occupied 0 / free 254.

    A cell is occupied when its centre lies inside a wall (oriented rectangle, WALL_T thick, extended by
    half a thickness at both ends like the SDF boxes) or inside an obstacle footprint.
    """
    rects = []   # (cx, cy, half_len, half_wid, cos, sin)
    for (x0, y0), (x1, y1) in walls:
        yaw = math.atan2(y1 - y0, x1 - x0)
        rects.append(((x0 + x1) / 2, (y0 + y1) / 2, (math.hypot(x1 - x0, y1 - y0) + WALL_T) / 2, WALL_T / 2, yaw))
    for cx, cy, sx, sy, _h in boxes:
        rects.append((cx, cy, sx / 2, sy / 2, 0.0))
    xmin = min(min(a[0], b[0]) for a, b in walls) - WALL_T / 2
    xmax = max(max(a[0], b[0]) for a, b in walls) + WALL_T / 2
    ymin = min(min(a[1], b[1]) for a, b in walls) - WALL_T / 2
    ymax = max(max(a[1], b[1]) for a, b in walls) + WALL_T / 2
    ox = math.floor((xmin - PLAN_MARGIN) / PLAN_RES) * PLAN_RES
    oy = math.floor((ymin - PLAN_MARGIN) / PLAN_RES) * PLAN_RES
    w = int(math.ceil((xmax + PLAN_MARGIN - ox) / PLAN_RES))
    h = int(math.ceil((ymax + PLAN_MARGIN - oy) / PLAN_RES))
    xs = ox + (np.arange(w) + 0.5) * PLAN_RES
    ys = oy + (np.arange(h) + 0.5) * PLAN_RES
    gx, gy = np.meshgrid(xs, ys)                       # row 0 = smallest y
    occ = np.zeros((h, w), bool)
    for cx, cy, hl, hw, yaw in rects:
        c, s = math.cos(yaw), math.sin(yaw)
        u = (gx - cx) * c + (gy - cy) * s
        v = -(gx - cx) * s + (gy - cy) * c
        occ |= (np.abs(u) <= hl) & (np.abs(v) <= hw)
    img = np.where(occ, 0, 254).astype(np.uint8)[::-1]   # pgm row 0 is the top (largest y)
    return img, (round(ox, 3), round(oy, 3))


def write_plan(name, walls, boxes):
    img, (ox, oy) = rasterise_plan(walls, boxes)
    os.makedirs(os.path.join(PKG, "maps"), exist_ok=True)
    cv2.imwrite(os.path.join(PKG, "maps", f"{name}_plan.pgm"), img)
    with open(os.path.join(PKG, "maps", f"{name}_plan.yaml"), "w") as f:
        f.write(f"image: {name}_plan.pgm\nmode: trinary\nresolution: {PLAN_RES}\norigin: [{ox}, {oy}, 0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")


WORLDS = {"office": office, "warehouse": warehouse, "corridor": corridor, "hall": hall}


# ------------------------------------------------------------------------------------------------ SDF
def marker_model(mid: int) -> None:
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    px = 600
    inner = int(px * MARKER / PLATE)
    draw = cv2.aruco.generateImageMarker if hasattr(cv2.aruco, "generateImageMarker") else cv2.aruco.drawMarker
    img = np.full((px, px), 255, np.uint8)
    o = (px - inner) // 2
    img[o:o + inner, o:o + inner] = draw(d, mid, inner)
    root = os.path.join(PKG, "models", f"aruco_{mid}")
    os.makedirs(os.path.join(root, "materials", "textures"), exist_ok=True)
    cv2.imwrite(os.path.join(root, "materials", "textures", f"aruco_{mid}.png"), img)
    with open(os.path.join(root, "model.config"), "w") as f:
        f.write(f"""<?xml version="1.0"?>
<model><name>aruco_{mid}</name><version>1.0</version><sdf version="1.8">model.sdf</sdf>
<description>ArUco DICT_4X4_50 id {mid}, {MARKER:.2f} m marker on a {PLATE:.2f} m plate</description></model>
""")
    # A flat box whose +x face carries the marker (checked: Gazebo renders it unmirrored, right id).
    with open(os.path.join(root, "model.sdf"), "w") as f:
        f.write(f"""<?xml version="1.0"?>
<sdf version="1.8">
  <model name="aruco_{mid}">
    <static>true</static>
    <link name="plate">
      <visual name="marker">
        <geometry><box><size>0.004 {PLATE} {PLATE}</size></box></geometry>
        <material>
          <ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0 0 0 1</specular>
          <pbr><metal>
            <albedo_map>model://aruco_{mid}/materials/textures/aruco_{mid}.png</albedo_map>
            <roughness>1.0</roughness><metalness>0.0</metalness>
          </metal></pbr>
        </material>
      </visual>
    </link>
  </model>
</sdf>
""")


def box_link(name, cx, cy, sx, sy, h, colour):
    return f"""
      <link name="{name}">
        <pose>{cx:.3f} {cy:.3f} {h / 2:.3f} 0 0 0</pose>
        <collision name="c"><geometry><box><size>{sx:.3f} {sy:.3f} {h:.3f}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{sx:.3f} {sy:.3f} {h:.3f}</size></box></geometry>
          <material><ambient>{colour}</ambient><diffuse>{colour}</diffuse></material></visual>
      </link>"""


def world_sdf(name, walls, boxes, markers):
    links = []
    for i, ((x0, y0), (x1, y1)) in enumerate(walls):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        length = math.hypot(x1 - x0, y1 - y0) + WALL_T
        yaw = math.atan2(y1 - y0, x1 - x0)
        links.append(f"""
      <link name="wall_{i}">
        <pose>{cx:.3f} {cy:.3f} {WALL_H / 2:.3f} 0 0 {yaw:.4f}</pose>
        <collision name="c"><geometry><box><size>{length:.3f} {WALL_T} {WALL_H}</size></box></geometry></collision>
        <visual name="v"><geometry><box><size>{length:.3f} {WALL_T} {WALL_H}</size></box></geometry>
          <material><ambient>0.82 0.82 0.80 1</ambient><diffuse>0.82 0.82 0.80 1</diffuse></material></visual>
      </link>""")
    for i, b in enumerate(boxes):
        links.append(box_link(f"obstacle_{i}", *b, "0.45 0.50 0.58 1"))
    includes = []
    for mid, x, y, yaw in markers:
        includes.append(f"""
    <include><uri>model://aruco_{mid}</uri><name>aruco_{mid}</name>
      <pose>{x:.4f} {y:.4f} {MARKER_Z} 0 0 {yaw:.5f}</pose></include>""")
    return f"""<?xml version="1.0"?>
<!-- generated by qnav_sim/tools/make_worlds.py -->
<sdf version="1.8">
  <world name="{name}">
    <physics name="1ms" type="ignored"><max_step_size>0.004</max_step_size><real_time_factor>1.0</real_time_factor></physics>
    <plugin filename="ignition-gazebo-physics-system" name="ignition::gazebo::systems::Physics"/>
    <plugin filename="ignition-gazebo-user-commands-system" name="ignition::gazebo::systems::UserCommands"/>
    <plugin filename="ignition-gazebo-scene-broadcaster-system" name="ignition::gazebo::systems::SceneBroadcaster"/>
    <plugin filename="ignition-gazebo-sensors-system" name="ignition::gazebo::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <scene><ambient>0.7 0.7 0.7 1</ambient><background>0.85 0.88 0.92 1</background><grid>false</grid>
      <shadows>false</shadows></scene>
    <light type="directional" name="sun">
      <cast_shadows>false</cast_shadows><pose>0 0 12 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse><specular>0.1 0.1 0.1 1</specular>
      <direction>-0.4 0.3 -1.0</direction>
    </light>
    <light type="directional" name="fill">
      <cast_shadows>false</cast_shadows><pose>0 0 12 0 0 0</pose>
      <diffuse>0.45 0.45 0.45 1</diffuse><specular>0 0 0 1</specular><direction>0.5 -0.4 -0.6</direction>
    </light>
    <model name="ground">
      <static>true</static>
      <link name="floor">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>80 80</size></plane></geometry></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>80 80</size></plane></geometry>
          <material><ambient>0.62 0.60 0.56 1</ambient><diffuse>0.62 0.60 0.56 1</diffuse></material></visual>
      </link>
    </model>
    <model name="building">
      <static>true</static>{''.join(links)}
    </model>{''.join(includes)}
  </world>
</sdf>
"""


def main(names) -> None:
    ids = set()
    for name in names or WORLDS:
        make = WORLDS[name]
        walls, boxes, markers = make()
        with open(os.path.join(PKG, "worlds", f"{name}.sdf"), "w") as f:
            f.write(world_sdf(name, walls, boxes, markers))
        truth = {"frame": "world", "marker_size": MARKER, "dictionary": "DICT_4X4_50",
                 "markers": [{"id": m, "x": round(x, 4), "y": round(y, 4), "z": MARKER_Z,
                              "yaw": round(yaw, 5)} for m, x, y, yaw in markers]}
        with open(os.path.join(PKG, "worlds", f"{name}_markers.yaml"), "w") as f:
            f.write("# true marker poses (ground truth, for scoring only); yaw = direction the marker faces\n")
            yaml.safe_dump(truth, f, sort_keys=False)
        write_plan(name, walls, boxes)
        ids |= {m for m, *_ in markers}
        print(f"{name}: {len(walls)} walls, {len(boxes)} obstacles, {len(markers)} markers")
    for mid in sorted(ids):
        marker_model(mid)
    print(f"{len(ids)} marker models")


if __name__ == "__main__":
    main(sys.argv[1:])
