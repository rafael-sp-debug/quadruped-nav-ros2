#!/usr/bin/env python3
"""Generate the SVG diagrams of the README: the ROS 2 node graph, the state machine, the localisation data flow,
the moving-object tracking flow and the planning around people.

    python3 docs/diagrams.py
"""
from __future__ import annotations

import os
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))

# one colour per job, the same in every diagram of this repo
PALETTE = {
    "robot": ("#e9ecef", "#6c757d"),   # robot / simulator: where the data comes from and the commands go
    "perc": ("#fde8d7", "#d9480f"),    # perception: clouds, scan, markers
    "loc": ("#dbe9fb", "#1864ab"),     # localisation: where the robot is
    "nav": ("#d8f3dc", "#2b8a3e"),     # navigation: where to go and how
    "cam": ("#fff3bf", "#b08900"),     # what the camera recognises
    "track": ("#fde2ef", "#c2255c"),   # moving objects: people and other things that move
}
# kinds of state in the state machine
STATES = {
    "wait": ("#f1f3f5", "#868e96"), "go": ("#d8f3dc", "#2b8a3e"), "fix": ("#fff3bf", "#e67700"),
    "jump": ("#e5dbff", "#6741d9"), "end": ("#dbe4ff", "#364fc7"),
}
INK, MUTED = "#212529", "#5c636a"
FONT = "font-family='DejaVu Sans, Helvetica, Arial, sans-serif'"


class Svg:
    def __init__(self, w: int, h: int):
        self.w, self.h, self.parts = w, h, []
        self.parts.append(
            "<defs><marker id='a' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' "
            f"orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='{MUTED}'/></marker></defs>")
        self.parts.append(f"<rect width='{w}' height='{h}' fill='white'/>")

    def text(self, x, y, s, size=13, weight="normal", fill=INK, anchor="start"):
        self.parts.append(f"<text x='{x}' y='{y}' {FONT} font-size='{size}' font-weight='{weight}' fill='{fill}' "
                          f"text-anchor='{anchor}'>{escape(s)}</text>")

    def box(self, x, y, w, h, kind, title, sub="", dashed=False, ours=True):
        fill, stroke = PALETTE[kind]
        dash = " stroke-dasharray='6 4'" if dashed else ""
        width = 2.2 if ours else 1.2
        self.parts.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='8' fill='{fill}' stroke='{stroke}' "
                          f"stroke-width='{width}'{dash}/>")
        self.text(x + w / 2, y + (h / 2 if not sub else h / 2 - 5) + 5, title, 13, "bold", INK, "middle")
        if sub:
            self.text(x + w / 2, y + h / 2 + 14, sub, 11, "normal", MUTED, "middle")

    def group(self, x, y, w, h, label, kind, anchor="start"):
        _, stroke = PALETTE[kind]
        self.parts.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='12' fill='none' stroke='{stroke}' "
                          f"stroke-opacity='0.45' stroke-width='1.2'/>")
        if anchor == "end":
            self.text(x + w - 10, y + 18, label, 12, "bold", stroke, "end")
        else:
            self.text(x + 10, y + 18, label, 12, "bold", stroke)

    def card(self, x, y, w, h, kind, title, lines, dashed=False):
        """Box with a left-aligned title and several plain-language lines (used by the step diagrams)."""
        fill, stroke = PALETTE[kind]
        dash = " stroke-dasharray='6 4'" if dashed else ""
        self.parts.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='8' fill='{fill}' stroke='{stroke}' "
                          f"stroke-width='2.2'{dash}/>")
        self.text(x + 14, y + 22, title, 13, "bold")
        for i, line in enumerate(lines):
            self.text(x + 14, y + 41 + 17 * i, line, 11, "normal", MUTED)

    def arrow(self, pts, label="", lx=None, ly=None, anchor="middle", dashed=False):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        dash = " stroke-dasharray='6 4'" if dashed else ""
        self.parts.append(f"<path d='{d}' fill='none' stroke='{MUTED}' stroke-width='1.6'{dash} marker-end='url(#a)'/>")
        if label:
            mx = lx if lx is not None else (pts[0][0] + pts[-1][0]) / 2
            my = ly if ly is not None else (pts[0][1] + pts[-1][1]) / 2 - 6
            self.text(mx, my, label, 11, "normal", MUTED, anchor)

    def legend(self, x, y, items, title="Colour key:"):
        self.text(x, y + 12, title, 13, "bold")
        cx = x + 95
        for kind, label in items:
            if kind == "dashed":
                self.parts.append(f"<rect x='{cx}' y='{y}' width='26' height='16' rx='4' fill='white' stroke='{MUTED}' "
                                  "stroke-dasharray='5 3'/>")
            elif kind == "thin":
                self.parts.append(f"<rect x='{cx}' y='{y}' width='26' height='16' rx='4' fill='white' stroke='{MUTED}' "
                                  "stroke-width='1'/>")
            elif kind == "thick":
                self.parts.append(f"<rect x='{cx}' y='{y}' width='26' height='16' rx='4' fill='white' stroke='{INK}' "
                                  "stroke-width='2.4'/>")
            else:
                fill, stroke = PALETTE[kind]
                self.parts.append(f"<rect x='{cx}' y='{y}' width='26' height='16' rx='4' fill='{fill}' stroke='{stroke}'/>")
            self.text(cx + 32, y + 13, label, 12)
            cx += 32 + 7.0 * len(label) + 26

    def save(self, name):
        path = os.path.join(HERE, name)
        with open(path, "w") as f:
            f.write(f"<svg xmlns='http://www.w3.org/2000/svg' width='{self.w}' height='{self.h}' "
                    f"viewBox='0 0 {self.w} {self.h}'>" + "".join(self.parts) + "</svg>")
        print("wrote", path)


def node_graph():
    s = Svg(1180, 985)
    s.text(24, 34, "ROS 2 node graph", 22, "bold")
    s.text(24, 52, "Read left to right: sensors (1) become a clean scan and marker sightings (2), those place the robot on the "
           "map (3), and Nav2 drives the route (4) back to the robot.", 13, "normal", MUTED)

    # 1 robot / simulator
    s.group(20, 80, 200, 560, "1  Robot or Gazebo", "robot")
    s.box(36, 110, 168, 58, "robot", "LiDARs", "/<lidar>/points")
    s.box(36, 200, 168, 58, "robot", "Front camera", "/front_camera/image_raw")
    s.box(36, 290, 168, 58, "robot", "State estimator", "/odom, TF odom→base")
    s.box(36, 380, 168, 58, "robot", "robot_state_publisher", "TF base→sensors", ours=False)
    s.box(36, 560, 168, 58, "robot", "Locomotion", "Unitree controller / sim")

    # 2 perception
    s.group(250, 80, 220, 400, "2  Perception", "perc")
    s.box(266, 110, 188, 58, "perc", "cloud_self_filter", "drops body, floor, far")
    s.box(266, 200, 188, 58, "perc", "pointcloud_to_laserscan", "/scan", ours=False)
    s.box(266, 290, 188, 58, "perc", "aruco_detector", "/aruco/observations")
    s.box(266, 400, 188, 58, "perc", "person_detector", "/camera/people", dashed=True)

    # 3 localisation
    s.group(500, 80, 330, 400, "3  Localisation", "loc")
    s.box(516, 110, 140, 58, "loc", "slam_toolbox", "builds /map", dashed=True, ours=False)
    s.box(674, 110, 140, 58, "loc", "map_server", "/map", ours=False)
    s.box(516, 200, 140, 58, "loc", "AMCL", "/amcl_pose", ours=False)
    s.box(674, 200, 140, 58, "loc", "landmark_map", "Kalman per marker")
    s.box(595, 330, 160, 64, "loc", "pose_fusion", "EKF: odom+AMCL+markers")

    # 4 navigation
    s.group(860, 80, 300, 560, "4  Navigation", "nav")
    s.box(880, 110, 260, 58, "nav", "route_manager", "named routes → goals")
    s.box(880, 230, 260, 58, "nav", "Nav2 bt_navigator + planner", "+ people_layer: where paths would meet", ours=False)
    s.box(880, 350, 260, 58, "nav", "Nav2 controller (MPPI, omni)", "+ PeopleCritic: where people will be", ours=False)
    s.box(880, 470, 260, 58, "nav", "velocity_smoother", "/cmd_vel", ours=False)

    # edges: robot -> perception
    s.arrow([(204, 139), (266, 139)], "points", 235, 132)
    s.arrow([(204, 229), (240, 229), (240, 319), (266, 319)], "image", 208, 222, "start")
    s.arrow([(240, 319), (240, 429), (266, 429)])
    s.arrow([(360, 168), (360, 200)])
    s.text(366, 188, "/points_filtered", 11, "normal", MUTED)
    # perception -> localisation
    s.arrow([(454, 229), (516, 229)], "/scan", 485, 222)
    s.arrow([(454, 229), (480, 229), (480, 139), (516, 139)])
    s.arrow([(454, 319), (744, 319), (744, 258)], "markers", 690, 312, "start")
    s.arrow([(454, 340), (595, 340)])
    # localisation internal
    s.arrow([(656, 229), (674, 229)])
    s.arrow([(586, 258), (586, 362), (595, 362)], "AMCL pose", 590, 300, "start")
    s.arrow([(780, 258), (780, 362), (755, 362)], "/landmarks", 786, 300, "start")
    s.arrow([(744, 168), (744, 182), (586, 182), (586, 200)])
    s.arrow([(204, 319), (230, 319), (230, 497), (675, 497), (675, 394)], "odom", 350, 491)
    # localisation -> navigation
    s.arrow([(755, 380), (840, 380), (840, 139), (880, 139)], "map→odom, /map, pose", 846, 190, "start")
    s.arrow([(1010, 168), (1010, 230)], "NavigateThroughPoses", 1016, 204, "start")
    s.arrow([(1010, 288), (1010, 350)], "path", 1016, 324, "start")
    s.arrow([(1010, 408), (1010, 470)], "cmd_vel", 1016, 444, "start")
    s.arrow([(1010, 528), (1010, 589), (204, 589)], "/cmd_vel  (vx, vy, wz)", 730, 582)
    s.arrow([(454, 128), (470, 128), (470, 72), (852, 72), (852, 368), (880, 368)], "/points_filtered, /points_free (costmaps)", 660, 68)

    # 5 moving objects (optional) and simulation-only helpers
    s.group(500, 610, 330, 130, "5  Moving objects (optional)", "track", "end")
    s.box(520, 645, 240, 70, "track", "moving_object_tracker", "joins LiDAR and camera", dashed=True)
    s.arrow([(480, 229), (480, 680), (520, 680)])
    s.text(474, 630, "/scan", 11, "normal", MUTED, "end")
    s.arrow([(454, 429), (490, 429), (490, 660), (520, 660)])
    s.text(472, 550, "/camera/people", 11, "normal", MUTED, "end")
    s.arrow([(840, 380), (840, 680), (760, 680)])
    s.text(770, 673, "/map, TF", 11, "normal", MUTED)
    s.arrow([(760, 700), (1150, 700), (1150, 379), (1140, 379)], dashed=True)
    s.arrow([(1150, 379), (1150, 259), (1140, 259)], dashed=True)
    s.text(850, 693, "/tracking/objects: position and velocity of everybody", 11, "normal", MUTED)
    s.arrow([(545, 645), (545, 258)], dashed=True)
    s.text(551, 468, "/scan_static  (dynamic_filter:=true)", 11, "normal", MUTED)

    s.box(36, 780, 168, 58, "robot", "pedestrians", "qnav_sim, simulation only", dashed=True)
    s.arrow([(120, 780), (120, 618)])
    s.text(128, 700, "/people/<name>/cmd_vel", 11, "normal", MUTED)
    s.box(266, 780, 188, 58, "robot", "truth_viz", "qnav_sim, simulation only", dashed=True)
    s.box(560, 780, 220, 58, "robot", "RViz", "tracks, ground truth, estimate", ours=False)
    s.arrow([(454, 809), (560, 809)], "/viz/*", 507, 802)
    s.arrow([(670, 715), (670, 780)])
    s.text(678, 752, "/tracking/objects, /tracking/markers", 11, "normal", MUTED)

    s.legend(24, 880, [("robot", "robot or simulator"), ("perc", "perception"), ("loc", "localisation"),
                       ("nav", "navigation"), ("track", "moving objects")])
    s.legend(24, 908, [("thick", "written in this repo"), ("thin", "standard ROS 2 / Nav2 package"),
                       ("dashed", "optional: mapping, people and moving objects (tracking:=true) or simulation only")], "Outline:")
    s.text(24, 948, "In mapping runs slam_toolbox publishes map→odom and pose_fusion is off; in navigation runs map_server "
           "serves the saved map and pose_fusion owns map→odom (AMCL's own TF is disabled).", 11, "normal", MUTED)
    s.text(24, 966, "AMCL reads /scan unless dynamic_filter:=true, then it reads /scan_static (the scan without confirmed moving "
           "objects). Pedestrians follow a script but step aside for the robot, except in the hall.", 11, "normal", MUTED)
    s.save("node_graph.svg")


def fusion_flow():
    s = Svg(1060, 420)
    s.text(24, 34, "How the robot's position is estimated", 22, "bold")
    s.text(24, 58, "Every 33 ms the odometry predicts (1); AMCL (2) and each mapped marker in view (3) correct it, unless "
           "they disagree too much with the prediction (4).", 13, "normal", MUTED)
    s.box(30, 100, 220, 70, "robot", "1  Odometry", "legs + IMU: smooth, but drifts")
    s.box(30, 200, 220, 70, "loc", "2  AMCL", "LiDAR vs map: absolute, can jump")
    s.box(30, 300, 220, 70, "perc", "3  ArUco sighting", "marker pose in the camera")
    s.box(330, 300, 220, 70, "loc", "Landmark map", "Kalman filter per marker")
    s.box(640, 180, 220, 90, "loc", "4  EKF (x, y, yaw)", "gate: Mahalanobis, 99 %")
    s.box(900, 120, 140, 60, "nav", "map→odom TF", "for Nav2")
    s.box(900, 260, 140, 60, "nav", "pose + covariance", "/localization/pose")
    s.arrow([(250, 135), (600, 135), (600, 200), (640, 200)], "predict: covariance grows with distance", 420, 128)
    s.arrow([(250, 235), (640, 235)], "update (rejected if it disagrees)", 445, 228)
    s.arrow([(250, 335), (330, 335)], "map frame", 290, 328)
    s.arrow([(550, 335), (600, 335), (600, 255), (640, 255)], "update with marker + its own uncertainty", 560, 360, "start")
    s.arrow([(140, 270), (140, 285), (440, 285), (440, 300)], "robot pose for the marker", 300, 296)
    s.arrow([(860, 205), (900, 155)])
    s.arrow([(860, 245), (900, 285)])
    s.legend(24, 392, [("robot", "odometry"), ("loc", "estimation"), ("perc", "camera"), ("nav", "outputs to Nav2")])
    s.save("fusion_flow.svg")


def tracking_flow():
    s = Svg(1180, 900)
    s.text(24, 34, "How moving objects are found and followed", 22, "bold")
    s.text(24, 58, "Read top to bottom, steps 1 to 7, repeated for every LiDAR scan; the camera (right) says which "
           "objects are people.", 13, "normal", MUTED)
    X, W = 40, 700
    s.card(X, 100, W, 62, "robot", "1  Scan + robot pose on the map",
           ["Every LiDAR beam is placed in map coordinates using the robot pose given by the localiser."])
    s.card(X, 190, W, 62, "perc", "2  Keep the points the map does not explain",
           ["Points within 0.25 m of a mapped wall or obstacle are dropped; what is left is new in the room (a person, a box)."])
    s.card(X, 280, W, 62, "perc", "3  Group them into person-sized clusters",
           ["Neighbouring points are joined (legs and torso merge); groups under 3 points or wider than 1 m are ignored."])
    s.card(X, 370, W, 62, "track", "4  Predict every track",
           ["Each known object is moved forward in time assuming constant velocity; its uncertainty grows meanwhile."])
    s.card(X, 460, W, 115, "track", "5  Match tracks and clusters (Mahalanobis gate)",
           ["A cluster can only match a track if it is close enough to the prediction, measured in units of uncertainty.",
            "a  unique matches (one track, one cluster) are accepted directly",
            "b  ambiguous ones: many pairings are tried (RANSAC hypotheses) and the most consistent pairing wins",
            "c  leftovers: the gate is widened and matching is tried once more"])
    s.card(X, 603, W, 72, "track", "6  Create, confirm, delete",
           ["Unmatched clusters start new tracks; a track is confirmed after 3 hits, shown for 1 s without a match",
            "and remembered for 5 s, so the same person keeps their number."])
    s.card(X, 703, 340, 70, "track", "7  Objects, and which are people",
           ["/tracking/objects, /tracking/markers"])
    s.card(X + 360, 703, 340, 70, "loc", "7  Scan without people or moving objects",
           ["/scan_static, read by AMCL (dynamic_filter:=true)"], dashed=True)

    # data flow between steps
    for y0, label in [(162, "points in map coordinates"), (252, "unexplained points"), (342, "cluster centres"),
                      (432, "predicted positions + uncertainty"), (575, "matched / unmatched clusters")]:
        s.arrow([(390, y0), (390, y0 + 28)], label, 398, y0 + 18, "start")
    s.arrow([(210, 675), (210, 703)])
    s.arrow([(570, 675), (570, 703)])
    s.text(218, 692, "confirmed tracks", 11, "normal", MUTED)

    # inputs and safeguards on the right
    s.card(800, 100, 340, 90, "robot", "Inputs",
           ["/scan  LiDAR, 360 degrees", "/map  the known floor plan", "TF  robot pose on the map"])
    s.arrow([(800, 131), (740, 131)])
    s.card(800, 240, 340, 88, "cam", "A  Find people in the front camera",
           ["person_detector: any network that returns boxes", "(YOLOX-s by default, about 3 images per second).",
            "An image without people is reported too."], dashed=True)
    s.card(800, 375, 340, 150, "cam", "B  Join boxes and tracks",
           ["Direction of the box = direction of the track?", "Distance (from the feet or the height) too?",
            "\u2022 box and track agree: more likely a person", "\u2022 in view but without a box: less likely",
            "\u2022 out of view or hidden: nothing changes", "Two images are needed to call it a person."], dashed=True)
    s.arrow([(970, 328), (970, 375)], "boxes", 980, 355, "start")
    s.arrow([(800, 500), (770, 500), (770, 639), (740, 639)])
    s.text(764, 594, "person?", 11, "normal", MUTED, "end")
    s.group(800, 613, 340, 160, "Safeguards for AMCL's scan", "loc")
    for i, (dx, line) in enumerate([(0, "\u2022 Too much unexplained (over 25 % of beams)?"),
                                    (10, "Probably mislocalised: do not filter."),
                                    (0, "\u2022 Large clusters (over 1 m) are never removed."),
                                    (0, "\u2022 Only moving objects and recognised people go,"),
                                    (10, "and at most 20 % of the beams.")]):
        s.text(814 + dx, 650 + 19 * i, line, 11, "normal", INK)
    s.arrow([(800, 738), (740, 738)], "checks", 770, 730)

    s.legend(24, 800, [("robot", "inputs (scan, map, pose)"), ("perc", "detection from the scan"),
                       ("track", "following objects"), ("cam", "camera: is it a person?"), ("loc", "to the localiser (AMCL)")])
    s.legend(24, 828, [("dashed", "optional: camera (person_detection) and filtered scan (dynamic_filter)")], "Outline:")
    s.text(24, 868, "Based on ML-RANSAC (Bahraini et al., 2019), adapted: known map, positions from the LiDAR only, tracks "
           "decoupled from the pose filter.", 11, "normal", MUTED)
    s.text(24, 886, "Tracks are in map coordinates, so any error in the robot pose shifts all of them by the same offset.",
           11, "normal", MUTED)
    s.save("tracking_flow.svg")


def prediction_flow():
    """Both panels use the same scene, to scale: 80 px = 1 m, robot 0.7 m/s, person 1 m/s."""
    s = Svg(1180, 680)
    s.text(24, 34, "How the robot plans around somebody who is walking", 22, "bold")
    s.text(24, 58, "The robot goes right and a person walks up across its way. First the route avoids the place where they would meet "
           "(left), then every step is", 13, "normal", MUTED)
    s.text(24, 75, "checked against where the person will be at that same moment (right). Seen from above.", 13, "normal", MUTED)
    person, robot, route = PALETTE["track"][1], PALETTE["robot"], "#1971c2"
    bad, good = "#e03131", PALETTE["nav"][1]
    PX, V, W = 80, 0.7 * 80, 1.0 * 80
    start_y = 470

    def disc(x, y, r, fill, opacity=1.0, stroke="none"):
        s.parts.append(f"<circle cx='{x}' cy='{y}' r='{r}' fill='{fill}' fill-opacity='{opacity}' stroke='{stroke}' "
                       "stroke-width='2'/>")

    def line(d, colour, width=3):
        s.parts.append(f"<path d='{d}' fill='none' stroke='{colour}' stroke-width='{width}' stroke-linecap='round'/>")

    def body(x, y, angle=0, opacity=1.0):
        s.parts.append(f"<g transform='translate({x} {y}) rotate({angle})' opacity='{opacity}'><rect x='-32' y='-18' "
                       f"width='64' height='36' rx='8' fill='{robot[0]}' stroke='{robot[1]}' stroke-width='2'/>"
                       f"<path d='M14,-8 L24,0 L14,8' fill='none' stroke='{robot[1]}' stroke-width='2.5'/></g>")

    def walker(x, y, number=""):
        disc(x, y, 20, person, 0.9 if not number else 0.25, person)
        if number:
            s.text(x + 26, y + 5, number, 14, "bold", person)

    for x0, title, sub in ((24, "1  Planner, once per second", "Where and when would we meet? Make that place expensive."),
                           (604, "2  Controller, 10 times per second", "Try many moves; compare each with the person at the same second.")):
        s.group(x0, 92, 552, 440, "", "nav")
        s.text(x0 + 14, 117, title, 14, "bold", good)
        s.text(x0 + 14, 136, sub, 12, "normal", MUTED)

    # 1: the same formula as people_layer (meetings)
    rx, ry, px = 130, 270, 270
    for k in range(0, 26):
        t = 0.2 * k
        y = start_y - W * t
        share = 1 - abs(((px - rx) ** 2 + (y - ry) ** 2) ** 0.5 / V - t) / 1.5
        if share > 0 and y > 175:
            disc(px, round(y, 1), 48, "#ff922b", round(0.09 * min(1, 1.5 * share), 3))
    for t in (1, 2, 3):
        disc(px, start_y - W * t, 6, person)
        s.text(px + 12, start_y - W * t + 4, f"in {t} s", 12)
    line(f"M{px},{start_y - 20} L{px},{start_y - W}", person)
    walker(px, start_y)
    s.text(px + 28, start_y + 5, "person, now", 12)
    line(f"M{rx},{ry} C190,275 200,382 272,382 S400,272 540,270", route, 4)
    body(rx, ry)
    s.text(rx, ry - 28, "robot, now", 12, anchor="middle")
    s.text(420, 340, "the route passes", 12, fill=route)
    s.text(420, 356, "behind the person", 12, fill=route)

    # 2: numbered instants
    rx, px = 710, 850
    for t in (1, 2, 3):
        walker(px, start_y - W * t, str(t))
    walker(px, start_y)
    s.text(px + 28, start_y + 5, "person, now", 12)
    body(rx + 2 * V, ry, 0, 0.6)                         # the robot itself at second 2, in both moves
    body(797, 347, 48, 0.6)
    line(f"M{rx},{ry} L{rx + 3.6 * V},{ry}", bad)
    line(f"M{rx},{ry} C748,276 776,330 812,362 S880,398 930,384", good)
    for t, (x, y) in enumerate(((rx + V, ry), (rx + 2 * V, ry), (rx + 3 * V, ry)), 1):
        disc(x, y, 10, "white", 1, bad)
        s.text(x, y + 5, str(t), 13, "bold", bad, "middle")
    for t, (x, y) in enumerate(((756, 299), (797, 347), (845, 380)), 1):
        disc(x, y, 10, "white", 1, good)
        s.text(x, y + 5, str(t), 13, "bold", good, "middle")
    body(rx, ry)
    s.text(rx, ry - 28, "robot, now", 12, anchor="middle")
    s.text(930, 264, "straight on: at second 2 they touch,", 12, fill=bad)
    s.text(930, 280, "discarded", 12, fill=bad)
    s.text(938, 380, "behind: at every second", 12, fill=good)
    s.text(938, 396, "there is room, chosen", 12, fill=good)
    s.text(618, 518, "Same number = same moment, in seconds. The pale robot is at second 2.", 12, "normal", MUTED)

    # key
    s.text(24, 561, "Colour key:", 13, "bold")
    items = [(person, "person, and where they will be"), ("#ff922b", "expensive: we would meet here"), (route, "planned route"),
             (bad, "move that touches somebody"), (good, "move that keeps its distance")]
    x = 119
    for colour, label in items:
        disc(x + 8, 557, 8, colour, 0.8)
        s.text(x + 23, 561, label, 12)
        x += 23 + 6.8 * len(label) + 24
    for i, text in enumerate((
            "The expensive place is never forbidden: if there is no other way, the robot still goes, and the controller decides when. "
            "Trust in the prediction fades with time.",
            "Only objects that the tracker has confirmed and that are moving are predicted, at constant speed and direction. "
            "Somebody who turns suddenly is noticed only after turning.",
            "Without recent tracks (half a second) both parts add nothing and Nav2 works as usual.")):
        s.text(24, 596 + 19 * i, text, 11.5, "normal", MUTED)
    s.save("prediction_flow.svg")


def state_machine():
    s = Svg(1180, 1020)
    s.text(24, 34, "What the robot is doing: two state machines side by side", 22, "bold")
    s.text(24, 58, "Start at the black dots. The left one drives the route, the right one keeps the position; both run at the "
           "same time. Text on an arrow = what makes the state change.", 13, "normal", MUTED)

    def dot(x, y, end=False):
        if end:
            s.parts.append(f"<circle cx='{x}' cy='{y}' r='12' fill='white' stroke='{INK}' stroke-width='2'/>")
        s.parts.append(f"<circle cx='{x}' cy='{y}' r='7' fill='{INK}'/>")

    def state(x, y, w, h, colour, title, lines):
        fill, stroke = STATES[colour]
        s.parts.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='20' fill='{fill}' stroke='{stroke}' stroke-width='2.2'/>")
        s.text(x + w / 2, y + 26, title, 15, "bold", INK, "middle")
        for i, line in enumerate(lines):
            s.text(x + w / 2, y + 46 + 17 * i, line, 12, "normal", MUTED, "middle")

    def note(x, y, lines, anchor="start"):
        for i, line in enumerate(lines):
            s.text(x, y + 16 * i, line, 12, "normal", INK, anchor)

    # ---------------------------------------------------------------- A  route (route_manager + RouteProgress)
    s.group(20, 80, 560, 820, "A  Following a route (route_manager)", "nav")
    dot(230, 124)
    s.arrow([(230, 131), (230, 160)])
    state(120, 160, 220, 72, "wait", "Idle", ["no route running", "robot stands still"])
    s.arrow([(230, 232), (230, 300)])
    note(242, 262, ["start a route", "(known name, Nav2 is ready)"])
    state(120, 300, 220, 90, "go", "Driving a leg", ["Nav2 walks up to 5 waypoints,", "plans around obstacles", "and counts the ones reached"])
    # leg reached -> next leg
    s.arrow([(120, 325), (60, 325), (60, 365), (120, 365)])
    note(46, 410, ["leg reached,", "more to go", "(or next lap)"])
    # failure
    s.arrow([(230, 390), (230, 470)])
    note(242, 426, ["leg failed or rejected,", "1st time at this waypoint"])
    state(120, 470, 220, 72, "fix", "Retry", ["same leg again, from the", "first waypoint not reached"])
    s.arrow([(340, 490), (400, 490), (400, 375), (340, 375)])
    note(410, 440, ["leg sent again"])
    s.arrow([(230, 542), (230, 620)])
    note(242, 576, ["fails again at", "the same waypoint"])
    state(120, 620, 220, 72, "fix", "Skip the waypoint", ["note it as skipped and", "go on with the next one"])
    s.arrow([(340, 655), (545, 655), (545, 345), (340, 345)])
    note(536, 596, ["waypoints left"], "end")
    s.arrow([(230, 692), (230, 770)])
    note(242, 728, ["that was the last one"])
    # end states
    state(26, 770, 264, 90, "end", "Finished", ["last waypoint passed; says", "whether any was skipped"])
    state(310, 770, 250, 90, "end", "Cancelled", ["/route_manager/cancel,", "accepted at any moment;", "Nav2 is told to stop"])
    s.arrow([(120, 312), (34, 312), (34, 770)])
    note(44, 742, ["last waypoint", "reached"])
    s.arrow([(340, 318), (565, 318), (565, 745), (435, 745), (435, 770)])
    note(552, 734, ["cancel"], "end")

    # ---------------------------------------------------------------- B  position (pose_fusion)
    s.group(610, 80, 550, 820, "B  Knowing where it is (pose_fusion)", "loc")
    dot(790, 124)
    s.arrow([(790, 131), (790, 160)])
    state(680, 160, 220, 72, "wait", "Waiting for a start", ["no position yet:", "nothing to correct"])
    s.arrow([(790, 232), (790, 300)])
    note(802, 262, ["start pose given, or", "first AMCL position"])
    state(680, 300, 220, 90, "go", "Tracking", ["odometry predicts, AMCL and", "ArUco markers correct;", "publishes map → odom"])
    s.arrow([(900, 325), (960, 325), (960, 365), (900, 365)])
    note(970, 316, ["correction agrees:", "use it"])
    s.arrow([(760, 390), (760, 480)])
    note(750, 426, ["a correction is too", "far from the prediction"], "end")
    state(680, 480, 220, 90, "fix", "Doubting", ["that correction is ignored", "and counted; the robot keeps", "walking on the prediction"])
    s.arrow([(820, 480), (820, 390)])
    note(832, 426, ["the next one", "agrees again"])
    # recoveries
    for x, title, lines in ((622, "Trust the markers", ["jump to the place the", "markers agree on and", "restart AMCL there"]),
                            (794, "Trust AMCL", ["restart the filter", "from AMCL's position"]),
                            (966, "Restart AMCL", ["it goes back to the", "filter's position"])):
        state(x, 690, 160, 96, "jump", title, lines)
    s.arrow([(720, 570), (720, 605), (702, 605), (702, 690)])
    s.arrow([(790, 570), (790, 605), (874, 605), (874, 690)])
    s.arrow([(860, 570), (860, 590), (1046, 590), (1046, 690)])
    for x, lines in ((710, ["ignored markers", "agree with", "each other"]), (882, ["AMCL ignored 15x,", "no marker backs", "the filter"]),
                     (1054, ["AMCL ignored", "10x, markers", "back the filter"])):
        note(x, 634, lines)
    s.arrow([(702, 786), (702, 830), (1148, 830), (1148, 345), (900, 345)])
    s.parts.append(f"<path d='M874,786 L874,830 M1046,786 L1046,830' fill='none' stroke='{MUTED}' stroke-width='1.6'/>")
    note(716, 850, ["position fixed: back to Tracking"])
    note(624, 884, ["Agree / disagree is decided by a 99 % Mahalanobis gate."])

    s.text(24, 932, "Colour key:", 13, "bold")
    x = 120
    for key, label in (("wait", "waiting"), ("go", "normal operation"), ("fix", "something went wrong, trying again"),
                       ("jump", "recovery: the position is reset"), ("end", "route over")):
        fill, stroke = STATES[key]
        s.parts.append(f"<rect x='{x}' y='920' width='26' height='16' rx='6' fill='{fill}' stroke='{stroke}' stroke-width='1.6'/>")
        s.text(x + 33, 933, label, 12)
        x += 33 + 7.0 * len(label) + 26
    s.text(24, 964, "After Finished or Cancelled the manager accepts a new route, exactly like in Idle. A looping route starts the next "
           "lap instead of finishing, unless it reached no waypoint at all in the last one.", 11, "normal", MUTED)
    s.text(24, 982, "The two machines do not command each other: a lost position shows up on the left only as legs that fail.",
           11, "normal", MUTED)
    s.text(24, 1000, "The state names on the right are descriptions: the node reports them as counters on /localization/stats.",
           11, "normal", MUTED)
    s.save("state_machine.svg")


if __name__ == "__main__":
    node_graph()
    fusion_flow()
    tracking_flow()
    prediction_flow()
    state_machine()
