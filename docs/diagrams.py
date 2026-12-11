#!/usr/bin/env python3
"""Generate the SVG diagrams of the README: the ROS 2 node graph and the localisation data flow.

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

    def group(self, x, y, w, h, label, kind):
        _, stroke = PALETTE[kind]
        self.parts.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='12' fill='none' stroke='{stroke}' "
                          f"stroke-opacity='0.45' stroke-width='1.2'/>")
        self.text(x + 10, y + 18, label, 12, "bold", stroke)

    def arrow(self, pts, label="", lx=None, ly=None, anchor="middle"):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        self.parts.append(f"<path d='{d}' fill='none' stroke='{MUTED}' stroke-width='1.6' marker-end='url(#a)'/>")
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
    s = Svg(1180, 760)
    s.text(24, 34, "ROS 2 node graph", 22, "bold")
    s.text(24, 58, "Read left to right: sensors (1) become a clean scan and marker sightings (2), those place the robot on the "
           "map (3), and Nav2 drives the route (4) back to the robot.", 13, "normal", MUTED)

    # 1 robot / simulator
    s.group(20, 80, 200, 560, "1  Robot or Gazebo", "robot")
    s.box(36, 110, 168, 58, "robot", "LiDARs", "/<lidar>/points")
    s.box(36, 200, 168, 58, "robot", "Front camera", "/front_camera/image_raw")
    s.box(36, 290, 168, 58, "robot", "State estimator", "/odom, TF odom→base")
    s.box(36, 380, 168, 58, "robot", "robot_state_publisher", "TF base→sensors", ours=False)
    s.box(36, 560, 168, 58, "robot", "Locomotion", "Unitree controller / sim")

    # 2 perception
    s.group(250, 80, 220, 330, "2  Perception", "perc")
    s.box(266, 110, 188, 58, "perc", "cloud_self_filter", "drops body, floor, far")
    s.box(266, 200, 188, 58, "perc", "pointcloud_to_laserscan", "/scan", ours=False)
    s.box(266, 290, 188, 58, "perc", "aruco_detector", "/aruco/observations")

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
    s.box(880, 230, 260, 58, "nav", "Nav2 bt_navigator + planner", "SmacPlanner2D on the costmap", ours=False)
    s.box(880, 350, 260, 58, "nav", "Nav2 controller (MPPI, omni)", "local costmap: scan + cloud", ours=False)
    s.box(880, 470, 260, 58, "nav", "velocity_smoother", "/cmd_vel", ours=False)

    # edges: robot -> perception
    s.arrow([(204, 139), (266, 139)], "points", 235, 132)
    s.arrow([(204, 229), (240, 229), (240, 319), (266, 319)], "image", 208, 222, "start")
    s.arrow([(360, 168), (360, 200)])
    s.text(366, 188, "/points_filtered", 11, "normal", MUTED)
    # perception -> localisation
    s.arrow([(454, 229), (516, 229)], "/scan", 485, 222)
    s.arrow([(454, 229), (480, 229), (480, 139), (516, 139)])
    s.arrow([(454, 319), (744, 319), (744, 258)], "markers", 470, 312, "start")
    s.arrow([(454, 340), (595, 340)])
    # localisation internal
    s.arrow([(656, 229), (674, 229)])
    s.arrow([(586, 258), (586, 362), (595, 362)], "AMCL pose", 590, 300, "start")
    s.arrow([(780, 258), (780, 362), (755, 362)], "/landmarks", 786, 300, "start")
    s.arrow([(744, 168), (744, 182), (586, 182), (586, 200)])
    s.arrow([(204, 319), (230, 319), (230, 450), (675, 450), (675, 394)], "odom", 450, 444)
    # localisation -> navigation
    s.arrow([(755, 380), (840, 380), (840, 139), (880, 139)], "map→odom, /map, pose", 846, 190, "start")
    s.arrow([(1010, 168), (1010, 230)], "NavigateThroughPoses", 1016, 204, "start")
    s.arrow([(1010, 288), (1010, 350)], "path", 1016, 324, "start")
    s.arrow([(1010, 408), (1010, 470)], "cmd_vel", 1016, 444, "start")
    s.arrow([(1010, 528), (1010, 589), (204, 589)], "/cmd_vel  (vx, vy, wz)", 600, 582)
    s.arrow([(454, 128), (470, 128), (470, 72), (852, 72), (852, 368), (880, 368)], "/points_filtered (local costmap)", 660, 67)

    s.legend(24, 662, [("robot", "robot or simulator"), ("perc", "perception"), ("loc", "localisation"),
                       ("nav", "navigation")])
    s.legend(24, 690, [("thick", "written in this repo"), ("thin", "standard ROS 2 / Nav2 package"),
                       ("dashed", "mapping run only")], "Outline:")
    s.text(24, 738, "In mapping runs slam_toolbox publishes map→odom and pose_fusion is off; in navigation runs map_server "
           "serves the saved map and pose_fusion owns map→odom (AMCL's own TF is disabled).", 11, "normal", MUTED)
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


if __name__ == "__main__":
    node_graph()
    fusion_flow()
