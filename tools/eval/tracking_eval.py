"""Score the moving-object tracker against the simulator's pedestrians (no ROS).

A pedestrian counts only while the robot could have seen it: within VISIBLE_M of the robot's true pose and with a free
line of sight on the floor plan. Confirmed tracks are compared with the true position at the track's own timestamp.
The same is done with only the tracks that the camera recognised as people, to see what the camera adds.
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src", "qnav_tracking"))
from qnav_tracking.metrics import Frame, evaluate, interpolate_truth  # noqa: E402
from qnav_tracking.scan_geometry import GridMap  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "src", "qnav_sim"))
from qnav_sim.avoidance import BODY_RADIUS, footprint_gap  # noqa: E402

VISIBLE_M = 8.0
MATCH_M = 0.5
CAMERA_HALF_FOV, CAMERA_NEAR, CAMERA_FAR = np.radians(45), 1.2, 7.0     # where the camera is expected to recognise people


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def score(stem: str, world: str, run: dict) -> dict:
    """Metrics of one run. `stem`: path of the run without extension; `run`: its loaded main CSV (columns)."""
    people = defaultdict(lambda: ([], []))
    for r in read(stem + "_people.csv"):
        ts, xy = people[int(r["person"])]
        t = float(r["t"])
        if not ts or t > ts[-1]:
            ts.append(t)
            xy.append((float(r["x"]), float(r["y"])))
    tracks, recognised = defaultdict(dict), defaultdict(set)
    for r in read(stem + "_tracks.csv"):
        frame = tracks[float(r["stamp"])]                  # rows of unconfirmed tracks still mark a processed scan
        if r["confirmed"] == "True":
            frame[int(r["id"])] = (float(r["x"]), float(r["y"]))
            if r.get("person") == "True":
                recognised[float(r["stamp"])].add(int(r["id"]))
    grid = GridMap.from_yaml(os.path.join(ROOT, "src", "qnav_sim", "maps", f"{world}_plan.yaml"))
    t, rx, ry = run["t"], run["truth_x"], run["truth_y"]
    # every scan counts, also those where the tracker had nothing to report: score on a fixed clock
    stamps = np.array(sorted(tracks))
    times = np.arange(max(t[0], stamps[0]), min(t[-1], stamps[-1]), 0.1)
    frames, people_frames = [], []
    in_front = labelled = 0
    yaw = np.unwrap(run["truth_yaw"])
    nearest = [int(np.argmin(np.abs(stamps - q))) for q in times]
    stamped = [stamps[k] if abs(stamps[k] - q) <= 0.1 else q for k, q in zip(nearest, times)]
    for q, s, k, truth in zip(times, stamped, nearest, interpolate_truth(stamped, people)):
        robot = (float(np.interp(s, t, rx)), float(np.interp(s, t, ry)))
        visible = {g for g, p in truth.items()
                   if np.hypot(p[0] - robot[0], p[1] - robot[1]) <= VISIBLE_M and grid.line_of_sight(robot, p)}
        now = tracks[stamps[k]] if abs(stamps[k] - q) <= 0.1 else {}
        known = recognised[stamps[k]]
        frames.append(Frame(float(q), truth, visible, now))
        people_frames.append(Frame(float(q), truth, visible, {i: p for i, p in now.items() if i in known}))
        heading = float(np.interp(s, t, yaw))
        for g in visible:
            dx, dy = truth[g][0] - robot[0], truth[g][1] - robot[1]
            turn = np.arctan2(dy, dx) - heading
            if abs(np.arctan2(np.sin(turn), np.cos(turn))) > CAMERA_HALF_FOV or not CAMERA_NEAR < np.hypot(dx, dy) < CAMERA_FAR:
                continue
            near = [i for i, p in now.items() if np.hypot(p[0] - truth[g][0], p[1] - truth[g][1]) <= MATCH_M]
            if near:
                in_front += 1
                labelled += any(i in known for i in near)
    out = evaluate(frames, MATCH_M)
    people = evaluate(people_frames, MATCH_M)
    out.update(person_precision=people["precision"], person_false_positives=people["false_positives"],
               person_recall=people["recall"], recognised_in_front=labelled / in_front if in_front else float("nan"))
    return out


def people_gap(stem: str, robot: str, run: dict) -> tuple[int, float]:
    """(contacts, smallest gap in m) between the robot's footprint and the people, from their true positions.

    A contact is a stretch of time in which the footprint and a person's body circle overlap."""
    with open(os.path.join(ROOT, "src", "qnav_description", "config", "robots.yaml")) as f:
        xs, ys = zip(*yaml.safe_load(f)[robot]["footprint"])
    box = (min(xs), max(xs), min(ys), max(ys))
    rows = defaultdict(list)
    for r in read(stem + "_people.csv"):
        rows[r["person"]].append((float(r["t"]), float(r["x"]), float(r["y"])))
    contacts, smallest = 0, float("inf")
    for p in rows.values():
        t, x, y = np.array(p).T
        rx, ry, yaw = (np.interp(t, run["t"], v) for v in (run["truth_x"], run["truth_y"], np.unwrap(run["truth_yaw"])))
        gap = footprint_gap(x, y, rx, ry, yaw, box) - BODY_RADIUS
        smallest = min(smallest, float(gap.min()))
        touching = gap < 0
        contacts += int(touching[0]) + int(np.sum(touching[1:] & ~touching[:-1]))
    return contacts, smallest
