#!/usr/bin/env python3
"""How a robot copes with people who do not step aside (scenario hall_people): contacts, distances and progress.

Everything comes from the true positions recorded by run_benchmark.py, not from what the robot believed.

    python3 tools/eval/crossing_eval.py <run stem> ...      # e.g. docs/results/raw/hall_people_C_1
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import yaml
from qnav_sim.avoidance import BODY_RADIUS, footprint_gap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ENCOUNTER = 1.5        # m: somebody came this close to the body of the robot
TIGHT = 0.3            # m: closer than this feels like a near miss
MOVING = 0.1           # m/s: below this the robot is standing and it is the person who walks into it
STEP = 0.05            # s between samples


def score(stem: str) -> dict:
    with open(stem + ".json") as f:
        robot = json.load(f)["robot"]
    with open(os.path.join(ROOT, "src", "qnav_description", "config", "robots.yaml")) as f:
        xs, ys = zip(*yaml.safe_load(f)[robot]["footprint"])
    box = (min(xs), max(xs), min(ys), max(ys))
    with open(stem + ".csv") as f:
        run = list(csv.DictReader(f))
    rt, rx, ry = (np.array([float(r[k]) for r in run]) for k in ("t", "truth_x", "truth_y"))
    yaw = np.unwrap([float(r["truth_yaw"]) for r in run])
    t = np.arange(rt[0], rt[-1], STEP)
    x, y, a = np.interp(t, rt, rx), np.interp(t, rt, ry), np.interp(t, rt, yaw)
    k = int(0.5 / STEP)                                # speed over half a second, so the sampling does not show
    speed = np.hypot(np.gradient(x, STEP), np.gradient(y, STEP))
    speed = np.convolve(speed, np.ones(k) / k, "same")
    people = defaultdict(list)
    with open(stem + "_people.csv") as f:
        for r in csv.DictReader(f):
            people[r["person"]].append((float(r["t"]), float(r["x"]), float(r["y"])))
    out = {"encounters": 0, "contacts": 0, "contacts_robot_standing": 0, "near_misses": 0}
    closest = []
    for rows in people.values():
        pt, px, py = np.array(rows).T
        gap = footprint_gap(np.interp(t, pt, px), np.interp(t, pt, py), x, y, a, box) - BODY_RADIUS
        near = np.concatenate([[False], gap < ENCOUNTER, [False]])
        starts, ends = np.flatnonzero(near[1:] & ~near[:-1]), np.flatnonzero(near[:-1] & ~near[1:])
        for i, j in zip(starts, ends):
            worst = float(gap[i:j].min())
            closest.append(max(worst, 0.0))
            out["encounters"] += 1
            out["near_misses"] += 0 <= worst < TIGHT
            if worst < 0:
                out["contacts"] += 1
                first = i + int(np.argmax(gap[i:j] < 0))
                out["contacts_robot_standing"] += bool(speed[first] < MOVING)
    out["median_closest_m"] = round(float(np.median(closest)), 2) if closest else float("nan")
    out["distance_m"] = round(float(np.hypot(np.diff(x), np.diff(y)).sum()), 1)
    out["duration_s"] = round(float(rt[-1] - rt[0]), 1)
    return out


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(os.path.basename(path), score(path))
