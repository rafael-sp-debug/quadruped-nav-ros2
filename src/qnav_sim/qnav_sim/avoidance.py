"""How a simulated pedestrian avoids the robot, the walls and other people. ROS-free.

Every control step the person tries a fan of walking velocities, predicts two seconds ahead for each one (the robot and
the other people keep their current velocity) and takes the one closest to where they want to go among those that
leave enough room. When nothing leaves room they stand still or step back. A person who cannot get through for a
few seconds, for example at a doorway the robot is using, returns to the previous waypoint and tries again.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

from qnav_sim.people import MAX_YAW_RATE, TURN_GAIN, WAYPOINT_TOL, Person, ScriptFollower, _wrap

BODY_RADIUS = 0.25             # m, shoulders included (the same circle the RViz marker draws)
HORIZON, STEPS = 2.0, 10       # s, samples
MIN_GAP_ROBOT = 0.15           # m between the body circle and the robot's footprint
MIN_GAP_PERSON = 0.10          # m between two body circles
MIN_GAP_WALL = 0.08            # m between the body circle and a wall
SWEEP_GAP = 0.05               # m to the circle the robot covers if it turns on the spot
COMFORT_GAP = 0.40             # m, less room than this to the robot or a person is accepted but costs something
STRAY = 1.5                    # m beside the leg before walking further away costs a lot: enough to use the far lane
BLOCKED_AFTER = 4.0            # s without progress before turning back
PROGRESS = 0.4                 # m walked that counts as progress
MAX_ACCEL = 3.0                # m/s^2
HEADINGS = 24                  # directions in the fan


class WallMap:
    """Distance from any point to the nearest wall or furniture of a map_server floor plan."""

    def __init__(self, dist: np.ndarray, origin: Tuple[float, float], resolution: float):
        self.dist, self.origin, self.res = dist, origin, resolution

    @classmethod
    def from_yaml(cls, path: str) -> "WallMap":
        with open(path) as f:
            meta = yaml.safe_load(f)
        image = os.path.join(os.path.dirname(path), meta["image"])
        img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"{path}: cannot read image {image}")
        free = (img > 127).astype(np.uint8)
        res = float(meta["resolution"])
        # centre-to-centre distance, minus half a cell to measure up to the edge of the occupied one
        dist = np.maximum(cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res - res / 2, 0.0)
        return cls(dist[::-1], (float(meta["origin"][0]), float(meta["origin"][1])), res)

    def clearance(self, x, y) -> np.ndarray:
        col = np.floor((np.asarray(x) - self.origin[0]) / self.res).astype(int)
        row = np.floor((np.asarray(y) - self.origin[1]) / self.res).astype(int)
        h, w = self.dist.shape
        inside = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        return np.where(inside, self.dist[np.clip(row, 0, h - 1), np.clip(col, 0, w - 1)], 0.0)


@dataclass
class Robot:
    """True robot state: pose in the map frame, velocity in its own frame, footprint (x_min, x_max, y_min, y_max)."""
    x: float
    y: float
    yaw: float
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    box: Tuple[float, float, float, float] = (-0.49, 0.39, -0.23, 0.23)


def footprint_gap(px, py, x, y, yaw, box) -> np.ndarray:
    """Distance from points to a rectangle placed at (x, y, yaw); 0 inside."""
    dx, dy = px - x, py - y
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = c * dx + s * dy, -s * dx + c * dy
    return np.hypot(np.maximum(np.maximum(box[0] - u, u - box[1]), 0.0),
                    np.maximum(np.maximum(box[2] - v, v - box[3]), 0.0))


class Walker:
    """One pedestrian: the script says where to go, this class says how to get there without touching anything."""

    def __init__(self, person: Person, walls: Optional[WallMap] = None, patience: float = BLOCKED_AFTER):
        self.person, self.walls, self.patience = person, walls, patience
        self.follower = ScriptFollower(person)
        self.velocity = (0.0, 0.0)                 # last command, map frame
        self._t: Optional[float] = None
        self._mark: Optional[Tuple[float, float, float]] = None   # time and place of the last progress
        self._times = np.linspace(HORIZON / STEPS, HORIZON, STEPS)

    def step(self, t: float, x: float, y: float, yaw: float, robot: Optional[Robot] = None,
             others: Sequence[Tuple[float, float, float, float]] = ()) -> Tuple[float, float, float]:
        """(vx, vy, wz) in the body frame. ``others``: (x, y, vx, vy) of the other people, map frame."""
        if not self.person.yields:
            robot = None
        want = np.array(self.follower.goal_velocity(t, x, y))
        walking = float(np.hypot(*want)) > 0.0
        if not walking:                            # waiting: step aside if needed, then come back to the same spot
            home = np.array(self.person.waypoints[-1 if self.follower.done else 0]) - (x, y)
            want = home if np.hypot(*home) > WAYPOINT_TOL else np.zeros(2)
        if not walking or self._mark is None or math.hypot(x - self._mark[1], y - self._mark[2]) > PROGRESS:
            self._mark = (t, x, y)
        elif t - self._mark[0] > self.patience:
            self.follower.turn_back()
            self._mark = (t, x, y)
            want = np.array(self.follower.goal_velocity(t, x, y))
        v = self._choose(want, x, y, robot, others)
        dt = min(0.2, t - self._t) if self._t is not None else 0.05
        self._t = t
        change = v - self.velocity
        size, limit = float(np.hypot(*change)), MAX_ACCEL * max(dt, 0.0)
        if size > limit:
            v = self.velocity + change * (limit / size)
        self.velocity = (float(v[0]), float(v[1]))
        speed = math.hypot(*self.velocity)
        face = v if speed > 0.2 else want          # look where you walk; standing, look where you want to go
        wz = 0.0
        if np.hypot(*face) > 1e-6:
            wz = TURN_GAIN * _wrap(math.atan2(face[1], face[0]) - yaw)
            wz = max(-MAX_YAW_RATE, min(MAX_YAW_RATE, wz))
        c, s = math.cos(yaw), math.sin(yaw)
        return c * v[0] + s * v[1], -s * v[0] + c * v[1], wz

    def _choose(self, want: np.ndarray, x: float, y: float, robot, others) -> np.ndarray:
        top = self.person.speed
        ahead = math.atan2(want[1], want[0]) if np.hypot(*want) > 0 else 0.0
        turn = np.arange(HEADINGS) * 2 * math.pi / HEADINGS
        fan = [np.zeros((1, 2)), want[None, :]]
        for share in (0.35, 0.7, 1.0):
            fan.append(share * top * np.stack([np.cos(ahead + turn), np.sin(ahead + turn)], 1))
        v = np.concatenate(fan)
        tt = self._times
        px, py = x + v[:, :1] * tt, y + v[:, 1:] * tt                      # candidates x time
        cost = np.hypot(*(v - want).T) + 0.2 * np.hypot(*(v - self.velocity).T)
        # everybody prefers to pass on the right, so two people do not sidestep into each other
        cost += 0.05 * (want[0] * v[:, 1] - want[1] * v[:, 0] > 1e-6)
        urgency = 1.0 - 0.7 * tt / HORIZON                                 # a conflict now is worse than a later one

        def add(gap, hard, comfort):
            nonlocal cost
            short = np.maximum(hard - gap, 0.0)
            cost = cost + ((short > 0) * (3.0 + 60.0 * short) * urgency).max(1)
            cost = cost + ((short > 0) * (3.0 + 60.0 * short)).mean(1)     # already too close: the sooner out the better
            cost = cost + 1.5 * (np.maximum(comfort - gap, 0.0) * urgency).max(1)

        b = np.array(self.person.waypoints[-1 if self.follower.done else self.follower.index])
        a = b if self.follower.start is None or self.follower.done else np.array(self.follower.start)
        leg = b - a
        along = np.clip(((px - a[0]) * leg[0] + (py - a[1]) * leg[1]) / max(float(leg @ leg), 1e-6), 0.0, 1.0)
        off = np.hypot(px - a[0] - along * leg[0], py - a[1] - along * leg[1])
        cost = cost + 6.0 * np.maximum(off - STRAY, 0.0).max(1)
        if self.walls is not None:                 # never step where a wall separates you from your own way
            x1, y1 = px[:, STEPS // 2], py[:, STEPS // 2]
            x2, y2 = a[0] + along[:, STEPS // 2] * leg[0], a[1] + along[:, STEPS // 2] * leg[1]
            share = np.linspace(0.0, 1.0, 12)[:, None]
            blocked = (self.walls.clearance(x1 + share * (x2 - x1), y1 + share * (y2 - y1)) < 0.05).any(0)
            cost = cost + 2.5 * blocked             # less than touching the robot: fleeing from it comes first
        if self.walls is not None:
            # walls do not move and a person stops within a step: looking one second ahead is enough
            near = np.where(tt <= 1.0, self.walls.clearance(px, py), np.inf)
            add(near - BODY_RADIUS, MIN_GAP_WALL, MIN_GAP_WALL)
        if robot is not None:
            yaw = robot.yaw + robot.wz * tt
            c, s = np.cos(yaw), np.sin(yaw)
            dt = np.diff(tt, prepend=0.0)
            rx = robot.x + np.cumsum((c * robot.vx - s * robot.vy) * dt)
            ry = robot.y + np.cumsum((s * robot.vx + c * robot.vy) * dt)
            add(footprint_gap(px, py, rx, ry, yaw, robot.box) - BODY_RADIUS, MIN_GAP_ROBOT, COMFORT_GAP)
            # it may turn on the spot at any moment: stay out of the circle its corners sweep when there is room
            sweep = math.hypot(max(-robot.box[0], robot.box[1]), max(-robot.box[2], robot.box[3]))
            inside = sweep + BODY_RADIUS + SWEEP_GAP - np.hypot(px - rx, py - ry)
            cost = cost + 8.0 * (np.maximum(inside, 0.0) * urgency).max(1)
        for ox, oy, ovx, ovy in others:
            add(np.hypot(px - ox - ovx * tt, py - oy - ovy * tt) - 2 * BODY_RADIUS, MIN_GAP_PERSON, COMFORT_GAP)
        return v[int(np.argmin(cost))]
