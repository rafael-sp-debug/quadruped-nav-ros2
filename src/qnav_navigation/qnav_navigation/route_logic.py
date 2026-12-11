"""Pure route logic (no ROS imports): parsing, validation, leg splitting and progress bookkeeping.

Kept separate from the node so the rules that decide what the robot does after a failure can be
unit-tested without a running Nav2.

Routes file format::

    frame: map
    routes:
      patrol:
        loop: true
        waypoints:
          - {name: door, x: 1.0, y: 2.0, yaw: 0.0}
          - {name: desk, x: 1.0, y: 4.0, yaw: 1.57, end_leg: true}

``end_leg: true`` closes the current Nav2 goal at that waypoint. Use it where the route turns back on
itself (enter a room, come out the same door): a single goal whose path overlaps itself confuses
path-following controllers, which cannot tell the outgoing branch from the returning one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import yaml

MAX_LEG = 5          # waypoints per NavigateThroughPoses goal: short legs keep replanning cheap and
                     # make a failure cost at most five waypoints of progress knowledge


class RouteError(ValueError):
    """The routes file is malformed."""


@dataclass(frozen=True)
class Waypoint:
    name: str
    x: float
    y: float
    yaw: float = 0.0
    end_leg: bool = False       # always finish the Nav2 goal here (the route reverses after this waypoint)


@dataclass(frozen=True)
class Route:
    name: str
    loop: bool
    waypoints: tuple


def _number(value, what: str) -> float:
    # bool is an int subclass: "x: true" in a YAML file is a typo, not a coordinate
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RouteError(f"{what} must be a finite number, got {value!r}")
    return float(value)


def _flag(value, what: str) -> bool:
    if not isinstance(value, bool):
        raise RouteError(f"{what} must be true or false, got {value!r}")
    return value


def parse_routes(data) -> tuple[str, dict]:
    """Validate the loaded YAML; return (frame, {name: Route}). Raises RouteError with a precise message."""
    if not isinstance(data, dict) or not isinstance(data.get("routes"), dict) or not data["routes"]:
        raise RouteError("routes file needs a non-empty 'routes' mapping")
    frame = data.get("frame", "map")
    if not isinstance(frame, str) or not frame:
        raise RouteError("'frame' must be a non-empty string")
    routes = {}
    for rname, body in data["routes"].items():
        where = f"route '{rname}'"
        if not isinstance(body, dict):
            raise RouteError(f"{where} must be a mapping")
        wps = body.get("waypoints")
        if not isinstance(wps, list) or not wps:
            raise RouteError(f"{where} needs a non-empty 'waypoints' list")
        loop = body.get("loop", False)
        if not isinstance(loop, bool):
            raise RouteError(f"{where}: 'loop' must be true or false")
        parsed, seen = [], set()
        for i, wp in enumerate(wps):
            if not isinstance(wp, dict):
                raise RouteError(f"{where} waypoint {i} must be a mapping")
            for key in ("x", "y"):
                if key not in wp:
                    raise RouteError(f"{where} waypoint {i} is missing '{key}'")
            name = str(wp.get("name", f"wp{i}"))
            if name in seen:
                raise RouteError(f"{where}: duplicate waypoint name '{name}'")
            seen.add(name)
            parsed.append(Waypoint(name, _number(wp["x"], f"{where} waypoint {i} x"),
                                   _number(wp["y"], f"{where} waypoint {i} y"),
                                   _number(wp.get("yaw", 0.0), f"{where} waypoint {i} yaw"),
                                   _flag(wp.get("end_leg", False), f"{where} waypoint {i} end_leg")))
        routes[str(rname)] = Route(str(rname), loop, tuple(parsed))
    return frame, routes


def load_routes(path: str) -> tuple[str, dict]:
    with open(path) as f:
        return parse_routes(yaml.safe_load(f))


def split_legs(start: int, total: int, max_leg: int = MAX_LEG) -> tuple[int, int]:
    """Half-open index range [start, end) of the next leg of at most max_leg waypoints."""
    if not 0 <= start < total:
        raise ValueError(f"start {start} outside 0..{total - 1}")
    return start, min(start + max_leg, total)


def next_leg(waypoints, start: int, max_leg: int = MAX_LEG) -> tuple[int, int]:
    """Like split_legs, but also ends the leg right after a waypoint flagged end_leg."""
    start, end = split_legs(start, len(waypoints), max_leg)
    for i in range(start, end):
        if waypoints[i].end_leg:
            return start, i + 1
    return start, end


def all_legs(total: int, max_leg: int = MAX_LEG) -> list:
    out, s = [], 0
    while s < total:
        out.append(split_legs(s, total, max_leg))
        s = out[-1][1]
    return out


@dataclass
class RouteProgress:
    """Where the robot is in a route and what to do after each leg result.

    `next_index` is the first waypoint not yet reached or skipped. A failed leg is retried once from
    there (the planner often fails transiently while a person walks by); a second failure on the same
    waypoint skips it and records the failure.
    """
    route: Route
    loop: bool
    max_leg: int = MAX_LEG
    next_index: int = 0
    laps: int = 0
    state: str = "running"      # running | done | done_with_failures | cancelled
    failures: list = field(default_factory=list)       # [{"index", "name", "lap"}]
    retries: int = 0
    _attempts: int = 0
    _leg_end: int = 0
    _lap_reached: int = 0       # waypoints reached (not skipped) in the current lap

    def __post_init__(self):
        self._leg_end = self.next_index

    @property
    def total(self) -> int:
        return len(self.route.waypoints)

    @property
    def finished(self) -> bool:
        return self.state != "running"

    def current_leg(self) -> tuple[int, int]:
        """Indices [start, end) to send next; remembers the end for feedback bookkeeping."""
        if self.finished:
            raise RuntimeError("route already finished")
        start, end = next_leg(self.route.waypoints, self.next_index, self.max_leg)
        self._leg_end = end
        return start, end

    def on_feedback(self, poses_remaining: int) -> None:
        """Nav2 reports how many poses of the current leg are still ahead: advance next_index."""
        reached_to = self._leg_end - max(0, poses_remaining)
        if reached_to > self.next_index:
            self._lap_reached += reached_to - self.next_index
            self.next_index = min(reached_to, self.total)
            self._attempts = 0

    def on_leg_succeeded(self) -> None:
        self._lap_reached += max(0, self._leg_end - self.next_index)
        self.next_index = self._leg_end
        self._attempts = 0
        self._advance_if_lap_done()

    def on_leg_failed(self) -> str:
        """Returns 'retry' (send current_leg() again) or 'skip' (waypoint skipped, then continue/finish)."""
        self._attempts += 1
        if self._attempts <= 1:
            self.retries += 1
            return "retry"
        wp = self.route.waypoints[self.next_index]
        self.failures.append({"index": self.next_index, "name": wp.name, "lap": self.laps})
        self.next_index += 1
        self._attempts = 0
        self._advance_if_lap_done()
        return "skip"

    def cancel(self) -> None:
        self.state = "cancelled"

    def _advance_if_lap_done(self) -> None:
        if self.next_index < self.total:
            return
        if not self.loop:
            self.state = "done_with_failures" if self.failures else "done"
            return
        if self._lap_reached == 0:
            # a whole lap without reaching anything: looping would spin forever on a broken setup
            self.state = "done_with_failures"
            return
        self.laps += 1
        self.next_index = 0
        self._lap_reached = 0

    def status(self) -> dict:
        idx = min(self.next_index, self.total - 1)
        return {"route": self.route.name, "state": self.state, "waypoint": idx,
                "waypoint_name": self.route.waypoints[idx].name, "total": self.total,
                "lap": self.laps, "loop": self.loop, "retries": self.retries,
                "failures": list(self.failures)}


def yaw_to_quaternion(yaw: float) -> tuple[float, float, float, float]:
    """(x, y, z, w) for a rotation about +z."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)
