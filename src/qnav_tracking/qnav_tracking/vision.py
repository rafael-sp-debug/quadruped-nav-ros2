"""Join the people seen by the camera with the objects followed by the LiDAR (no ROS).

The two sensors answer different questions. The LiDAR measures where an object is and how it moves, all around the
robot, but a person and a box look alike to it. The camera recognises a person, only in front of the robot, and measures
distance poorly. So the LiDAR tracks keep the position, and every image adds evidence to one number per track: the log
odds of being a person.

* A box and a track agree when the direction of the box matches the track, and the distance does too. The distance of a
  box comes from where the feet touch the floor or, if the feet are outside the image, from the height of a person.
* A matched track gains evidence. A track that the camera should have seen, but has no box, loses some, less than it
  gains because a detector that misses a person tends to miss them again in the next image.
* Nothing is learnt from a track outside the image, too close, too far, or hidden behind another one: it keeps what is
  already known, which is how somebody recognised in front is still a person once they are behind the robot.

The boxes never move a track nor create one.
"""
import math
from dataclasses import dataclass, fields
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np


@dataclass
class VisionParams:
    camera_bearing_sigma: float = 2.5     # degrees; direction of a box against the true direction of the person
    camera_range_sigma: float = 0.20      # fraction of the distance; error of the distance obtained from a box
    camera_gate: float = 9.21             # chi-square gate (2 dof, 99 %)
    person_height: float = 1.70           # m, used when the feet are outside the image
    evidence_hit: float = 2.0             # log odds gained with a box
    evidence_miss: float = 0.7            # log odds lost without one
    evidence_max: float = 5.0             # limit, so that a wrong belief can still be corrected
    person_on: float = 3.0                # log odds from which a track is a person: two images, one is not enough
    person_off: float = 0.0               # and below which it stops being one
    min_view_range: float = 1.2           # m; closer than this only legs are in the image: no box proves nothing
    max_view_range: float = 7.0           # m; farther than this the detector starts to miss people
    max_unseen: float = 0.3               # s; a track the LiDAR has not seen for longer may be hidden: no box is normal

    @classmethod
    def from_dict(cls, values: dict) -> "VisionParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in names})


@dataclass
class Camera:
    """Intrinsics of the image and pose of the optical frame (x right, y down, z forward) in the map."""
    k: np.ndarray                         # 3x3
    d: np.ndarray                         # distortion, may be empty
    width: int
    height: int
    rotation: np.ndarray                  # 3x3, optical frame -> map
    position: np.ndarray                  # (3,), map

    def rays(self, pixels) -> np.ndarray:
        """Directions in the map frame (N, 3) of pixels (N, 2), with the lens distortion removed."""
        px = np.asarray(pixels, float).reshape(-1, 1, 2)
        xy = cv2.undistortPoints(px, self.k, self.d if len(self.d) else None).reshape(-1, 2)
        return np.hstack([xy, np.ones((len(xy), 1))]) @ self.rotation.T

    def project(self, point) -> Optional[Tuple[float, float]]:
        """Pixel of a map point, or None if it is behind the camera."""
        p = self.rotation.T @ (np.asarray(point, float) - self.position)
        if p[2] < 0.05:
            return None
        uv, _ = cv2.projectPoints(p.reshape(1, 1, 3), np.zeros(3), np.zeros(3), self.k, self.d if len(self.d) else None)
        return float(uv[0, 0, 0]), float(uv[0, 0, 1])


@dataclass
class Sighting:
    """A box turned into a direction on the floor plan and, when it can be told, a distance."""
    bearing: float                        # rad, map frame, from the camera
    half_width: float                     # rad
    range: Optional[float]                # m on the floor


EDGE = 3.0                                # px; a box that ends this close to the border of the image is cut by it


def sighting(box: Sequence[float], cam: Camera, params: VisionParams) -> Sighting:
    """`box` = x, y, width, height in pixels."""
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    left, right, centre, top, bottom = cam.rays([(x, cy), (x + w, cy), (cx, cy), (cx, y), (cx, y + h)])
    bearing = math.atan2(centre[1], centre[0])
    half = abs(wrap(math.atan2(left[1], left[0]) - math.atan2(right[1], right[0]))) / 2
    feet_visible, head_visible = y + h < cam.height - EDGE, y > EDGE
    slope = {name: ray[2] / math.hypot(ray[0], ray[1]) for name, ray in (("top", top), ("bottom", bottom))}
    distance = None
    if feet_visible and slope["bottom"] < -1e-3:
        distance = -cam.position[2] / slope["bottom"]
    elif head_visible and slope["top"] > 1e-3:
        distance = (params.person_height - cam.position[2]) / slope["top"]
    return Sighting(bearing, half, distance if distance is not None and distance > 0.0 else None)


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class Seen:
    """A LiDAR track at the time of the image."""
    id: int
    x: float
    y: float
    position_var: float                   # m^2, largest variance of the position
    unseen: float                         # s since the LiDAR last saw it
    extent: float = 0.5                   # m


class PersonClassifier:
    def __init__(self, params: Optional[VisionParams] = None):
        self.params = params or VisionParams()
        self.log_odds: Dict[int, float] = {}
        self.people: Set[int] = set()

    def reset(self) -> None:
        self.log_odds, self.people = {}, set()

    def keep(self, ids) -> None:
        """Forget every track that no longer exists."""
        ids = set(ids)
        self.log_odds = {k: v for k, v in self.log_odds.items() if k in ids}
        self.people &= ids

    def probability(self, track_id: int) -> float:
        return 1.0 / (1.0 + math.exp(-self.log_odds.get(track_id, 0.0)))

    def update(self, tracks: Sequence[Seen], boxes: Sequence[Sequence[float]], cam: Camera) -> List[Optional[int]]:
        """One image. Returns the id of the track each box belongs to (None: a person the LiDAR is not following)."""
        p = self.params
        polar = []
        for tr in tracks:
            dx, dy = tr.x - cam.position[0], tr.y - cam.position[1]
            polar.append((max(math.hypot(dx, dy), 0.1), math.atan2(dy, dx)))
        sights = [sighting(b, cam, p) for b in boxes]
        pairs = []
        for i, s in enumerate(sights):
            for j, (tr, (r, bearing)) in enumerate(zip(tracks, polar)):
                var = math.radians(p.camera_bearing_sigma) ** 2 + tr.position_var / r ** 2 + (s.half_width / 3) ** 2
                cost = wrap(s.bearing - bearing) ** 2 / var
                if s.range is not None:
                    cost += (s.range - r) ** 2 / ((p.camera_range_sigma * r) ** 2 + tr.position_var)
                if cost < p.camera_gate:
                    pairs.append((cost, i, j))
        owner: List[Optional[int]] = [None] * len(boxes)
        matched = set()
        for _, i, j in sorted(pairs):                  # best agreement first, one box per track
            if owner[i] is None and j not in matched:
                owner[i] = tracks[j].id
                matched.add(j)
        for j, tr in enumerate(tracks):
            if j in matched:
                self._add(tr.id, p.evidence_hit)
            elif self._should_be_seen(j, tracks, polar, cam):
                self._add(tr.id, -p.evidence_miss)
        return owner

    def _add(self, tid: int, evidence: float) -> None:
        p = self.params
        v = min(max(self.log_odds.get(tid, 0.0) + evidence, -p.evidence_max), p.evidence_max)
        self.log_odds[tid] = v
        if v >= p.person_on:
            self.people.add(tid)
        elif v < p.person_off:
            self.people.discard(tid)

    def _should_be_seen(self, j: int, tracks: Sequence[Seen], polar, cam: Camera) -> bool:
        """True if a person standing at this track would be in the image, whole in width and with nobody in front."""
        p, tr = self.params, tracks[j]
        r, bearing = polar[j]
        if not p.min_view_range <= r <= p.max_view_range or tr.unseen > p.max_unseen:
            return False
        side = np.array([-math.sin(bearing), math.cos(bearing)]) * 0.3
        for s in (-1, 1):
            uv = cam.project((tr.x + s * side[0], tr.y + s * side[1], cam.position[2]))
            if uv is None or not 0 <= uv[0] < cam.width:
                return False
        for k, (r2, b2) in enumerate(polar):
            if k != j and r2 < r and abs(wrap(b2 - bearing)) < math.atan2(max(tracks[k].extent, 0.5) / 2 + 0.2, r2):
                return False
        return True
