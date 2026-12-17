"""Detection + tracking + scan filtering as one pure step (no ROS).

One call per LiDAR scan: find what the known map does not explain (`scan_geometry.detect`), feed those clusters to
the ML-RANSAC tracker, then blank the beams of the clusters that belong to confirmed, moving tracks
(`scan_geometry.filter_scan`, which enforces the guards against a mislocalised robot). The ROS node only converts
messages around this class, so the whole chain is testable on synthetic scenes.

Two decisions worth knowing:
* When the "unexplained" guard trips (the robot is probably mislocalised, so the walls look like objects) the
  detections are not fed to the tracker: they would be garbage, shifted by the pose error. The tracks keep their last
  estimate and resume when the pose is good again (a confirmed track survives `max_coast` seconds without updates).
* The camera is optional. `see` adds what it recognised to the tracks (`vision.py`); without it nothing changes.
* The tracker raises on a decreasing time. A clock that restarts (simulation reset) resets the tracker; a scan with
  the same time as the previous one is passed through untouched instead of being counted as a second observation.
"""
import math
from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from qnav_tracking.ml_ransac import Detection as TrackerDetection
from qnav_tracking.ml_ransac import MLRansacTracker, Track, TrackerParams
from qnav_tracking.scan_geometry import (Detection, GridMap, ScanParams, detect, filter_scan,
                                         measurement_cov)
from qnav_tracking.vision import Camera, PersonClassifier, Seen, VisionParams


@dataclass
class PipelineParams:
    scan: ScanParams = field(default_factory=ScanParams)
    tracker: TrackerParams = field(default_factory=TrackerParams)
    filter_enabled: bool = True         # False: tracks are computed but no beam is ever removed
    filter_min_hits: int = 5            # a track must have at least this many detections to remove its beams
    filter_people: bool = True          # also remove people the camera has recognised while they stand still
    clear_scans: int = 5                # a track nobody sees ends after this many scans that find its place empty
    vision: VisionParams = field(default_factory=VisionParams)

    @classmethod
    def from_dict(cls, values: dict) -> "PipelineParams":
        """From a flat dict (the node's parameters); keys of other components are ignored."""
        names = {f.name for f in fields(TrackerParams)}
        extra = {}
        if "filter_enabled" in values:
            extra["filter_enabled"] = bool(values["filter_enabled"])
        if "filter_min_hits" in values:
            extra["filter_min_hits"] = int(values["filter_min_hits"])
        if "clear_scans" in values:
            extra["clear_scans"] = int(values["clear_scans"])
        if "filter_people" in values:
            extra["filter_people"] = bool(values["filter_people"])
        return cls(scan=ScanParams.from_dict(values), vision=VisionParams.from_dict(values),
                   tracker=TrackerParams(**{k: v for k, v in values.items() if k in names}), **extra)


@dataclass
class Result:
    tracks: List[Track]                         # live tracker objects: read-only
    assignment: List[Optional[int]]             # track id of each cluster (None when the tracker was skipped)
    ranges_out: np.ndarray                      # the scan with the beams of moving objects at +inf
    info: dict                                  # filter info + "event" (None | "duplicate" | "reset" | "tracker_skipped")
    extents: Dict[int, float] = field(default_factory=dict)   # id -> size of the last cluster associated with it
    detection: Optional[Detection] = None
    people: Set[int] = field(default_factory=set)             # ids of the tracks the camera has recognised as people


class TrackingPipeline:
    def __init__(self, params: Optional[PipelineParams] = None, grid: Optional[GridMap] = None):
        if grid is None:
            raise ValueError("a GridMap is required")
        self.params = params or PipelineParams()
        self.grid = grid
        self.tracker = MLRansacTracker(self.params.tracker)
        self._t: Optional[float] = None
        self._extent: Dict[int, float] = {}
        self._clear: Dict[int, int] = {}            # id -> scans in a row that found its place empty
        self.classifier = PersonClassifier(self.params.vision)
        self._last_assignment: List[Optional[int]] = []

    def reset(self) -> None:
        """Forget every track (new tracker, ids restart at 1)."""
        self.tracker = MLRansacTracker(self.params.tracker)
        self._t = None
        self._extent = {}
        self._clear = {}
        self.classifier.reset()

    def _drop_empty(self, t: float, ranges: np.ndarray, angle_min: float, angle_inc: float, pose) -> List[Track]:
        """End the tracks that go on from memory where nobody can be.

        A track without detections keeps moving in a straight line for a few seconds, which bridges a short occlusion.
        But if it has left the range of the LiDAR, or walked into a mapped wall, or the beams pass through the place where it should be and end farther
        away, the person is not there: keeping it would only show somebody who does not exist."""
        p = self.params
        valid = np.flatnonzero(np.isfinite(ranges) & (ranges > 0.0))
        angles = angle_min + valid * angle_inc + pose[2]
        kept, clear = [], {}
        for tr in self.tracker.tracks:
            if tr.last_update == t or not tr.confirmed:
                kept.append(tr)
                continue
            wall = float(self.grid.distance(tr.x[:2]))
            if not wall > 0.1:                          # inside a wall, or NaN: outside the map
                continue
            dx, dy = tr.x[0] - pose[0], tr.x[1] - pose[1]
            r = math.hypot(dx, dy)
            off = np.abs((angles - math.atan2(dy, dx) + math.pi) % (2 * math.pi) - math.pi)
            through = ranges[valid[off * r < 0.12]]     # beams that would hit the middle of a body
            if r > p.scan.max_range:
                continue
            if through.size and through.min() > r + 0.5:
                clear[tr.id] = self._clear.get(tr.id, 0) + 1
                if clear[tr.id] >= p.clear_scans:
                    continue
            elif through.size == 0:
                clear[tr.id] = self._clear.get(tr.id, 0)    # no beam that way: nothing learnt
            kept.append(tr)
        self._clear = clear
        self.tracker.tracks = kept
        return list(kept)

    def see(self, t: float, boxes: Sequence[Sequence[float]], camera: Camera) -> List[Optional[int]]:
        """The people of one camera image taken at time t: boxes (x, y, width, height) in pixels.

        The image is older than the last scan (the detector takes a while), so every track is moved back to t first.
        Returns the track id of each box, None for a person the LiDAR is not following."""
        seen = []
        for tr in self.tracker.tracks:
            if not tr.confirmed:
                continue
            dt = t - tr.t_state
            seen.append(Seen(tr.id, float(tr.x[0] + dt * tr.x[2]), float(tr.x[1] + dt * tr.x[3]),
                             float(np.linalg.eigvalsh(tr.P[:2, :2])[-1]), max(tr.t_state - tr.last_update, 0.0),
                             self._extent.get(tr.id, 0.5)))
        return self.classifier.update(seen, boxes, camera)

    def process(self, t: float, scan_arrays: Tuple[Sequence[float], float, float], pose: Tuple[float, float, float]
                ) -> Result:
        """`scan_arrays` = (ranges, angle_min, angle_increment); `pose` = (x, y, yaw) of the scan frame in the map."""
        ranges, angle_min, angle_inc = scan_arrays
        ranges = np.asarray(ranges, dtype=np.float64)
        p = self.params
        event = None
        if self._t is not None and t == self._t:
            info = {"guard": None, "removed_beams": 0, "unexplained_fraction": 0.0, "event": "duplicate"}
            return Result(list(self.tracker.tracks), [], ranges.copy(), info, dict(self._extent),
                          people=set(self.classifier.people))
        if self._t is not None and t < self._t:
            self.reset()
            event = "reset"

        det = detect(ranges, angle_min, angle_inc, pose, self.grid, p.scan)
        # A probably wrong pose: no tracking either. Unlike the filter's guard this one does not count people close by,
        # because losing them at that very moment is the worst that can happen to whoever plans around them.
        trusted = det.lost_fraction <= p.scan.max_unexplained_fraction
        if trusted:
            dets = [TrackerDetection(c.centroid, measurement_cov(c.range, c.bearing, pose[2], p.scan))
                    for c in det.clusters]
            tracks, assignment = self.tracker.step(t, dets)
            self._t = t
            tracks = self._drop_empty(t, ranges, angle_min, angle_inc, pose)
            for c, tid in zip(det.clusters, assignment):
                self._extent[tid] = c.extent
            live = {tr.id for tr in tracks}
            self._extent = {k: v for k, v in self._extent.items() if k in live}
        else:
            event = event or "tracker_skipped"
            tracks = list(self.tracker.tracks)
            assignment = [None] * len(det.clusters)
            if self._t is None:
                self._t = t

        by_id = {tr.id: tr for tr in tracks}
        self.classifier.keep(by_id)
        people = self.classifier.people
        removable = []
        if p.filter_enabled:
            for i, tid in enumerate(assignment):
                tr = by_id.get(tid) if tid is not None else None
                wanted = tr is not None and (tr.moving or (p.filter_people and tr.id in people))
                if wanted and tr.confirmed and tr.hits >= p.filter_min_hits:
                    removable.append(i)
        out, info = filter_scan(ranges, det, removable, p.scan)
        info["event"] = event
        return Result(tracks, assignment, out, info, dict(self._extent), det, set(people))
