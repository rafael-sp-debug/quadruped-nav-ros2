"""Map-difference detection on a 2D LiDAR scan, and the scan filter that feeds localisation.

Why this exists: the map of the environment is known, so a moving object does not need a learned detector. Any scan
point that lies farther than a tolerance from every occupied map cell is something the map does not explain. Grouping
those points gives person/object-sized candidates for the tracker, and the beams of tracks that are confirmed moving
can be blanked (set to +inf, which AMCL ignores) before localisation sees the scan.

The dangerous failure is a mislocalised robot: then the *walls* look unexplained, and a naive filter would erase them.
Three guards prevent that (see `filter_scan` and `detect`): a scan with too many unexplained points is passed through
untouched, clusters bigger than a person are never candidates, and no more than a fixed fraction of beams is removed.

A small pose error is the subtler case: it shifts mapped walls and pillars by a few decimetres, and a far wall seen at
a grazing angle breaks into person-sized pieces. Such pieces can be *tracked* (they are candidates) but must not be
*removed*. `detect` therefore marks each cluster `removable` only if (a) it is farther from everything mapped than any
pose error within the configured margins could explain, and (b) it stands out in depth from the beams on both sides,
as an object in front of a background does and a continuous surface does not. When in doubt, a cluster is kept.

Pure numpy + OpenCV, no ROS: the node wraps it.
"""
import math
import os
from dataclasses import dataclass, field, fields
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml


# --------------------------------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------------------------------
@dataclass
class ScanParams:
    """Detection, measurement-noise and filter parameters (defaults = `config/tracking.yaml`).

    Distances in metres. `bearing_sigma` is in DEGREES so that it matches the YAML file one-to-one.
    """

    occupied_threshold: int = 65
    map_tolerance: float = 0.25
    max_range: float = 8.0
    cluster_gap: float = 0.30
    merge_distance: float = 0.45
    min_points: int = 3
    max_object_extent: float = 1.0
    range_sigma: float = 0.05
    bearing_sigma: float = 1.0
    centroid_sigma: float = 0.10
    max_unexplained_fraction: float = 0.25
    max_removed_fraction: float = 0.20
    pose_xy_margin: float = 0.20        # m; position error of the pose that the removal test tolerates
    pose_yaw_margin: float = 8.0        # degrees; yaw error tolerated (its effect grows with range: r * tan(margin))
    min_depth_jump: float = 0.30        # m; neighbouring beams must be at least this much farther than the cluster edge

    @classmethod
    def from_dict(cls, values: dict) -> "ScanParams":
        """Build from a flat dict (e.g. the node's parameter YAML); keys of other components are ignored."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in names})


# --------------------------------------------------------------------------------------------------------------
# Occupancy map
# --------------------------------------------------------------------------------------------------------------
class GridMap:
    """Occupancy grid with a precomputed distance-to-nearest-obstacle field.

    `occupied[row, col]` has row 0 at the minimum y (same layout as `nav_msgs/OccupancyGrid.data`).
    """

    def __init__(self, occupied: np.ndarray, resolution: float, origin_xy: Tuple[float, float]):
        occupied = np.asarray(occupied, dtype=bool)
        if occupied.ndim != 2 or occupied.size == 0:
            raise ValueError("occupied must be a non-empty 2D array")
        if resolution <= 0:
            raise ValueError("resolution must be positive")
        self.occupied = occupied
        self.resolution = float(resolution)
        self.origin = (float(origin_xy[0]), float(origin_xy[1]))
        self.height, self.width = occupied.shape
        # Distance transform computed once: queries are then a bilinear lookup. A map with no obstacle at all would
        # make every distance meaningless, so it is rejected instead of silently returning huge values.
        if not occupied.any():
            raise ValueError("map has no occupied cell")
        src = np.where(occupied, 0, 255).astype(np.uint8)
        self._dist = cv2.distanceTransform(src, cv2.DIST_L2, 5).astype(np.float64) * self.resolution

    # -- constructors -----------------------------------------------------------------------------------------
    @classmethod
    def from_occupancy_grid(cls, data, width, height, resolution, origin_xy, occupied_threshold=65) -> "GridMap":
        """From `nav_msgs/OccupancyGrid` fields. Unknown (-1) cells count as free: they never explain a point."""
        arr = np.asarray(data, dtype=np.int16)
        if arr.size != width * height:
            raise ValueError(f"data has {arr.size} cells, expected {width}x{height}={width * height}")
        return cls(arr.reshape(height, width) >= occupied_threshold, resolution, origin_xy)

    @classmethod
    def from_yaml(cls, path) -> "GridMap":
        """From a map_server YAML (+ its image). Honours `negate` and `occupied_thresh`; origin yaw must be 0."""
        with open(path) as f:
            meta = yaml.safe_load(f)
        for key in ("image", "resolution", "origin"):
            if key not in meta:
                raise ValueError(f"{path}: missing '{key}'")
        if abs(float(meta["origin"][2])) > 1e-9:
            raise ValueError(f"{path}: rotated map origin (yaw != 0) is not supported")
        image = meta["image"]
        if not os.path.isabs(image):
            image = os.path.join(os.path.dirname(os.path.abspath(path)), image)
        img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"cannot read map image {image}")
        p = img.astype(np.float64) / 255.0
        occ_prob = p if int(meta.get("negate", 0)) else 1.0 - p
        occupied = occ_prob > float(meta.get("occupied_thresh", 0.65))
        # Image row 0 is the top (maximum y); the grid wants row 0 at the minimum y.
        return cls(occupied[::-1], float(meta["resolution"]), (meta["origin"][0], meta["origin"][1]))

    # -- queries ----------------------------------------------------------------------------------------------
    def _cell_coords(self, xy: np.ndarray):
        """Continuous (col, row) in cell-centre coordinates, and whether the point is inside the map."""
        c = (xy[..., 0] - self.origin[0]) / self.resolution
        r = (xy[..., 1] - self.origin[1]) / self.resolution
        inside = (c >= 0) & (r >= 0) & (c < self.width) & (r < self.height)
        return c - 0.5, r - 0.5, inside

    def inside(self, xy) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64)
        return self._cell_coords(xy)[2]

    def distance(self, xy) -> np.ndarray:
        """Distance (m) from each point to the nearest occupied cell centre; NaN outside the map."""
        xy = np.asarray(xy, dtype=np.float64)
        c, r, inside = self._cell_coords(xy)
        c = np.clip(c, 0, self.width - 1)
        r = np.clip(r, 0, self.height - 1)
        c0 = np.minimum(np.floor(c).astype(int), max(self.width - 2, 0))
        r0 = np.minimum(np.floor(r).astype(int), max(self.height - 2, 0))
        c1 = np.minimum(c0 + 1, self.width - 1)
        r1 = np.minimum(r0 + 1, self.height - 1)
        fc, fr = c - c0, r - r0
        d = self._dist
        out = (d[r0, c0] * (1 - fc) * (1 - fr) + d[r0, c1] * fc * (1 - fr)
               + d[r1, c0] * (1 - fc) * fr + d[r1, c1] * fc * fr)
        return np.where(inside, out, np.nan)

    def line_of_sight(self, a, b) -> bool:
        """True if the segment a-b crosses no occupied cell. Leaving the map counts as blocked (nothing is known)."""
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        n = int(math.ceil(float(np.hypot(*(b - a))) / (self.resolution / 2.0))) + 1
        t = np.linspace(0.0, 1.0, n)[:, None]
        pts = a + t * (b - a)
        col = np.floor((pts[:, 0] - self.origin[0]) / self.resolution).astype(int)
        row = np.floor((pts[:, 1] - self.origin[1]) / self.resolution).astype(int)
        if ((col < 0) | (row < 0) | (col >= self.width) | (row >= self.height)).any():
            return False
        return not bool(self.occupied[row, col].any())


# --------------------------------------------------------------------------------------------------------------
# Scan -> points
# --------------------------------------------------------------------------------------------------------------
def scan_to_points(ranges, angle_min, angle_increment, max_range):
    """Valid beams (finite, 0 < range <= max_range) as (indices, xy in the base frame)."""
    r = np.asarray(ranges, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(r) & (r > 0.0) & (r <= max_range)
    idx = np.flatnonzero(ok)
    ang = angle_min + idx * angle_increment
    xy = np.stack([r[idx] * np.cos(ang), r[idx] * np.sin(ang)], axis=1)
    return idx, xy


def to_map(xy, pose):
    """Base-frame points to the map frame, pose = (x, y, yaw) of the base in the map."""
    xy = np.asarray(xy, dtype=np.float64)
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * xy[..., 0] - s * xy[..., 1], y + s * xy[..., 0] + c * xy[..., 1]], axis=-1)


# --------------------------------------------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------------------------------------------
@dataclass
class Cluster:
    centroid: np.ndarray          # (2,) map frame
    extent: float                 # largest distance between two of its points (m)
    beams: np.ndarray             # indices into the scan arrays
    n_points: int
    range: float                  # centroid range from the robot (m)
    bearing: float                # centroid bearing in the robot frame (rad)
    removable: bool = True        # safe to blank: far from the map beyond any tolerated pose error, and depth-isolated


@dataclass
class Detection:
    clusters: List[Cluster] = field(default_factory=list)   # person/object-sized candidates
    large: List[Cluster] = field(default_factory=list)      # unexplained but too big: never candidates
    unexplained_fraction: float = 0.0                       # unexplained / valid points inside the map
    valid: int = 0                                          # valid beams (finite, in range)
    in_map: int = 0                                         # valid beams that fall inside the map
    unexplained: int = 0
    n_beams: int = 0

    @property
    def lost_fraction(self) -> float:
        """Like unexplained_fraction, without the points of clear-cut objects.

        Somebody standing next to the robot in an open hall fills a third of the scan on their own. That is not the
        sign of a wrong pose; walls out of place are, and those come out long, or close to where the map has them.
        """
        objects = sum(c.n_points for c in self.clusters if c.removable)
        return (self.unexplained - objects) / (self.in_map - objects) if self.in_map > objects else 0.0


def _extent(xy: np.ndarray) -> float:
    """Largest pairwise distance, via the convex hull so a long wall stays cheap."""
    if len(xy) < 2:
        return 0.0
    hull = cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    d = hull[:, None, :] - hull[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).max())


def _depth_isolated(beams: np.ndarray, ranges: np.ndarray, jump: float) -> bool:
    """True if the beam just outside each end of the cluster is invalid or at least `jump` farther than the edge beam.

    The ends are found cyclically (the cluster may straddle the scan seam): the span of the cluster is the complement of
    the largest gap between its sorted beams. An object in front of a background has a farther beam on both sides; a
    surface that continues past the cluster has a neighbour at a similar range or a nearer one. A surface seen at a
    grazing angle changes range quickly from beam to beam, so the jump must also be at least twice the largest range
    step between adjacent beams inside the cluster (a person's legs are nearly flat in range, a receding wall is not).
    """
    n = ranges.size
    b = np.sort(beams)
    gaps = np.diff(b, append=b[0] + n)
    i = int(np.argmax(gaps))
    adjacent = np.flatnonzero(np.diff(b) == 1)
    inner_step = float(np.abs(ranges[b[adjacent + 1]] - ranges[b[adjacent]]).max()) if adjacent.size else 0.0
    jump = max(jump, 2.0 * inner_step)
    for edge, nb in ((b[i], (b[i] + 1) % n), (b[(i + 1) % len(b)], (b[(i + 1) % len(b)] - 1) % n)):
        r_nb = ranges[nb]
        if np.isfinite(r_nb) and r_nb > 0.0 and not r_nb - ranges[edge] >= jump:
            return False
    return True


def _segments(pts: np.ndarray, gap: float) -> List[np.ndarray]:
    """Split points (ordered by beam angle, cyclic) into runs; a jump larger than `gap` cuts the run.

    Cyclic so an object straddling the -pi/pi seam of the scan stays in one piece.
    """
    m = len(pts)
    if m == 1:
        return [np.arange(1)]
    nxt = np.roll(pts, -1, axis=0)
    jumps = np.hypot(*(nxt - pts).T) > gap       # jumps[i]: between point i and point i+1 (cyclic)
    cuts = np.flatnonzero(jumps)
    if cuts.size == 0:
        return [np.arange(m)]
    order = np.roll(np.arange(m), -(cuts[0] + 1))   # start right after a cut
    rolled = pts[order]
    inner = np.flatnonzero(np.hypot(*(rolled[1:] - rolled[:-1]).T) > gap) + 1
    return [order[s] for s in np.split(np.arange(m), inner)]


def _merge(groups: List[np.ndarray], pts: np.ndarray, distance: float) -> List[np.ndarray]:
    """Fuse groups whose centroids are closer than `distance` (transitively): the two legs of a person."""
    n = len(groups)
    if n < 2:
        return groups
    cen = np.array([pts[g].mean(axis=0) for g in groups])
    close = np.hypot(*(cen[:, None, :] - cen[None, :, :]).transpose(2, 0, 1)) < distance
    label = list(range(n))
    for i in range(n):                     # connected components, tiny graphs
        if label[i] != i:
            continue
        stack = [i]
        while stack:
            k = stack.pop()
            for j in np.flatnonzero(close[k]):
                if label[j] != i:
                    label[j] = i
                    stack.append(j)
    merged = {}
    for g, l in zip(groups, label):
        merged.setdefault(l, []).append(g)
    return [np.concatenate(v) for v in merged.values()]


def detect(ranges, angle_min, angle_increment, pose, grid: GridMap, params: Optional[ScanParams] = None) -> Detection:
    """Find the scan points the map does not explain and group them into object candidates.

    Points outside the map are neither explained nor unexplained (nothing is known there): they are excluded from
    the clusters and from `unexplained_fraction`, so a robot near the map edge does not trigger the guard by itself.
    """
    p = params or ScanParams()
    ranges = np.asarray(ranges, dtype=np.float64)
    idx, xy_base = scan_to_points(ranges, angle_min, angle_increment, p.max_range)
    det = Detection(valid=int(idx.size), n_beams=int(ranges.size))
    if idx.size == 0:
        return det
    xy_map = to_map(xy_base, pose)
    dist = grid.distance(xy_map)
    known = ~np.isnan(dist)
    det.in_map = int(known.sum())
    with np.errstate(invalid="ignore"):
        unexpl = known & (dist > p.map_tolerance)
    det.unexplained = int(unexpl.sum())
    det.unexplained_fraction = det.unexplained / det.in_map if det.in_map else 0.0
    if det.unexplained == 0:
        return det

    sel = np.flatnonzero(unexpl)                      # positions in idx / xy arrays, ascending beam order
    groups = _merge(_segments(xy_map[sel], p.cluster_gap), xy_map[sel], p.merge_distance)
    for g in groups:
        if g.size < p.min_points:
            continue
        pos = sel[g]
        pts_base = xy_base[pos]
        pts_map = xy_map[pos]
        centre_base = pts_base.mean(axis=0)
        # A mapped object seen with a pose error e lies within pose_xy_margin + r*tan(yaw margin) of the map (rigid
        # motion about the sensor), so it cannot be farther than that. Median over the points: robust to a stray one.
        bound = p.pose_xy_margin + np.hypot(*pts_base.T) * math.tan(math.radians(p.pose_yaw_margin))
        clear = bool(np.median(dist[pos] - bound) > 0.0)
        cluster = Cluster(
            centroid=pts_map.mean(axis=0),
            extent=_extent(pts_map),
            beams=np.sort(idx[pos]),
            n_points=int(g.size),
            range=float(np.hypot(*centre_base)),
            bearing=float(math.atan2(centre_base[1], centre_base[0])),
        )
        cluster.removable = clear and _depth_isolated(cluster.beams, ranges, p.min_depth_jump)
        (det.large if cluster.extent > p.max_object_extent else det.clusters).append(cluster)
    return det


def measurement_cov(range_, bearing, robot_yaw, params: Optional[ScanParams] = None) -> np.ndarray:
    """2x2 covariance of a cluster centroid in the map frame: J diag(sr^2, sb^2) J^T + sc^2 I.

    J is the polar-to-Cartesian Jacobian at the centroid direction (robot yaw + bearing). The isotropic term is the
    wander of the centroid itself (legs/torso arcs change shape from scan to scan), independent of range.
    """
    p = params or ScanParams()
    th = robot_yaw + bearing
    c, s = math.cos(th), math.sin(th)
    jac = np.array([[c, -range_ * s], [s, range_ * c]])
    base = np.diag([p.range_sigma ** 2, math.radians(p.bearing_sigma) ** 2])
    return jac @ base @ jac.T + p.centroid_sigma ** 2 * np.eye(2)


# --------------------------------------------------------------------------------------------------------------
# Scan filter
# --------------------------------------------------------------------------------------------------------------
def filter_scan(ranges, detection: Detection, removable_cluster_indices: Sequence[int],
                params: Optional[ScanParams] = None):
    """Blank (+inf) the beams of the chosen clusters, unless a guard says the scan cannot be trusted.

    `removable_cluster_indices` index `detection.clusters` (never `large`); a requested cluster that `detect` did not
    mark `removable` is left alone and counted in `info["kept_clusters"]`. Returns `(ranges_out, info)`; `ranges_out`
    is always a new array. Guards, checked in this order, return the scan unchanged:
      "unexplained": too many valid points are unexplained, so the robot is probably mislocalised and the walls
                     themselves look like objects;
      "removed":     the request would blank more than `max_removed_fraction` of the valid beams.
    `info` = {"guard": None | str, "removed_beams": int, "unexplained_fraction": float, "kept_clusters": int}.
    """
    p = params or ScanParams()
    out = np.array(ranges, dtype=np.float64, copy=True)
    if out.size != detection.n_beams:
        raise ValueError(f"ranges has {out.size} beams but the detection was computed on {detection.n_beams}")
    info = {"guard": None, "removed_beams": 0, "unexplained_fraction": detection.unexplained_fraction,
            "kept_clusters": 0}
    chosen = list(removable_cluster_indices)
    for i in chosen:
        if not 0 <= i < len(detection.clusters):
            raise IndexError(f"cluster index {i} out of range (0..{len(detection.clusters) - 1})")
    if detection.unexplained_fraction > p.max_unexplained_fraction:
        info["guard"] = "unexplained"
        return out, info
    info["kept_clusters"] = sum(1 for i in chosen if not detection.clusters[i].removable)
    chosen = [i for i in chosen if detection.clusters[i].removable]
    if not chosen:
        return out, info
    beams = np.unique(np.concatenate([detection.clusters[i].beams for i in chosen]))
    if beams.size > p.max_removed_fraction * detection.valid:
        info["guard"] = "removed"
        return out, info
    out[beams] = np.inf
    info["removed_beams"] = int(beams.size)
    return out, info
