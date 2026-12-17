"""Point-cloud maths for the self filter, free of ROS so it can be unit-tested on its own.

Everything is vectorised numpy: a cloud is ~10k points and the whole filter has to cost a few
milliseconds, because it sits between every LiDAR and the SLAM / costmap consumers.
"""
from __future__ import annotations

import numpy as np

# sensor_msgs/PointField datatype -> numpy dtype
_DTYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def cloud_xyz(data: bytes, point_step: int, fields: dict[str, tuple[int, int]], n_points: int,
              big_endian: bool = False) -> np.ndarray:
    """Return the (N, 3) float32 x/y/z of a PointCloud2 buffer without a Python loop.

    fields maps a field name to (offset, datatype). Only x, y, z are read; other fields are ignored.
    """
    end = ">" if big_endian else "<"
    names, formats, offsets = [], [], []
    for name in ("x", "y", "z"):
        if name not in fields:
            raise ValueError(f"point cloud has no '{name}' field")
        off, dt = fields[name]
        names.append(name)
        formats.append(end + _DTYPES[dt])
        offsets.append(off)
    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": point_step})
    rec = np.frombuffer(data, dtype=dtype, count=n_points)
    return np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float32, copy=False)


def transform_points(points: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Apply p' = R p + t to an (N, 3) array."""
    return (points @ np.asarray(rot, np.float32).T) + np.asarray(trans, np.float32)


def box_from_footprint(footprint, margin: float = 0.05, z_max: float = 0.7) -> np.ndarray:
    """Axis-aligned body box [x_min, x_max, y_min, y_max, z_min, z_max] from a footprint polygon.

    The margin absorbs leg swing and the sensor's own mounting error; the box spans the ground up to
    z_max because the cloud includes returns from the robot's own shell and legs.
    """
    fp = np.asarray(footprint, float)
    return np.array([fp[:, 0].min() - margin, fp[:, 0].max() + margin,
                     fp[:, 1].min() - margin, fp[:, 1].max() + margin, 0.0, z_max])


def inside_box(p: np.ndarray, box) -> np.ndarray:
    """Which points lie in the robot's body box (x0, x1, y0, y1, z0, z1)."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    x0, x1, y0, y1, z0, z1 = box
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)


def crop_points(points: np.ndarray, body_box, min_z: float = 0.05, max_z: float = 1.5,
                max_range: float = 12.0) -> np.ndarray:
    """Keep the points of a base_footprint cloud that describe the world, not the robot.

    Drops non-finite points, ground (z < min_z), ceiling / overhead clutter (z > max_z), anything
    beyond max_range (planar distance) and anything inside the body box.
    """
    finite = np.isfinite(points).all(axis=1)
    p = points[finite]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    keep = (z >= min_z) & (z <= max_z) & (x * x + y * y <= max_range * max_range)
    keep &= ~inside_box(p, body_box)
    return p[keep]


class CloudRounds:
    """Collect one cloud of every LiDAR before merging them.

    Each LiDAR gives one cloud per turn, in any order. A round is complete when every active LiDAR has contributed. If
    one sends its next cloud first, another has missed its turn: what there is goes out and a new round begins. Nothing
    is compared with a clock, so a simulator slower than real time or a late message cannot make a LiDAR disappear.
    """

    def __init__(self):
        self.pending: dict = {}

    def add(self, topic: str, cloud, active) -> dict | None:
        """Add a cloud; return the finished round {topic: cloud}, or None while somebody is missing."""
        done = None
        if topic in self.pending:
            done, self.pending = self.pending, {}
        self.pending[topic] = cloud
        if done is None and all(t in self.pending for t in active):
            done, self.pending = self.pending, {}
        return done


def free_endpoints(seen: np.ndarray, obstacles: np.ndarray, max_range: float = 7.0, max_height: float = 0.6,
                   margin: float = 0.1, bins: int = 720) -> np.ndarray:
    """(N, 3) points up to which the way is proven free, one per direction around the robot.

    seen: every return that is not the robot's own body, floor and far walls included; obstacles: the ones that were kept.
    A beam that reached the floor or a distant wall crossed free space. The obstacle clouds do not contain those beams,
    so without this nothing erases somebody who has walked away from a costmap when there is only open space behind
    them. Returns higher than max_height prove nothing: their beam went over people's heads. Directions without any
    return, such as those hidden by the robot's body, are left out.
    """
    def nearest_bin(p):
        return np.floor((np.arctan2(p[:, 1], p[:, 0]) + np.pi) / (2 * np.pi) * bins).astype(int) % bins

    reach, hit = np.zeros(bins), np.full(bins, np.inf)
    low = seen[seen[:, 2] <= max_height]
    np.maximum.at(reach, nearest_bin(low), np.hypot(low[:, 0], low[:, 1]))
    np.minimum.at(hit, nearest_bin(obstacles), np.hypot(obstacles[:, 0], obstacles[:, 1]))
    # the beams can be sparser than the bins: lend each direction what its neighbours saw
    reach = np.maximum.reduce([reach, np.roll(reach, 1), np.roll(reach, -1)])
    hit = np.minimum.reduce([hit, np.roll(hit, 1), np.roll(hit, -1)])
    r = np.minimum(np.minimum(reach, hit - margin), max_range)
    ok = r > margin
    a = (np.arange(bins)[ok] + 0.5) * 2 * np.pi / bins - np.pi
    return np.stack([r[ok] * np.cos(a), r[ok] * np.sin(a), np.full(ok.sum(), 0.3)], 1).astype(np.float32)
