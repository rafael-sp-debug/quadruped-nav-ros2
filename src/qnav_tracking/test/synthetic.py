"""2D ray-caster for synthetic scenes (test helper, reused by the tracker pipeline tests).

Why: the detection and tracking logic needs scans where the truth is known beam by beam (which object each beam hit),
without Gazebo. A scene is a set of wall segments and circles; objects flagged `in_map=False` are the ones a known
map would not contain (people, a wall added after mapping), and `rasterize` draws only the others.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

LEG_RADIUS = 0.07
LEG_OFFSET = 0.10     # each leg centre is this far from the person centre


@dataclass
class _Obj:
    kind: str                     # "wall" | "circle"
    name: str
    in_map: bool
    a: np.ndarray                 # wall: start; circle: centre
    b: Optional[np.ndarray] = None  # wall: end
    r: float = 0.0                # circle radius


@dataclass
class Scene:
    objects: List[_Obj] = field(default_factory=list)

    # -- building ---------------------------------------------------------------------------------------------
    def add_wall(self, p, q, name="wall", in_map=True) -> int:
        self.objects.append(_Obj("wall", name, in_map, np.asarray(p, float), np.asarray(q, float)))
        return len(self.objects) - 1

    def add_circle(self, centre, radius, name="circle", in_map=True) -> int:
        self.objects.append(_Obj("circle", name, in_map, np.asarray(centre, float), r=float(radius)))
        return len(self.objects) - 1

    def add_room(self, width, height, in_map=True) -> List[int]:
        """Axis-aligned rectangular room centred on the origin."""
        w, h = width / 2.0, height / 2.0
        corners = [(-w, -h), (w, -h), (w, h), (-w, h)]
        return [self.add_wall(corners[i], corners[(i + 1) % 4], name="room", in_map=in_map) for i in range(4)]

    def add_person(self, centre, heading=0.0, name="person") -> Tuple[int, int]:
        """Two legs side by side, perpendicular to the walking direction `heading`. Never part of the map."""
        c = np.asarray(centre, float)
        side = np.array([-math.sin(heading), math.cos(heading)]) * LEG_OFFSET
        return (self.add_circle(c + side, LEG_RADIUS, name, in_map=False),
                self.add_circle(c - side, LEG_RADIUS, name, in_map=False))

    # -- sensing ----------------------------------------------------------------------------------------------
    def raycast(self, pose, n_beams=722, max_range=12.0, noise_sigma=0.0, seed=0):
        """Scan from pose = (x, y, yaw), beams over 360° starting at -pi (as the real /scan).

        Returns (ranges, hit, angle_min, angle_increment): `hit[i]` is the index in `self.objects` of the object
        beam i struck, -1 if nothing within `max_range` (range = +inf). Gaussian noise is added to the ranges only.
        """
        x, y, yaw = pose
        inc = 2.0 * math.pi / n_beams
        angle_min = -math.pi
        ang = yaw + angle_min + np.arange(n_beams) * inc
        d = np.stack([np.cos(ang), np.sin(ang)], axis=1)           # (n, 2)
        o = np.array([x, y])
        best = np.full(n_beams, np.inf)
        hit = np.full(n_beams, -1, dtype=int)
        for k, ob in enumerate(self.objects):
            t = self._intersect(ob, o, d)
            closer = t < best
            best = np.where(closer, t, best)
            hit = np.where(closer, k, hit)
        miss = ~(best <= max_range)
        best[miss] = np.inf
        hit[miss] = -1
        if noise_sigma > 0:
            rng = np.random.default_rng(seed)
            noisy = best + rng.normal(0.0, noise_sigma, n_beams)
            best = np.where(np.isfinite(best), noisy, best)
        return best, hit, angle_min, inc

    @staticmethod
    def _intersect(ob: _Obj, o: np.ndarray, d: np.ndarray) -> np.ndarray:
        n = len(d)
        out = np.full(n, np.inf)
        if ob.kind == "wall":
            e = ob.b - ob.a
            denom = d[:, 0] * e[1] - d[:, 1] * e[0]
            w = ob.a - o
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (w[0] * e[1] - w[1] * e[0]) / denom
                s = (w[0] * d[:, 1] - w[1] * d[:, 0]) / denom
            ok = (np.abs(denom) > 1e-12) & (t > 1e-9) & (s >= 0.0) & (s <= 1.0)
            out[ok] = t[ok]
        else:
            f = o - ob.a
            b = d @ f
            disc = b * b - (f @ f - ob.r ** 2)
            ok = disc >= 0
            t = -b - np.sqrt(np.where(ok, disc, 0.0))
            ok &= t > 1e-9
            out[ok] = t[ok]
        return out

    # -- map --------------------------------------------------------------------------------------------------
    def rasterize(self, resolution=0.05, margin=1.0, thickness=0.10):
        """Occupancy grid of the `in_map` objects: (data int8 0/100, width, height, resolution, origin_xy).

        Walls get `thickness` metres of occupied cells around the segment, circles are filled discs.
        """
        mapped = [o for o in self.objects if o.in_map]
        if not mapped:
            raise ValueError("scene has no mapped object")
        pts = np.concatenate([[o.a - o.r, (o.b if o.b is not None else o.a) + o.r] for o in mapped])
        lo, hi = pts.min(axis=0) - margin, pts.max(axis=0) + margin
        width = int(math.ceil((hi[0] - lo[0]) / resolution))
        height = int(math.ceil((hi[1] - lo[1]) / resolution))
        cx = lo[0] + (np.arange(width) + 0.5) * resolution
        cy = lo[1] + (np.arange(height) + 0.5) * resolution
        gx, gy = np.meshgrid(cx, cy)
        occ = np.zeros((height, width), dtype=bool)
        for o in mapped:
            if o.kind == "circle":
                occ |= np.hypot(gx - o.a[0], gy - o.a[1]) <= o.r
            else:
                e = o.b - o.a
                t = np.clip(((gx - o.a[0]) * e[0] + (gy - o.a[1]) * e[1]) / (e @ e), 0.0, 1.0)
                occ |= np.hypot(gx - (o.a[0] + t * e[0]), gy - (o.a[1] + t * e[1])) <= thickness / 2.0
        return (occ.astype(np.int8) * 100).ravel(), width, height, resolution, (float(lo[0]), float(lo[1]))
