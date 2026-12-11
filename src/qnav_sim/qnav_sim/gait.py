"""Trot gait and leg inverse kinematics for the simulation's walking legs (pure maths, no ROS).

The simulated robot is moved by Gazebo's velocity controller, not by its legs. This module only makes the legs
*look* right: given the body velocity it generates, for each foot, a Cartesian trajectory that a real trot would
follow, and turns it into the 12 joint angles with an analytic inverse kinematics.

Leg model (the same on the Go2, A2 and AS2 official URDFs): a hip abduction joint about x, then a thigh and a
calf joint about y.  In the hip frame (origin on the abduction axis, axes parallel to the body)

    foot = Rx(q0) * ( (0, d, 0) + Ry(q1) * ( (0, 0, -l1) + Ry(q2) * (0, 0, -l2) ) )

with ``d`` the (signed) sideways offset of the thigh joint and ``l1``/``l2`` the thigh and calf lengths. All of
these numbers are read from the built URDF (``geometry_from_builder``); nothing about a robot is hard-coded.

Gait (``TrotGenerator``):

* diagonal pairs (FL+RR, FR+RL) are in antiphase; a foot is on the ground for a fraction ``duty`` of the cycle;
* the phase advances with the *distance travelled* (translation and rotation, measured at the hips), so the legs
  never run faster or slower than the body; below ``stop_speed`` the phase stops and every foot is brought back
  to the stand pose with one final small step, so the robot ends up standing still;
* stance: the foot is integrated opposite to the velocity of the body at the foot, so it does not slide on the
  floor (``p' = -(v + w x p)``, including the yaw-rate contribution);
* swing: the foot lifts, travels along a smooth arc and lands where a non-slip stance of the same duration
  would be centred on the hip (stride length is proportional to the hip's speed);
* the stride length and the swing height grow with the speed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
PARTS = ("hip", "thigh", "calf")
TROT_OFFSET = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}     # diagonal pairs move together


# ----------------------------------------------------------------------------------------- kinematics
@dataclass(frozen=True)
class LegGeometry:
    name: str                       # FL | FR | RL | RR
    hip: tuple                      # hip joint position in the base frame (x, y, z)
    side: float                     # thigh joint offset along the hip frame's y (signed)
    l1: float                       # thigh length
    l2: float                       # calf length (calf joint to foot)
    lower: tuple                    # joint limits (hip, thigh, calf)
    upper: tuple

    @property
    def joint_names(self) -> tuple:
        return tuple(f"{self.name}_{p}_joint" for p in PARTS)


def fk(g: LegGeometry, q) -> np.ndarray:
    """Foot position in the hip frame for the joint angles q = (hip, thigh, calf)."""
    q0, q1, q2 = q
    x = -g.l1 * math.sin(q1) - g.l2 * math.sin(q1 + q2)
    z = -g.l1 * math.cos(q1) - g.l2 * math.cos(q1 + q2)
    c, s = math.cos(q0), math.sin(q0)
    return np.array([x, g.side * c - z * s, g.side * s + z * c])


def ik(g: LegGeometry, foot, clamp: bool = True) -> np.ndarray:
    """Joint angles (hip, thigh, calf) that put the foot at ``foot`` (hip frame), knee bent backwards.

    A target outside the reachable annulus is pulled onto its boundary; the joints are then clamped to their
    limits (``clamp=False`` returns the raw solution, used by the round-trip tests).
    """
    x, y, z = (float(v) for v in foot)
    r_yz2 = y * y + z * z
    if r_yz2 < g.side ** 2 + 1e-9:                                   # foot closer to the axis than the offset
        r_yz2 = g.side ** 2 + 1e-9
    zl = -math.sqrt(r_yz2 - g.side ** 2)                             # foot height below the thigh joint, in the leg plane
    q0 = math.atan2(z, y) - math.atan2(zl, g.side)
    q0 = math.atan2(math.sin(q0), math.cos(q0))
    # planar two-link problem in (x, zl)
    reach_min, reach_max = abs(g.l1 - g.l2) + 1e-3, g.l1 + g.l2 - 1e-3
    r = min(max(math.hypot(x, zl), reach_min), reach_max)
    ang = math.atan2(-x, -zl)                                        # direction of the foot from the vertical
    ratio = (r * r - g.l1 ** 2 - g.l2 ** 2) / (2 * g.l1 * g.l2)
    q2 = -math.acos(max(-1.0, min(1.0, ratio)))
    q1 = ang - math.atan2(g.l2 * math.sin(q2), g.l1 + g.l2 * math.cos(q2))
    q = np.array([q0, q1, q2])
    if clamp:
        q = np.minimum(np.maximum(q, g.lower), g.upper)
    return q


def geometry_from_builder(builder) -> dict[str, LegGeometry]:
    """Leg geometry of every leg from the official URDF held by a ``DescriptionBuilder``."""
    joints = builder.joints()
    out = {}
    for leg in LEGS:
        hip_j, thigh_j, calf_j = (joints[f"{leg}_{p}_joint"] for p in PARTS)
        pose = {link: builder.link_pose(f"{leg}_{link}", stand=False) for link in ("hip", "thigh", "calf", "foot")}
        for link, t in pose.items():
            if not np.allclose(t[:3, :3], np.eye(3), atol=1e-6):
                raise ValueError(f"{leg}_{link} is rotated at the zero pose; the leg model assumes aligned axes")
        for j, axis in ((hip_j, (1, 0, 0)), (thigh_j, (0, 1, 0)), (calf_j, (0, 1, 0))):
            if [float(v) for v in j.find("axis").get("xyz").split()] != list(axis):
                raise ValueError(f"{j.get('name')}: unexpected joint axis")
        thigh = pose["thigh"][:3, 3] - pose["hip"][:3, 3]
        calf = pose["calf"][:3, 3] - pose["thigh"][:3, 3]
        foot = pose["foot"][:3, 3] - pose["calf"][:3, 3]
        if abs(thigh[0]) > 1e-9 or abs(thigh[2]) > 1e-9 or abs(calf[0]) > 1e-9 or abs(calf[1]) > 1e-9 \
                or abs(foot[0]) > 1e-9 or abs(foot[1]) > 1e-9:
            raise ValueError(f"{leg}: leg links are not stacked along the expected axes")
        lim = [j.find("limit") for j in (hip_j, thigh_j, calf_j)]
        out[leg] = LegGeometry(
            name=leg, hip=tuple(float(v) for v in pose["hip"][:3, 3]), side=float(thigh[1]),
            l1=float(-calf[2]), l2=float(-foot[2]),
            lower=tuple(float(l.get("lower")) for l in lim), upper=tuple(float(l.get("upper")) for l in lim))
    return out


def stand_angles(builder) -> dict[str, np.ndarray]:
    """Stand-pose joint angles per leg, with the builder's sign convention (hip is mirrored on the right)."""
    return {leg: np.array([builder.stand_angle(f"{leg}_{p}_joint") for p in PARTS]) for leg in LEGS}


# ---------------------------------------------------------------------------------------------- gait
@dataclass
class GaitParams:
    duty: float = 0.55                 # fraction of the cycle a foot is on the ground
    start_speed: float = 0.03          # m/s (fastest hip) above which the robot starts walking
    stop_speed: float = 0.02           # m/s below which it stops and returns to the stand pose
    stride_min: float = 0.25           # stance excursion at very low speed, in thigh lengths
    stride_max: float = 1.0            # stance excursion at full speed, in thigh lengths
    full_speed: float = 1.0            # m/s at which stride and swing height reach their maximum
    height_min: float = 0.2            # swing height at low speed, in thigh lengths
    height_max: float = 0.4            # swing height at full speed, in thigh lengths
    settle_period: float = 0.6         # s, one gait cycle while returning to stand
    speed_tau: float = 0.15            # s, low-pass on the speed that sets stride and height
    reach_margin: float = 0.6          # foot offset from the stand position is limited to this * max stride
    settle_tol: float = 0.005          # m, a foot closer than this to its stand position needs no step


@dataclass
class _Foot:
    off: np.ndarray = field(default_factory=lambda: np.zeros(2))    # horizontal offset from the stand foot, hip frame
    lift: float = 0.0
    swinging: bool = False
    liftoff: np.ndarray = field(default_factory=lambda: np.zeros(2))


class TrotGenerator:
    """Body velocity in, joint angles out. ``step`` is meant to be called at a fixed rate."""

    def __init__(self, legs: dict[str, LegGeometry], stand: dict[str, np.ndarray], params: GaitParams | None = None):
        self.legs = legs
        self.p = params or GaitParams()
        self.stand_q = {k: np.asarray(v, float) for k, v in stand.items()}
        self.nominal = {k: fk(legs[k], self.stand_q[k]) for k in legs}          # stand foot, hip frame
        self.hip_xy = {k: np.array(legs[k].hip[:2]) for k in legs}
        self.l_ref = float(np.mean([g.l1 for g in legs.values()]))
        self.radius = max(float(np.hypot(*h)) for h in self.hip_xy.values())
        self.feet = {k: _Foot() for k in legs}
        self.phase: float | None = None        # None = standing still (settled)
        self.walking = False
        self.speed = 0.0                       # low-passed hip speed
        self.cmd = np.zeros(3)

    # -- helpers
    @staticmethod
    def point_velocity(twist, xy) -> np.ndarray:
        """Velocity of the body point ``xy`` (base frame) for the body twist (vx, vy, wz)."""
        vx, vy, wz = twist
        return np.array([vx - wz * xy[1], vy + wz * xy[0]])

    def foot_xy(self, leg: str) -> np.ndarray:
        """Foot position in the base frame, horizontal."""
        return self.hip_xy[leg] + self.nominal[leg][:2] + self.feet[leg].off

    def hip_speed(self, twist) -> float:
        return max(float(np.linalg.norm(self.point_velocity(twist, h))) for h in self.hip_xy.values())

    def foot_position(self, leg: str) -> np.ndarray:
        """Foot position in the hip frame."""
        f = self.feet[leg]
        n = self.nominal[leg]
        return np.array([n[0] + f.off[0], n[1] + f.off[1], n[2] + f.lift])

    def _interp(self, speed: float, lo: float, hi: float) -> float:
        k = min(1.0, speed / self.p.full_speed)
        return (lo + (hi - lo) * k) * self.l_ref

    # -- main entry
    def step(self, dt: float, twist) -> dict[str, np.ndarray]:
        """Advance the gait by ``dt`` s under the body twist (vx, vy, wz) in the base frame; joint angles per leg."""
        p = self.p
        twist = np.asarray(twist, float)
        raw_speed = self.hip_speed(twist)
        if dt > 0:
            self.speed += (raw_speed - self.speed) * (1 - math.exp(-dt / p.speed_tau))
        if self.walking:
            self.walking = raw_speed >= p.stop_speed
        else:
            self.walking = raw_speed >= p.start_speed
        stride = self._interp(self.speed, p.stride_min, p.stride_max) if self.walking else 0.0
        height = self._interp(self.speed if self.walking else 0.0, p.height_min, p.height_max)

        if self.walking:
            if self.phase is None:                       # leave the stand pose: diagonal pair A steps first
                self.phase = p.duty
            self.phase = (self.phase + p.duty * raw_speed * dt / max(stride, 1e-6)) % 1.0
        elif self.phase is not None:
            self.phase = (self.phase + dt / p.settle_period) % 1.0

        if self.phase is not None:
            for leg, foot in self.feet.items():
                self._update_foot(leg, foot, dt, twist, stride, raw_speed, height)
            if not self.walking and all(
                    not f.swinging and np.linalg.norm(f.off) < p.settle_tol for f in self.feet.values()):
                for f in self.feet.values():             # arrived: snap the last millimetres and stop the clock
                    f.off[:] = 0.0
                    f.lift = 0.0
                self.phase = None
        return {leg: ik(self.legs[leg], self.foot_position(leg)) for leg in self.legs}

    def _update_foot(self, leg, foot: _Foot, dt, twist, stride, raw_speed, height) -> None:
        p = self.p
        phase = (self.phase + TROT_OFFSET[leg]) % 1.0
        want_swing = phase >= p.duty
        if not self.walking and not foot.swinging and np.linalg.norm(foot.off) < p.settle_tol:
            want_swing = False                           # already at its stand position: no need to step
        if want_swing and not foot.swinging:
            foot.liftoff = foot.off.copy()
        foot.swinging = want_swing
        if not want_swing:                               # stance: stay put on the ground
            v = self.point_velocity(twist, self.foot_xy(leg))
            foot.off = foot.off - v * dt
            reach = p.reach_margin * p.stride_max * self.l_ref
            n = float(np.linalg.norm(foot.off))
            if n > reach:
                foot.off *= reach / n
            foot.lift = 0.0
            return
        s = min(1.0, max(0.0, (phase - p.duty) / (1.0 - p.duty)))
        if self.walking:                                 # land where a non-slip stance would be centred on the hip
            target = self.point_velocity(twist, self.hip_xy[leg]) * (stride / (2.0 * max(raw_speed, 1e-6)))
        else:
            target = np.zeros(2)
        k = s * s * (3.0 - 2.0 * s)
        foot.off = foot.liftoff + (target - foot.liftoff) * k
        foot.lift = height * math.sin(math.pi * s)
