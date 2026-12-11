"""Trot generator: kinematics round trip, stand pose, non-slip stance, return to stand when idle."""
import math

import numpy as np
import pytest

from qnav_description.urdf_builder import DescriptionBuilder
from qnav_sim.gait import LEGS, TrotGenerator, fk, geometry_from_builder, ik, stand_angles

ROBOTS = ["go2", "a2", "as2"]
DT = 0.02


@pytest.fixture(scope="module", params=ROBOTS)
def robot(request):
    builder = DescriptionBuilder(request.param)
    return builder, geometry_from_builder(builder), stand_angles(builder)


def test_geometry_matches_official_lengths():
    expected = {"go2": (0.213, 0.213), "a2": (0.275, 0.275), "as2": (0.212, 0.21344)}
    for name, (l1, l2) in expected.items():
        for g in geometry_from_builder(DescriptionBuilder(name)).values():
            assert g.l1 == pytest.approx(l1, abs=1e-6)
            assert g.l2 == pytest.approx(l2, abs=1e-6)


def test_stand_pose_reproduces_stand_angles(robot):
    _, legs, stand = robot
    gait = TrotGenerator(legs, stand)
    q = gait.step(DT, (0, 0, 0))
    for leg in LEGS:
        assert q[leg] == pytest.approx(stand[leg], abs=1e-6)


def test_ik_round_trip_over_the_workspace(robot):
    _, legs, stand = robot
    rng = np.random.default_rng(0)
    for g in legs.values():
        base = fk(g, stand[g.name])
        for _ in range(200):
            target = base + rng.uniform([-0.08, -0.04, -0.06], [0.08, 0.04, 0.05])
            q = ik(g, target, clamp=False)
            assert fk(g, q) == pytest.approx(target, abs=1e-9)
            assert q[2] < 0                                      # knee bent the right way


def test_ik_clamps_to_joint_limits_and_unreachable_targets(robot):
    _, legs, _ = robot
    for g in legs.values():
        q = ik(g, (0.0, g.side, -(g.l1 + g.l2) * 2))             # far below the reach
        assert np.all(q >= np.array(g.lower) - 1e-12) and np.all(q <= np.array(g.upper) + 1e-12)
        assert np.all(np.isfinite(q))


def run(gait, twist, seconds, record=None):
    for _ in range(int(seconds / DT)):
        q = gait.step(DT, twist)
        if record is not None:
            record.append(q)


@pytest.mark.parametrize("twist", [(0.5, 0, 0), (0.3, 0.2, 0), (0.0, 0, 0.8), (0.4, 0, -0.5)])
def test_stance_foot_does_not_slide_on_the_floor(robot, twist):
    """Stance foot velocity in the body frame is -(v + w x p): it stays fixed in the world."""
    _, legs, stand = robot
    gait = TrotGenerator(legs, stand)
    run(gait, twist, 2.0)
    checked = 0
    for _ in range(100):
        before = {l: gait.foot_xy(l) for l in LEGS}
        stance_before = {l: not gait.feet[l].swinging for l in LEGS}
        gait.step(DT, twist)
        for l in LEGS:
            if stance_before[l] and not gait.feet[l].swinging and gait.feet[l].lift == 0.0:
                vel = (gait.foot_xy(l) - before[l]) / DT
                if np.linalg.norm(gait.feet[l].off) < gait.p.reach_margin * gait.p.stride_max * gait.l_ref - 1e-6:
                    expected = -TrotGenerator.point_velocity(twist, before[l])
                    assert vel == pytest.approx(expected, abs=1e-9)
                    checked += 1
    assert checked > 100


def test_stance_foot_velocity_is_minus_body_velocity_at_the_hip(robot):
    _, legs, stand = robot
    gait = TrotGenerator(legs, stand)
    twist = (0.6, 0.0, 0.0)
    run(gait, twist, 2.0)
    for _ in range(50):
        before = {l: gait.foot_xy(l) for l in LEGS}
        gait.step(DT, twist)
        for l in LEGS:
            if not gait.feet[l].swinging:
                assert (gait.foot_xy(l) - before[l]) / DT == pytest.approx(-np.array([0.6, 0.0]), abs=1e-6)


def test_trot_diagonals_move_together_and_in_antiphase(robot):
    _, legs, stand = robot
    gait = TrotGenerator(legs, stand)
    twist = (0.5, 0, 0)
    run(gait, twist, 1.0)
    saw_split = False
    for _ in range(100):
        gait.step(DT, twist)
        s = {l: gait.feet[l].swinging for l in LEGS}
        assert s["FL"] == s["RR"] and s["FR"] == s["RL"]
        saw_split |= s["FL"] != s["FR"]
    assert saw_split


def test_feet_lift_while_walking_and_stride_grows_with_speed(robot):
    _, legs, stand = robot
    extent = {}
    for v in (0.15, 0.9):
        gait = TrotGenerator(legs, stand)
        rec = []
        run(gait, (v, 0, 0), 4.0)
        offs, lifts = [], []
        for _ in range(150):
            gait.step(DT, (v, 0, 0))
            offs.append(gait.feet["FL"].off[0])
            lifts.append(gait.feet["FL"].lift)
        extent[v] = (max(offs) - min(offs), max(lifts))
    assert extent[0.9][0] > 1.8 * extent[0.15][0]
    assert extent[0.9][1] > extent[0.15][1] > 0.01


def test_phase_follows_distance_travelled(robot):
    """Steps are counted per metre walked: one cycle covers stride / duty metres, whatever the time step."""
    _, legs, stand = robot
    for v, dt in ((0.3, 0.02), (0.6, 0.02), (0.6, 0.005)):
        gait = TrotGenerator(legs, stand)
        for _ in range(int(2.0 / dt)):                           # settle the speed filter
            gait.step(dt, (v, 0, 0))
        n, prev, dist = 0, gait.feet["FL"].swinging, 0.0
        while dist < 4.0:
            gait.step(dt, (v, 0, 0))
            dist += v * dt
            now = gait.feet["FL"].swinging
            n += now and not prev
            prev = now
        stride = gait.p.stride_min + (gait.p.stride_max - gait.p.stride_min) * min(1.0, v / gait.p.full_speed)
        cycles = 4.0 * gait.p.duty / (stride * gait.l_ref)
        assert abs(n - cycles) <= 1.0


def test_idle_returns_to_stand_and_stays(robot):
    _, legs, stand = robot
    gait = TrotGenerator(legs, stand)
    run(gait, (0.6, 0.1, 0.3), 3.0)
    assert gait.walking
    rec = []
    run(gait, (0.0, 0.0, 0.0), 2.0, rec)
    assert gait.phase is None
    for leg in LEGS:
        assert rec[-1][leg] == pytest.approx(stand[leg], abs=1e-9)
    # and it never jumps while settling: joint steps stay small
    prev = None
    for q in rec:
        if prev is not None:
            assert max(np.abs(q[l] - prev[l]).max() for l in LEGS) < 0.35
        prev = q


def test_below_threshold_speed_is_idle(robot):
    _, legs, stand = robot
    gait = TrotGenerator(legs, stand)
    run(gait, (0.015, 0, 0), 3.0)
    assert not gait.walking and gait.phase is None


def test_joint_steps_are_smooth_while_walking(robot):
    _, legs, stand = robot
    gait = TrotGenerator(legs, stand)
    rec = []
    run(gait, (0.5, 0.0, 0.0), 1.0)
    run(gait, (0.5, 0.0, 0.0), 3.0, rec)
    for a, b in zip(rec, rec[1:]):
        for l in LEGS:
            assert np.abs(b[l] - a[l]).max() < 0.25              # rad per 20 ms (12 rad/s)
    for q in rec:
        for l in LEGS:
            assert np.all(q[l] >= np.array(legs[l].lower) - 1e-9) and np.all(q[l] <= np.array(legs[l].upper) + 1e-9)
