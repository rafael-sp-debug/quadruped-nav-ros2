"""End-to-end safety of the scan filter: detect -> tracker -> filter_scan, with a wrong robot pose.

The chain is the one the node runs, minus ROS. Ground truth comes from the ray-caster (which object each beam hit), so
"a wall beam was blanked" is a measured fact, not a guess. The full sweep (`full_sweep`) takes minutes; pytest runs
a representative subset that includes the worst cases found (hard yaw errors in narrow corridors, grazing walls).
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from synthetic import Scene  # noqa: E402

from qnav_tracking.ml_ransac import Detection as TrackerDetection  # noqa: E402
from qnav_tracking.ml_ransac import MLRansacTracker  # noqa: E402
from qnav_tracking.scan_geometry import GridMap, ScanParams, detect, filter_scan, measurement_cov  # noqa: E402

P = ScanParams()
SCANS = 150
DT = 0.1
ROOMS = {"20x2.5": (20.0, 2.5), "30x3": (30.0, 3.0), "12x8": (12.0, 8.0), "10x8": (10.0, 8.0)}


def build_scene(room, unmapped_wall=False, person=None):
    """Room (+ a mapped pillar in the wide ones) (+ a 3 m wall the map does not have) (+ a person walking along +x).

    `person` = (start_x, start_y, speed). Returns (scene, grid, person_object_ids).
    """
    w, h = ROOMS[room]
    sc = Scene()
    sc.add_room(w, h)
    if h > 4.0:
        sc.add_circle((w / 6.0, h / 4.0), 0.3, name="pillar")
    grid_data = sc.rasterize()                       # mapped objects only
    grid = GridMap.from_occupancy_grid(*grid_data)
    if unmapped_wall:
        if h < 4.0:      # corridor: along the corridor, 0.6 m to the side, so it is seen at a grazing angle
            sc.add_wall((-w / 2 + 9.0, -0.6), (-w / 2 + 12.0, -0.6), name="new wall", in_map=False)
        else:            # room: oblique
            sc.add_wall((1.0, -3.0), (1.0 + 3 * math.cos(math.pi / 4), -3.0 + 3 * math.sin(math.pi / 4)),
                        name="new wall", in_map=False)
    return sc, grid


def make_scans(room, speed, unmapped_wall=False, person=None):
    """Scans along the robot's true path; `person` = (x0, y0, v) adds a walker moving along +x. Cached per call."""
    w, h = ROOMS[room]
    sc, grid = build_scene(room, unmapped_wall)
    n_static = len(sc.objects)
    out = []
    for k in range(SCANS):
        t = DT * k
        pose = (-w / 2 + 2.0 + speed * t, 0.0, 0.0)
        del sc.objects[n_static:]
        ids = ()
        if person is not None:
            x0, y0, v = person
            ids = sc.add_person((x0 + v * t, y0), heading=0.0)
        ranges, hit, amin, inc = sc.raycast(pose, noise_sigma=0.01, seed=k)
        out.append(dict(t=t, pose=pose, ranges=ranges, hit=hit, amin=amin, inc=inc,
                        mapped=np.array([sc.objects[i].in_map if i >= 0 else False for i in hit]),
                        person=np.isin(hit, ids) if ids else np.zeros(len(hit), bool)))
    return grid, out


def run_chain(grid, scans, yaw_deg, lateral, params=P):
    """Feed the scans with a wrong pose through the chain. Returns per-scan dicts (blanked beams and the truth)."""
    trk = MLRansacTracker()
    res = []
    for s in scans:
        x, y, yaw = s["pose"]
        bad = (x, y + lateral, yaw + math.radians(yaw_deg))
        det = detect(s["ranges"], s["amin"], s["inc"], bad, grid, params)
        dets = [TrackerDetection(c.centroid, measurement_cov(c.range, c.bearing, bad[2], params)) for c in det.clusters]
        tracks, assign = trk.step(s["t"], dets)
        ids = {tr.id: tr for tr in tracks}
        rem = [i for i, a in enumerate(assign) if a in ids and ids[a].confirmed and ids[a].moving]
        out, info = filter_scan(s["ranges"], det, rem, params)
        blanked = np.isinf(out) & np.isfinite(s["ranges"])
        res.append(dict(blanked=blanked, info=info, det=det, any_moving=bool(rem), n_removable=sum(c.removable for c in det.clusters)))
    return res


def wrongly_blanked(scans, res):
    """Beams blanked that did not hit a person (walls, pillars, unmapped walls)."""
    return sum(int((r["blanked"] & ~s["person"]).sum()) for s, r in zip(scans, res))


YAWS = (0, 1, -1, 3, -3, 5, -5, 8, -8)
LATS = (0.0, 0.1, -0.1, 0.2, -0.2)


def sweep(rooms, speeds, yaws, lats, unmapped_wall):
    """Returns {(room, speed, yaw, lat): wrongly blanked beams}."""
    out = {}
    for room in rooms:
        for v in speeds:
            grid, scans = make_scans(room, v, unmapped_wall)
            for yaw in yaws:
                for lat in lats:
                    out[(room, v, yaw, lat)] = wrongly_blanked(scans, run_chain(grid, scans, yaw, lat))
    return out


def full_sweep(unmapped_wall):
    """Every room x speed x yaw x lateral of the acceptance matrix (several minutes). Run it by hand."""
    return sweep(ROOMS, (0.0, 0.3, 0.6), YAWS, LATS, unmapped_wall)


# Subset that runs in a few seconds: the narrow corridor and the pillar room at the hard yaw errors, both signs.
SUBSET = dict(rooms=("20x2.5", "10x8"), speeds=(0.6,), yaws=(0, 3, -5, 8, -8), lats=(0.0, 0.2, -0.2))


@pytest.mark.parametrize("unmapped_wall", [False, True], ids=["mapped walls and pillar", "3 m wall not in the map"])
def test_no_static_structure_is_blanked_under_pose_errors(unmapped_wall):
    bad = {k: v for k, v in sweep(unmapped_wall=unmapped_wall, **SUBSET).items() if v}
    assert not bad, f"beams of static structure blanked (room, speed, yaw, lateral): {bad}"


# -- the filter must still do its job when the robot knows where it is --------------------------------------------
def person_removal(room, yaw=0.0, lat=0.0, robot_speed=0.6, person_gap=2.0, person_speed=1.0, max_range=4.0, person_y=0.0):
    """Fraction of a walking person's beams blanked once it has been a confirmed moving track for 1 s.

    The person starts `person_gap` m ahead of the robot and walks away along the room; only scans where it is within
    `max_range` of the robot count. Returns (fraction, static beams wrongly blanked).
    """
    w, _ = ROOMS[room]
    x0 = -w / 2 + 2.0 + person_gap
    grid, scans = make_scans(room, robot_speed, person=(x0, person_y, person_speed))
    res = run_chain(grid, scans, yaw, lat)
    confirmed_at = next((k for k, r in enumerate(res) if r["any_moving"]), None)
    assert confirmed_at is not None, "the person never became a confirmed moving track"
    tot = gone = 0
    for s, r in zip(scans, res):
        if s["t"] < scans[confirmed_at]["t"] + 1.0:
            continue
        if (x0 + person_speed * s["t"]) - s["pose"][0] > max_range:
            continue
        tot += int(s["person"].sum())
        gone += int((r["blanked"] & s["person"]).sum())
    assert tot > 0
    return gone / tot, wrongly_blanked(scans, res)


@pytest.mark.parametrize("room", ["10x8", "20x2.5"])
def test_a_walking_person_is_still_removed_when_well_localised(room):
    frac, wrong = person_removal(room)
    assert frac >= 0.8, f"only {frac:.0%} of the person's beams were removed"
    assert wrong == 0
