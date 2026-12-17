"""Detection + tracking + filter end to end on synthetic scenes (10 Hz scans, known beam-by-beam truth)."""
import copy
import math
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from synthetic import Scene  # noqa: E402

from qnav_tracking.pipeline import PipelineParams, TrackingPipeline  # noqa: E402
from qnav_tracking.scan_geometry import GridMap  # noqa: E402

POSE = (0.5, -0.3, 0.4)
RATE = 10.0
FRAMES = 100                      # 10 s
WRONG = (POSE[0] + 0.4, POSE[1], POSE[2] + math.radians(8.0))
CENTRE = np.array(POSE[:2])


def circle_walker(radius, speed, phase, direction):
    """Position and heading of a person walking a circle of `radius` around the robot at `speed` m/s."""
    w = direction * speed / radius

    def at(t):
        a = phase + w * t
        pos = CENTRE + radius * np.array([math.cos(a), math.sin(a)])
        return pos, a + direction * math.pi / 2.0
    return at


def room_with_people(walkers, t):
    """10x8 m room with a pillar (mapped) and one person per walker at time t. Returns scene, grid, person circles."""
    s = Scene()
    s.add_room(10.0, 8.0)
    s.add_circle((-2.0, 2.0), 0.3, name="pillar")
    people = []
    for k, w in enumerate(walkers):
        pos, heading = w(t)
        people.append(s.add_person(pos, heading=heading, name=f"p{k}"))
    return s, people


def mapped_grid():
    s = Scene()
    s.add_room(10.0, 8.0)
    s.add_circle((-2.0, 2.0), 0.3, name="pillar")
    return GridMap.from_occupancy_grid(*s.rasterize())


def run_walkers(params=None, wrong_frames=(), frames=FRAMES):
    """Two people on opposite circles (1.2 and 1.3 m/s). Yields per frame the pipeline result and the truth."""
    walkers = [circle_walker(1.8, 1.2, 0.0, +1), circle_walker(2.6, 1.3, math.pi, -1)]
    pipe = TrackingPipeline(params or PipelineParams(), mapped_grid())
    out = []
    for k in range(frames):
        t = k / RATE
        scene, people = room_with_people(walkers, t)
        ranges, hit, amin, ainc = scene.raycast(POSE, noise_sigma=0.01, seed=k)
        pose = WRONG if k in wrong_frames else POSE
        res = pipe.process(t, (ranges, amin, ainc), pose)
        res.tracks = copy.deepcopy(res.tracks)       # the tracker's objects are live: keep this frame's state
        person_beams = [np.isin(hit, p) for p in people]
        centres = [w(t)[0] for w in walkers]
        out.append(dict(k=k, res=res, ranges=ranges, hit=hit, person_beams=person_beams, centres=centres))
    return out


def track_near(res, centre, radius=0.5):
    best = None
    for tr in res.tracks:
        d = float(np.hypot(*(tr.x[:2] - centre)))
        if d < radius and (best is None or d < best[0]):
            best = (d, tr)
    return None if best is None else best[1]


# -- 1: two walking people, well localised ----------------------------------------------------------------------
def test_two_walkers_tracked_with_stable_ids_and_removed_from_the_scan():
    frames = run_walkers()
    ids = [set(), set()]
    removed = total = 0
    started = [None, None]                   # frame from which the person's track is confirmed, moving, hits >= 5
    for f in frames:
        for i in range(2):
            tr = track_near(f["res"], f["centres"][i])
            if tr is not None and tr.confirmed and tr.moving and tr.hits >= 5:
                started[i] = f["k"] if started[i] is None else started[i]
                ids[i].add(tr.id)
        # a wall beam is never removed, in any frame
        person = f["person_beams"][0] | f["person_beams"][1]
        gone = np.isinf(f["res"].ranges_out) & np.isfinite(f["ranges"])
        assert not (gone & ~person).any(), f"wall beam removed in frame {f['k']}"
        assert f["res"].info["guard"] is None
        if all(s is not None for s in started):
            removed += int((gone & person).sum())
            total += int(person.sum())
    last = frames[-1]["res"]
    moving = [tr for tr in last.tracks if tr.confirmed and tr.moving]
    assert len(moving) == 2
    assert all(len(s) == 1 for s in ids), f"track ids not stable: {ids}"
    assert ids[0] != ids[1]
    assert all(s is not None and s < 20 for s in started), f"confirmation too slow: {started}"
    assert total > 200
    assert removed / total >= 0.8, f"only {removed}/{total} beams of people removed"
    assert {tr.id for tr in last.tracks} == ids[0] | ids[1]          # no extra tracks at the end


# -- 2: robot pose wrong for 3 s --------------------------------------------------------------------------------
def test_wrong_pose_passes_the_scan_through_and_filtering_resumes():
    wrong = range(40, 70)
    frames = run_walkers(wrong_frames=wrong)
    for f in frames:
        if f["k"] in wrong:
            assert f["res"].info["guard"] == "unexplained", f"frame {f['k']}: {f['res'].info}"
            assert np.array_equal(f["res"].ranges_out, f["ranges"]), f"frame {f['k']} changed the scan"
    before = [f for f in frames if 20 <= f["k"] < 40]
    assert sum(f["res"].info["removed_beams"] for f in before) > 0
    ids_before = {tr.id for tr in frames[39]["res"].tracks if tr.confirmed and tr.moving}
    after = [f for f in frames if f["k"] >= 75]
    assert sum(f["res"].info["removed_beams"] for f in after) > 0, "filtering did not resume"
    # the people keep their identity through the 3 s blackout
    ids_after = {tr.id for tr in frames[-1]["res"].tracks if tr.confirmed and tr.moving}
    assert ids_before == ids_after and len(ids_after) == 2
    for f in after:
        person = f["person_beams"][0] | f["person_beams"][1]
        gone = np.isinf(f["res"].ranges_out) & np.isfinite(f["ranges"])
        assert not (gone & ~person).any()


# -- 3: static unmapped box -------------------------------------------------------------------------------------
def test_static_box_is_tracked_but_neither_moving_nor_removed():
    s = Scene()
    s.add_room(10.0, 8.0)
    s.add_circle((-2.0, 2.0), 0.3, name="pillar")
    grid = GridMap.from_occupancy_grid(*s.rasterize())
    cx, cy, h = 2.5, 2.0, 0.25
    corners = [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]
    for i in range(4):
        s.add_wall(corners[i], corners[(i + 1) % 4], name="box", in_map=False)
    box = [k for k, o in enumerate(s.objects) if o.name == "box"]
    pipe = TrackingPipeline(PipelineParams(), grid)
    for k in range(60):
        ranges, hit, amin, ainc = s.raycast(POSE, noise_sigma=0.01, seed=k)
        res = pipe.process(k / RATE, (ranges, amin, ainc), POSE)
        assert np.array_equal(res.ranges_out, ranges, equal_nan=True), f"frame {k} removed beams"
    boxes = [tr for tr in res.tracks if np.hypot(*(tr.x[:2] - (cx, cy))) < 0.5]
    assert len(boxes) == 1 and boxes[0].confirmed
    assert not boxes[0].moving and boxes[0].speed < 0.1
    assert np.isin(hit, box).sum() > 5
    assert res.extents[boxes[0].id] == pytest.approx(0.5, abs=0.4)


# -- 4: filter disabled -----------------------------------------------------------------------------------------
def test_filter_disabled_never_changes_the_scan_but_still_tracks():
    p = PipelineParams.from_dict({"filter_enabled": False})
    frames = run_walkers(p, frames=50)
    for f in frames:
        assert np.array_equal(f["res"].ranges_out, f["ranges"])
        assert f["res"].info["removed_beams"] == 0
    assert sum(1 for tr in frames[-1]["res"].tracks if tr.confirmed and tr.moving) == 2


# -- clock and repeated scans -----------------------------------------------------------------------------------
def test_repeated_scan_and_clock_restart_do_not_raise():
    walkers = [circle_walker(1.8, 1.2, 0.0, +1)]
    pipe = TrackingPipeline(PipelineParams(), mapped_grid())

    def feed(t, k):
        scene, _ = room_with_people(walkers, t)
        ranges, _, amin, ainc = scene.raycast(POSE, noise_sigma=0.01, seed=k)
        return pipe.process(t, (ranges, amin, ainc), POSE), ranges

    for k in range(12):
        res, _ = feed(k / RATE, k)
    hits = {tr.id: tr.hits for tr in res.tracks}
    dup, ranges = feed(11 / RATE, 11)                        # same stamp again
    assert dup.info["event"] == "duplicate"
    assert np.array_equal(dup.ranges_out, ranges)
    assert {tr.id: tr.hits for tr in dup.tracks} == hits    # not counted as a second observation
    back, _ = feed(0.0, 0)                                   # the simulation clock restarted
    assert back.info["event"] == "reset"
    assert [tr.id for tr in back.tracks] == [1]              # ids restart with the fresh tracker
    for k in range(1, 8):
        res, _ = feed(k / RATE, k)
    assert any(tr.confirmed for tr in res.tracks)


def test_params_from_dict_splits_scan_and_tracker_keys():
    p = PipelineParams.from_dict({"map_tolerance": 0.3, "confirm_hits": 4, "moving_speed": 0.5, "filter_min_hits": 7,
                                  "unrelated": 1})
    assert p.scan.map_tolerance == 0.3 and p.tracker.confirm_hits == 4 and p.tracker.moving_speed == 0.5
    assert p.filter_min_hits == 7 and p.filter_enabled


def test_process_time_is_small():
    frames = []
    walkers = [circle_walker(1.8, 1.2, 0.0, +1), circle_walker(2.6, 1.3, math.pi, -1)]
    pipe = TrackingPipeline(PipelineParams(), mapped_grid())
    times = []
    for k in range(40):
        scene, _ = room_with_people(walkers, k / RATE)
        ranges, _, amin, ainc = scene.raycast(POSE, noise_sigma=0.01, seed=k)
        t0 = time.perf_counter()
        pipe.process(k / RATE, (ranges, amin, ainc), POSE)
        times.append((time.perf_counter() - t0) * 1000.0)
    print(f"pipeline median {sorted(times)[len(times) // 2]:.2f} ms")
    assert sorted(times)[len(times) // 2] < 10.0


def walker_then_gone(hidden):
    """A person crosses an empty room, then leaves; `hidden`: something stands in front of where they were."""
    occ = np.zeros((200, 200), bool)
    occ[[0, -1], :] = occ[:, [0, -1]] = True
    pipe = TrackingPipeline(PipelineParams(), GridMap(occ, 0.05, (-5.0, -5.0)))
    ang = np.arange(-math.pi, math.pi, 0.0087)
    with np.errstate(divide="ignore"):
        room = np.minimum(4.9 / np.abs(np.cos(ang)), 4.9 / np.abs(np.sin(ang)))
    alive = []
    for k in range(35):
        r, y = room.copy(), -1.0 + 0.1 * k
        if k < 15:
            b = math.atan2(y, 3.0)
            r[np.abs(ang - b) < 0.08] = math.hypot(3.0, y)
        elif hidden:
            r[np.abs(ang) < 1.0] = np.minimum(r[np.abs(ang) < 1.0], 1.5)
        res = pipe.process(0.1 * k, (r, -math.pi, 0.0087), (0.0, 0.0, 0.0))
        alive.append(any(tr.confirmed and abs(tr.x[0] - 3.0) < 0.5 for tr in res.tracks))
    return alive


def test_track_ends_when_its_place_is_seen_empty():
    alive = walker_then_gone(hidden=False)
    assert alive[14] and alive[17]              # a few missed scans are bridged
    assert not any(alive[21:])


def test_track_survives_while_its_place_is_hidden():
    assert walker_then_gone(hidden=True)[30]


def test_person_standing_still_is_removed_from_the_scan_only_if_the_camera_recognised_them():
    occ = np.zeros((200, 200), bool)
    occ[[0, -1], :] = occ[:, [0, -1]] = True
    pipe = TrackingPipeline(PipelineParams(), GridMap(occ, 0.05, (-5.0, -5.0)))
    ang = np.arange(-math.pi, math.pi, 0.0087)
    with np.errstate(divide="ignore"):
        r = np.minimum(4.9 / np.abs(np.cos(ang)), 4.9 / np.abs(np.sin(ang)))
    r[np.abs(ang) < 0.08] = 3.0
    removed = []
    for k in range(20):
        res = pipe.process(0.1 * k, (r, -math.pi, 0.0087), (0.0, 0.0, 0.0))
        removed.append(res.info["removed_beams"])
        if k == 9:
            pipe.classifier.people.add(res.tracks[0].id)
    assert not any(removed[:10]) and all(removed[10:])


# -- somebody close by in a large room --------------------------------------------------------------------------
def test_a_person_close_by_in_an_open_hall_does_not_pause_the_tracker():
    """Most beams reach nothing, so one person is most of what the LiDAR sees; that is not a wrong pose."""
    def hall():
        s = Scene()
        s.add_room(30.0, 22.0)
        return s
    pipe = TrackingPipeline(PipelineParams(), GridMap.from_occupancy_grid(*hall().rasterize()))
    crowded = 0
    for k in range(40):
        s = hall()
        where = np.array([1.0, -2.0 + 0.1 * k])                # crosses one metre in front at 1 m/s
        s.add_circle(where, 0.22, "person", in_map=False)
        ranges, _, amin, ainc = s.raycast((0.0, 0.0, 0.0), noise_sigma=0.01, seed=k)
        res = pipe.process(k / RATE, (ranges, amin, ainc), (0.0, 0.0, 0.0))
        crowded += res.detection.unexplained_fraction > PipelineParams().scan.max_unexplained_fraction
        assert res.info["event"] != "tracker_skipped", k
        if k >= 5:
            tr = track_near(res, where)
            assert tr is not None and tr.confirmed, k
    assert crowded > 5                                         # otherwise this scene proves nothing
