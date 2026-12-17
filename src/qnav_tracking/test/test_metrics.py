import math

import numpy as np

from qnav_tracking.metrics import Frame, evaluate, interpolate_truth

N = 100
PEOPLE = {0: (0.0, 0.0), 1: (2.0, 0.0), 2: (0.0, 5.0)}


def _frames(offset=(0.0, 0.0), n=N):
    out = []
    for k in range(n):
        truth = {i: (p[0] + 0.01 * k, p[1]) for i, p in PEOPLE.items()}
        tracks = {10 + i: (p[0] + offset[0], p[1] + offset[1])
                  for i, p in truth.items()}
        out.append(Frame(t=0.1 * k, truth=truth, visible=set(truth),
                         tracks=tracks))
    return out


def test_perfect_tracker():
    r = evaluate(_frames())
    assert r["gt_visible"] == 3 * N and r["tp"] == 3 * N
    assert r["mota"] == 1.0 and r["motp_m"] == 0.0
    assert r["id_switches"] == 0 and r["misses"] == 0
    assert r["recall"] == 1.0 and r["precision"] == 1.0
    assert r["frames"] == N and r["mean_tracks"] == 3.0


def test_constant_offset_within_threshold():
    r = evaluate(_frames((0.3, 0.0)))
    assert abs(r["motp_m"] - 0.3) < 1e-9
    assert r["tp"] == 3 * N and r["misses"] == 0 and r["false_positives"] == 0


def test_offset_beyond_threshold():
    r = evaluate(_frames((0.6, 0.0)))
    assert r["tp"] == 0
    assert r["misses"] == 3 * N and r["false_positives"] == 3 * N
    assert abs(r["mota"] - (-1.0)) < 1e-12


def test_id_swap_counts_two_switches():
    frames = _frames()
    for k in range(50, N):
        tr = frames[k].tracks
        tr[10], tr[11] = tr[11], tr[10]
    r = evaluate(frames)
    assert r["id_switches"] == 2
    assert r["misses"] == 0 and r["false_positives"] == 0


def test_track_gap_same_id_and_new_id():
    frames = _frames()
    for k in range(40, 50):
        del frames[k].tracks[10]
    r = evaluate(frames)
    assert r["misses"] == 10 and r["id_switches"] == 0
    assert r["false_positives"] == 0

    frames = _frames()
    for k in range(40, 50):
        del frames[k].tracks[10]
    for k in range(50, N):
        frames[k].tracks[99] = frames[k].tracks.pop(10)
    r = evaluate(frames)
    assert r["misses"] == 10 and r["id_switches"] == 1


def test_id_change_while_the_target_is_invisible_is_one_switch():
    frames = []
    for k in range(30):
        visible = set() if 10 <= k < 20 else {0}
        track_id = 1 if k < 15 else 2            # the track is replaced at k=15, while the target is hidden
        frames.append(Frame(k, {0: (0.0, 0.0)}, visible, {track_id: (0.0, 0.0)}))
    r = evaluate(frames)
    assert r["id_switches"] == 1
    assert r["tp"] == 20 and r["misses"] == 0 and r["false_positives"] == 0


def test_invisible_target_is_dont_care():
    # Pedestrian 0 never visible, no track for it.
    frames = _frames()
    for f in frames:
        f.visible.discard(0)
        del f.tracks[10]
    r = evaluate(frames)
    assert r["gt_visible"] == 2 * N and r["misses"] == 0
    assert r["false_positives"] == 0 and r["mota"] == 1.0

    # With a track on top of it: no FP, not counted as TP.
    frames = _frames()
    for f in frames:
        f.visible.discard(0)
    r = evaluate(frames)
    assert r["false_positives"] == 0 and r["tp"] == 2 * N
    assert r["misses"] == 0 and r["mota"] == 1.0


def test_optimal_assignment_beats_greedy():
    # Truth A, B; tracks 1, 2. Greedy takes the closest pair A-1 (0.30) and
    # then B has no track within threshold (one match). The optimum is
    # A-2 + B-1 (two matches, 0.40 each).
    truth = {0: (0.0, 0.0), 1: (0.7, 0.0)}
    tracks = {1: (0.30, 0.0), 2: (-0.4, 0.0)}
    # d(A,1)=0.30, d(A,2)=0.40, d(B,1)=0.40, d(B,2)=1.1 (> threshold)
    r = evaluate([Frame(0.0, truth, {0, 1}, tracks)])
    assert r["tp"] == 2 and r["misses"] == 0 and r["false_positives"] == 0
    assert abs(r["motp_m"] - 0.40) < 1e-9  # A-2 (0.40) + B-1 (0.40)


def test_no_visible_truth_gives_nan():
    frames = [Frame(0.0, {0: (0.0, 0.0)}, set(), {5: (3.0, 3.0)})]
    r = evaluate(frames)
    assert r["gt_visible"] == 0
    assert math.isnan(r["mota"]) and math.isnan(r["recall"])
    assert r["false_positives"] == 1
    assert math.isnan(evaluate([])["mota"])


def test_interpolate_truth_on_line():
    ts = np.linspace(0.0, 10.0, 11)
    xy = np.stack([2.0 * ts + 1.0, -0.5 * ts], axis=1)
    q = [0.0, 0.37, 4.2, 9.99, 10.0]
    out = interpolate_truth(q, {7: (ts, xy)})
    for t, d in zip(q, out):
        assert abs(d[7][0] - (2.0 * t + 1.0)) < 1e-9
        assert abs(d[7][1] - (-0.5 * t)) < 1e-9
    assert interpolate_truth([11.0, -1.0], {7: (ts, xy)}) == [{}, {}]
