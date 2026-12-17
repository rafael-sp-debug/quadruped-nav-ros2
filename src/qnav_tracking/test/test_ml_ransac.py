"""Unit tests for the ML-RANSAC tracker on synthetic data (no ROS needed). Measurements at 10 Hz, sigma = 0.05 m."""
import time

import numpy as np
import pytest

from qnav_tracking.ml_ransac import (Detection, MLRansacTracker, TrackerParams, mahalanobis_matrix, n_hypotheses,
                                     process_noise, ransac_assign, transition)

DT = 0.1
SIGMA = 0.05
R = np.eye(2) * SIGMA ** 2


def det(z, r=R):
    return Detection(np.asarray(z, dtype=float), r)


def noisy(rng, pos, sigma=SIGMA):
    return det(np.asarray(pos, dtype=float) + rng.normal(0.0, sigma, 2))


def by_id(tracks):
    return {t.id: t for t in tracks}


def test_n_hypotheses_matches_the_paper_formula():
    assert n_hypotheses(0.99, 0.5, 1) == 7
    assert n_hypotheses(0.99, 0.5, 2) == 17


def test_n_hypotheses_rejects_invalid_settings():
    with pytest.raises(ValueError):
        n_hypotheses(1.0, 0.5, 1)
    with pytest.raises(ValueError):
        n_hypotheses(0.99, 0.5, 0)


def test_straight_line_single_id_and_accuracy():
    rng = np.random.default_rng(1)
    tracker = MLRansacTracker(TrackerParams(seed=1))
    ids, pos_err, vel_err = set(), [], []
    v = np.array([1.2, 0.0])
    for k in range(101):
        t = k * DT
        truth = np.array([0.0, 2.0]) + v * t
        tracks, assign = tracker.step(t, [noisy(rng, truth)])
        assert len(tracks) == 1 and len(assign) == 1
        ids.add(tracks[0].id)
        if t >= 1.0:
            pos_err.append(np.sum((tracks[0].x[:2] - truth) ** 2))
            vel_err.append(np.sum((tracks[0].x[2:] - v) ** 2))
    assert len(ids) == 1
    assert np.sqrt(np.mean(pos_err)) < 0.06
    assert np.sqrt(np.mean(vel_err)) < 0.15


def test_confirmation_on_the_nth_detection():
    tracker = MLRansacTracker(TrackerParams())
    flags = []
    for k in range(5):
        tracks, _ = tracker.step(k * DT, [det([1.0 + 0.01 * k, 1.0])])
        flags.append(tracks[0].confirmed)
    assert flags == [False, False, True, True, True]


def test_confirmed_track_is_removed_after_max_coast():
    rng = np.random.default_rng(2)
    tracker = MLRansacTracker(TrackerParams())
    gone_at, present = None, {}
    for k in range(120):
        t = round(k * DT, 6)
        dets = [noisy(rng, [1.0 + 1.2 * t, 0.0])] if t <= 3.0 else []
        tracks, _ = tracker.step(t, dets)
        present[t] = len(tracks)
    assert present[3.0] == 1
    assert present[7.9] == 1
    assert present[8.1] == 0


def test_tentative_track_times_out_quickly():
    tracker = MLRansacTracker(TrackerParams(consecutive_confirm=False))
    tracker.step(0.0, [det([0, 0])])
    assert len(tracker.step(0.9, [])[0]) == 1
    assert len(tracker.step(1.2, [])[0]) == 0


def test_unconfirmed_track_is_dropped_on_the_first_miss_by_default():
    tracker = MLRansacTracker(TrackerParams())
    tracker.step(0.0, [det([0, 0])])
    assert tracker.step(0.1, [])[0] == []


def test_ids_are_never_reused():
    tracker = MLRansacTracker(TrackerParams())
    seen = []
    for k in range(6):
        tracks, assign = tracker.step(k * 2.0, [det([5.0 * k, 0.0])])      # each one times out before the next appears
        seen.append(assign[0])
    assert seen == [1, 2, 3, 4, 5, 6]


def pedestrians_step(rng, t, a0, va, b0, vb):
    """Detections of two pedestrians; closer than 0.4 m they merge into one detection at the midpoint."""
    a, b = a0 + va * t, b0 + vb * t
    if np.linalg.norm(a - b) < 0.4:
        return [noisy(rng, (a + b) / 2)], a, b
    return [noisy(rng, a), noisy(rng, b)], a, b


@pytest.mark.parametrize("name,a0,va,b0,vb", [
    ("right angle", (-6.0, 0.0), (1.2, 0.0), (0.0, -6.0), (0.0, 1.2)),
    ("head on, 0.3 m lateral", (-6.0, 0.15), (1.2, 0.0), (6.0, -0.15), (-1.2, 0.0)),
])
def test_crossing_pedestrians_keep_their_ids(name, a0, va, b0, vb):
    a0, va, b0, vb = (np.array(v) for v in (a0, va, b0, vb))
    failures = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        tracker = MLRansacTracker(TrackerParams(seed=seed))
        id_a = id_b = None
        for k in range(101):
            t = k * DT
            dets, a, b = pedestrians_step(rng, t, a0, va, b0, vb)
            tracks, assign = tracker.step(t, dets)
            if k == 0:
                id_a, id_b = assign
        live = by_id(tracks)
        ok = (id_a in live and id_b in live
              and np.linalg.norm(live[id_a].x[:2] - a) < 0.3 and np.linalg.norm(live[id_b].x[:2] - b) < 0.3)
        if not ok:
            failures.append(seed)
    assert not failures, f"{name}: ids lost or swapped in seeds {failures}"


def test_clutter_creates_no_confirmed_tracks():
    rng = np.random.default_rng(0)
    tracker = MLRansacTracker(TrackerParams(seed=0))
    worst = 0
    confirmed = 0
    for k in range(300):
        dets = [det(rng.uniform(-5, 5, 2)) for _ in range(2)]
        tracks, _ = tracker.step(k * DT, dets)
        confirmed = sum(t.confirmed for t in tracks)
        worst = max(worst, confirmed)
    assert confirmed == 0
    assert worst <= 1


def _confirmed_walker(params):
    """Tracker with one confirmed track fed noise-free detections of a 1.2 m/s walker, and its next predicted state."""
    tracker = MLRansacTracker(params)
    for k in range(31):
        tracker.step(k * DT, [det([1.2 * k * DT, 0.0])])
    (tr,) = tracker.tracks
    assert tr.confirmed
    t_next = 31 * DT
    pred = transition(DT) @ tr.x
    S = (transition(DT) @ tr.P @ transition(DT).T + process_noise(DT, params.accel_sigma))[:2, :2] + R
    return tracker, tr.id, t_next, pred[:2], S


def _jump_for(S, m2):
    return np.sqrt(m2 / np.linalg.inv(S)[0, 0])


def test_growing_gate_keeps_the_id_for_a_moderate_jump():
    params = TrackerParams()
    tracker, tid, t, pred, S = _confirmed_walker(params)
    z = pred + np.array([_jump_for(S, 20.0), 0.0])
    m2 = mahalanobis_matrix(pred[None], S[None] - R, z[None], R[None])[0, 0]
    assert params.gate_chi2 < m2 < params.gate_chi2 * params.gate_growth
    tracks, assign = tracker.step(t, [det(z)])
    assert assign == [tid] and [x.id for x in tracks] == [tid]


def test_a_jump_beyond_the_grown_gate_creates_a_new_track():
    params = TrackerParams()
    tracker, tid, t, pred, S = _confirmed_walker(params)
    z = pred + np.array([_jump_for(S, 3.0 * params.gate_chi2 * params.gate_growth), 0.0])
    tracks, assign = tracker.step(t, [det(z)])
    assert assign[0] != tid
    assert sorted(x.id for x in tracks) == sorted([tid, assign[0]])


# 3 tracks x 3 detections; greedy by lowest M2 takes (0,0) first, which leaves track 1 without a partner
M2_HAND = np.array([[0.1, 1.0, 50.0],
                    [0.5, 50.0, 50.0],
                    [50.0, 50.0, 0.2]])
J_HAND = M2_HAND < 9.21


def _greedy(M2, J):
    out, rows, cols = [], set(), set()
    for _, i, j in sorted((M2[i, j], i, j) for i, j in zip(*np.nonzero(J))):
        if i not in rows and j not in cols:
            out.append((int(i), int(j)))
            rows.add(i)
            cols.add(j)
    return sorted(out)


@pytest.mark.parametrize("limit", [720, 0], ids=["enumerated", "sampled hypotheses"])
def test_ransac_assign_beats_pure_greedy(limit):
    greedy = _greedy(M2_HAND, J_HAND)
    assert len(greedy) == 2
    got = ransac_assign(M2_HAND, J_HAND, np.random.default_rng(0), TrackerParams(exhaustive_limit=limit))
    assert got == [(0, 1), (1, 0), (2, 2)]


def test_ransac_assign_breaks_consensus_ties_by_summed_m2():
    M2 = np.array([[1.0, 2.0], [2.0, 1.5]])
    got = ransac_assign(M2, M2 < 9.21, np.random.default_rng(0), TrackerParams())
    assert got == [(0, 0), (1, 1)]                      # 2.5 beats 4.0


def test_ransac_assign_empty_when_nothing_is_compatible():
    M2 = np.full((2, 2), 100.0)
    assert ransac_assign(M2, M2 < 9.21, np.random.default_rng(0), TrackerParams()) == []


def _run_sequence(seed):
    rng = np.random.default_rng(100)                    # same measurements, tracker seed is what varies
    tracker = MLRansacTracker(TrackerParams(seed=seed, exhaustive_limit=0))
    out = []
    for k in range(60):
        t = k * DT
        a, b = np.array([-3 + 1.2 * t, 0.0]), np.array([0.0, -3 + 1.2 * t])
        dets = [noisy(rng, a), noisy(rng, b)] if min(np.linalg.norm(a - b), 9) > 0.4 else [noisy(rng, (a + b) / 2)]
        tracks, assign = tracker.step(t, dets)
        out.append(([tr.id for tr in tracks], [tr.x.copy() for tr in tracks], assign))
    return out


def test_same_seed_gives_identical_sequences():
    r1, r2 = _run_sequence(5), _run_sequence(5)
    for (i1, x1, a1), (i2, x2, a2) in zip(r1, r2):
        assert i1 == i2 and a1 == a2
        assert all(np.array_equal(p, q) for p, q in zip(x1, x2))


def test_time_going_backwards_is_an_error():
    tracker = MLRansacTracker()
    tracker.step(1.0, [])
    with pytest.raises(ValueError):
        tracker.step(0.5, [])


def test_non_finite_detection_is_an_error():
    with pytest.raises(ValueError):
        MLRansacTracker().step(0.0, [det([np.nan, 0.0])])


def test_step_time_with_8_tracks_and_10_detections():
    rng = np.random.default_rng(4)
    tracker = MLRansacTracker(TrackerParams())
    starts = np.array([[3.0 * (i % 4) - 4.5, 3.0 * (i // 4) - 1.5] for i in range(8)])
    vel = rng.uniform(-1.0, 1.0, (8, 2))
    times = []
    for k in range(150):
        t = k * DT
        dets = [noisy(rng, starts[i] + vel[i] * t) for i in range(8)] + [det(rng.uniform(-6, 6, 2)) for _ in range(2)]
        t0 = time.perf_counter()
        tracker.step(t, dets)
        times.append(time.perf_counter() - t0)
    assert sum(tr.confirmed for tr in tracker.tracks) >= 8
    assert np.median(times[20:]) < 2e-3


# -- a lost track must not survive by stealing clutter ---------------------------------------------------------------
R_CLUTTER = np.eye(2) * 0.01


def _vanishing_object_run(rate, seed):
    """Object walks at 1 m/s until t=6 s then vanishes; uniform clutter over 10x10 m, `rate` detections per scan."""
    rng = np.random.default_rng(seed)
    tracker = MLRansacTracker(TrackerParams(seed=seed))
    original_alive_at_end, worst_false = None, 0
    for k in range(200):
        t = k * DT
        dets = [det([1.0 * t, 0.0] + rng.normal(0, SIGMA, 2), R_CLUTTER)] if t < 6.0 else []
        dets += [det(rng.uniform(-5, 5, 2) + [6.0, 0.0], R_CLUTTER) for _ in range(rng.poisson(rate))]
        tracks, _ = tracker.step(t, dets)
        if k == 115:
            original_alive_at_end = any(x.id == 1 for x in tracks)
        if t >= 6.5:
            worst_false = max(worst_false, sum(x.confirmed and x.id != 1 for x in tracks))
    return original_alive_at_end, worst_false


@pytest.mark.parametrize("rate", [0.1, 0.3, 2.0])
def test_vanished_track_is_not_kept_alive_by_clutter(rate):
    runs = [_vanishing_object_run(rate, seed) for seed in range(20)]
    survivors = [s for s, (alive, _) in enumerate(runs) if alive]
    assert len(survivors) <= 2, f"original track still alive at 11.5 s in seeds {survivors}"
    assert max(w for _, w in runs) <= 1


def _hidden_person_ids(gap, seed):
    """Person at 1 m/s, invisible during `gap` seconds from t=5, reappearing where constant velocity predicts."""
    rng = np.random.default_rng(seed)
    tracker = MLRansacTracker(TrackerParams(seed=seed))
    first, after = None, set()
    for k in range(150):
        t = k * DT
        if 5.0 <= t < 5.0 + gap:
            tracker.step(t, [])
            continue
        _, assign = tracker.step(t, [det(np.array([1.0 * t, 0.5]) + rng.normal(0, SIGMA, 2), R_CLUTTER)])
        if k == 0:
            first = assign[0]
        if t >= 5.0 + gap + 0.5:
            after.add(assign[0])
    return after == {first}


@pytest.mark.parametrize("gap", [1.0, 2.0, 4.0])
def test_person_hidden_for_a_while_keeps_the_id(gap):
    kept = sum(_hidden_person_ids(gap, seed) for seed in range(20))
    assert kept >= 18, f"id kept in only {kept}/20 seeds after {gap} s hidden"


def test_lost_track_is_not_updated_by_a_single_detection():
    tracker = MLRansacTracker(TrackerParams())
    for k in range(30):
        tracker.step(k * DT, [det([1.0 * k * DT, 0.0], R_CLUTTER)])
    for k in range(30, 50):                                     # 2 s hidden
        tracker.step(k * DT, [])
    (tr,) = tracker.tracks
    last = tr.last_update
    tracks, assign = tracker.step(5.0, [det([4.0, 3.0], R_CLUTTER)])      # stray point inside the old gate
    assert tr.last_update == last and assign[0] != tr.id


# -- `moving` needs a significant velocity ----------------------------------------------------------------------------
def test_static_object_with_jitter_is_almost_never_moving():
    moving = confirmed = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        tracker = MLRansacTracker(TrackerParams(seed=seed))
        for k in range(300):
            tracks, _ = tracker.step(k * DT, [det(np.array([3.0, 2.0]) + rng.normal(0, 0.10, 2), R_CLUTTER)])
            confirmed += tracks[0].confirmed
            moving += tracks[0].confirmed and tracks[0].moving
    assert confirmed > 5000
    assert moving / confirmed < 0.01, f"{moving}/{confirmed} confirmed steps flagged as moving"


@pytest.mark.parametrize("speed,limit", [(0.5, 1.5), (1.0, 1.0)])
def test_walker_is_flagged_as_moving_quickly(speed, limit):
    first_moving = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        tracker = MLRansacTracker(TrackerParams(seed=seed))
        found = None
        for k in range(100):
            t = k * DT
            (tr,), _ = tracker.step(t, [det(np.array([speed * t, 0.0]) + rng.normal(0, 0.10, 2), R_CLUTTER)])
            if tr.confirmed and tr.moving:
                found = t
                break
        first_moving.append(found)
    assert None not in first_moving, f"never moving in seeds {[i for i, f in enumerate(first_moving) if f is None]}"
    assert max(first_moving) <= limit + 1e-9, f"slowest seed needed {max(first_moving):.1f} s (limit {limit})"


def test_moving_property_requires_velocity_significance():
    tracker = MLRansacTracker(TrackerParams())
    tracker.step(0.0, [det([0.0, 0.0], R_CLUTTER)])
    (tr,) = tracker.tracks
    tr.x[2:] = [0.8, 0.0]                         # fast, but the velocity covariance is the unknown-velocity prior
    assert tr.speed > 0.3 and not tr.moving
    tr.P[2:, 2:] = np.eye(2) * 0.01
    assert tr.moving
