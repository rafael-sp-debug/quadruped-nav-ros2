"""Map-difference detection and scan filter: real floor plan, synthetic rooms, and the mislocalisation guards."""
import math
import os
import statistics
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))

from synthetic import Scene  # noqa: E402

from qnav_tracking.scan_geometry import (GridMap, ScanParams, detect, filter_scan,  # noqa: E402
                                         measurement_cov, scan_to_points, to_map)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OFFICE_YAML = os.path.join(REPO, "src", "qnav_sim", "maps", "office_plan.yaml")

POSE = (0.5, -0.3, 0.4)           # robot in the room, away from the centre and not axis-aligned
PERSON_A = (3.0, 1.2)
PERSON_B = (-2.5, -2.0)


def build_room(people=(), extra_wall=None):
    """10x8 m room with a pillar (in the map) plus optional people / an unmapped wall (not in the map)."""
    s = Scene()
    s.add_room(10.0, 8.0)
    s.add_circle((-2.0, 2.0), 0.3, name="pillar")
    ids = [s.add_person(c, heading=h) for c, h in people]
    if extra_wall is not None:
        s.add_wall(*extra_wall, name="new_wall", in_map=False)
    grid = GridMap.from_occupancy_grid(*s.rasterize())
    return s, grid, ids


def scan(scene, pose=POSE, sigma=0.01, seed=1):
    ranges, hit, amin, ainc = scene.raycast(pose, noise_sigma=sigma, seed=seed)
    return ranges, hit, amin, ainc


# -- map ------------------------------------------------------------------------------------------------------
def test_office_map_distance_and_line_of_sight():
    grid = GridMap.from_yaml(OFFICE_YAML)
    assert grid.distance([(-8.0, 0.0)])[0] == pytest.approx(1.125, abs=0.06)
    assert grid.line_of_sight((-8, 0), (-8, 3)) is False
    assert grid.line_of_sight((-8, 0), (-5, 0)) is True


def test_distance_outside_the_map_is_nan():
    grid = GridMap.from_yaml(OFFICE_YAML)
    d = grid.distance([(-8.0, 0.0), (100.0, 0.0), (0.0, -50.0)])
    assert np.isfinite(d[0]) and np.isnan(d[1]) and np.isnan(d[2])


def test_occupancy_grid_orientation_row_zero_is_min_y():
    data = np.zeros((4, 6), dtype=np.int8)
    data[0, 0] = 100                       # lowest row, first column
    grid = GridMap.from_occupancy_grid(data.ravel(), 6, 4, 1.0, (10.0, 20.0))
    assert grid.distance([(10.5, 20.5)])[0] == pytest.approx(0.0, abs=1e-6)
    assert grid.distance([(10.5, 23.5)])[0] == pytest.approx(3.0, abs=1e-6)


def test_occupancy_grid_unknown_cells_do_not_count_as_occupied():
    data = np.full((5, 5), -1, dtype=np.int8)
    data[2, 2] = 65                         # exactly at the threshold -> occupied
    grid = GridMap.from_occupancy_grid(data.ravel(), 5, 5, 1.0, (0.0, 0.0))
    assert grid.occupied.sum() == 1


def test_occupancy_grid_size_mismatch_fails():
    with pytest.raises(ValueError):
        GridMap.from_occupancy_grid(np.zeros(10), 4, 4, 0.05, (0, 0))


def test_scan_to_points_drops_inf_nan_zero_and_far_beams():
    r = np.array([1.0, np.inf, np.nan, 0.0, 9.0, 2.0])
    idx, xy = scan_to_points(r, 0.0, math.pi / 2, 8.0)
    assert list(idx) == [0, 5]
    assert xy[0] == pytest.approx([1.0, 0.0])
    assert xy[1] == pytest.approx([2.0 * math.cos(5 * math.pi / 2), 2.0 * math.sin(5 * math.pi / 2)], abs=1e-9)


def test_to_map_rotates_then_translates():
    out = to_map(np.array([[1.0, 0.0]]), (2.0, 3.0, math.pi / 2))
    assert out[0] == pytest.approx([2.0, 4.0])


# -- detection ------------------------------------------------------------------------------------------------
def test_empty_room_well_localised_has_no_clusters():
    scene, grid, _ = build_room()
    ranges, _, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, POSE, grid)
    assert det.unexplained_fraction < 0.03
    assert len(det.clusters) == 0 and len(det.large) == 0
    assert det.valid > 300


def test_two_people_give_two_clusters_at_their_centres():
    scene, grid, _ = build_room(people=[(PERSON_A, 0.0), (PERSON_B, 1.0)])
    ranges, _, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, POSE, grid)
    assert len(det.clusters) == 2 and len(det.large) == 0
    for truth in (PERSON_A, PERSON_B):
        d = min(np.hypot(*(c.centroid - truth)) for c in det.clusters)
        assert d < 0.20
    for c in det.clusters:
        assert c.extent < 0.5
        assert c.range == pytest.approx(math.hypot(*(c.centroid - POSE[:2])), abs=1e-6)
        wrapped = (math.atan2(*(c.centroid - POSE[:2])[::-1]) - POSE[2] - c.bearing + math.pi) % (2 * math.pi) - math.pi
        assert abs(wrapped) < 1e-6


@pytest.mark.parametrize("seed", range(5))
def test_two_people_robust_to_noise_seed(seed):
    scene, grid, _ = build_room(people=[(PERSON_A, 0.3), (PERSON_B, 2.0)])
    ranges, _, amin, ainc = scan(scene, seed=seed)
    det = detect(ranges, amin, ainc, POSE, grid)
    assert len(det.clusters) == 2 and len(det.large) == 0


def test_person_straddling_the_scan_seam_is_one_cluster():
    # Robot looks along +x so a person straight behind it (-x) sits at the -pi/pi seam of the scan.
    pose = (0.0, 0.0, 0.0)
    scene, grid, ids = build_room(people=[((-2.5, 0.0), 0.0)])
    ranges, hit, amin, ainc = scan(scene, pose=pose)
    person_beams = np.flatnonzero(np.isin(hit, ids[0]))
    assert person_beams.min() < 5 and person_beams.max() > len(ranges) - 6    # really on both sides of the seam
    det = detect(ranges, amin, ainc, pose, grid)
    assert len(det.clusters) == 1
    assert np.hypot(*(det.clusters[0].centroid - np.array([-2.5, 0.0]))) < 0.20


def test_wall_missing_from_the_map_is_large_never_a_candidate():
    scene, grid, _ = build_room(extra_wall=((2.5, -1.5), (2.5, 1.5)))
    ranges, _, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, POSE, grid)
    assert len(det.clusters) == 0
    assert len(det.large) == 1
    assert det.large[0].extent > 2.5


def test_person_next_to_the_unmapped_wall_does_not_become_a_candidate_through_merging():
    # A candidate merged with a wall piece would be extent > max -> must go to `large`, not stay a person.
    scene, grid, _ = build_room(people=[((2.0, 0.0), 0.0)], extra_wall=((2.5, -1.5), (2.5, 1.5)))
    ranges, _, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, POSE, grid)
    assert all(c.extent <= ScanParams().max_object_extent for c in det.clusters)
    assert len(det.large) >= 1


def test_points_outside_the_map_are_not_counted_or_clustered():
    scene, grid, _ = build_room()
    ranges, _, amin, ainc = scan(scene)
    far_pose = (40.0, 40.0, 0.0)      # robot "inside" some other map region: everything is outside the grid
    det = detect(ranges, amin, ainc, far_pose, grid)
    assert det.in_map == 0 and det.unexplained_fraction == 0.0 and not det.clusters and not det.large


def test_no_valid_beams_is_an_empty_detection():
    scene, grid, _ = build_room()
    det = detect(np.full(722, np.inf), -math.pi, 2 * math.pi / 722, POSE, grid)
    assert det.valid == 0 and det.unexplained_fraction == 0.0 and not det.clusters


# -- guards ---------------------------------------------------------------------------------------------------
def mislocalised(pose, dxy=0.4, deg=8.0):
    return (pose[0] + dxy, pose[1], pose[2] + math.radians(deg))


def test_mislocalised_robot_trips_the_unexplained_guard_and_scan_is_untouched():
    scene, grid, _ = build_room(people=[(PERSON_A, 0.0), (PERSON_B, 1.0)])
    ranges, _, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, mislocalised(POSE), grid)
    assert det.unexplained_fraction > 0.25
    out, info = filter_scan(ranges, det, list(range(len(det.clusters))))
    assert np.array_equal(out, ranges)
    assert info["guard"] == "unexplained" and info["removed_beams"] == 0
    assert out is not ranges


def test_guard_holds_even_when_no_candidate_cluster_exists_and_walls_are_requested_by_index():
    scene, grid, _ = build_room()
    ranges, _, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, mislocalised(POSE, 0.4, 8.0), grid)
    assert det.unexplained_fraction > 0.25
    out, info = filter_scan(ranges, det, list(range(len(det.clusters))))
    assert np.array_equal(out, ranges) and info["guard"] == "unexplained"


@pytest.mark.parametrize("dxy,deg", [(0.4, 8.0), (0.0, 10.0), (0.6, 0.0), (-0.5, -6.0)])
def test_walls_are_never_removed_under_pose_errors(dxy, deg):
    """Whatever clusters the detector produces on a mislocalised scan, no wall beam may be set to +inf."""
    scene, grid, _ = build_room(people=[(PERSON_A, 0.0)])
    ranges, hit, amin, ainc = scan(scene)
    bad = (POSE[0] + dxy, POSE[1] - dxy / 2, POSE[2] + math.radians(deg))
    det = detect(ranges, amin, ainc, bad, grid)
    out, info = filter_scan(ranges, det, list(range(len(det.clusters))))
    removed = np.flatnonzero(np.isinf(out) & np.isfinite(ranges))
    names = [scene.objects[hit[i]].name for i in removed]
    assert "room" not in names and "pillar" not in names
    assert len(removed) <= 0.20 * det.valid


def test_removed_guard_blocks_removal_of_too_many_beams():
    scene, grid, _ = build_room(people=[(PERSON_A, 0.0)])
    ranges, _, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, POSE, grid)
    assert len(det.clusters) == 1
    tight = ScanParams(max_removed_fraction=0.001)
    out, info = filter_scan(ranges, det, [0], tight)
    assert np.array_equal(out, ranges) and info["guard"] == "removed" and info["removed_beams"] == 0
    # same request with the default fraction goes through
    out, info = filter_scan(ranges, det, [0])
    assert info["guard"] is None and info["removed_beams"] > 0


def test_removing_a_person_blanks_only_that_person():
    scene, grid, ids = build_room(people=[(PERSON_A, 0.0), (PERSON_B, 1.0)])
    ranges, hit, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, POSE, grid)
    assert len(det.clusters) == 2
    k = int(np.argmin([np.hypot(*(c.centroid - PERSON_A)) for c in det.clusters]))
    out, info = filter_scan(ranges, det, [k])
    assert info["guard"] is None
    blanked = np.flatnonzero(np.isinf(out) & np.isfinite(ranges))
    assert blanked.size == info["removed_beams"] > 0
    assert set(hit[blanked]) <= set(ids[0])                    # zero wall / pillar / other-person beams
    hit_a = np.flatnonzero(np.isin(hit, ids[0]))
    assert len(np.intersect1d(blanked, hit_a)) >= 0.8 * len(hit_a)
    # every other beam is untouched
    keep = np.ones(len(ranges), bool)
    keep[blanked] = False
    assert np.array_equal(out[keep], ranges[keep])


def test_filter_scan_rejects_bad_input():
    scene, grid, _ = build_room(people=[(PERSON_A, 0.0)])
    ranges, _, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, POSE, grid)
    with pytest.raises(IndexError):
        filter_scan(ranges, det, [5])
    with pytest.raises(ValueError):
        filter_scan(ranges[:-1], det, [0])


def test_filter_scan_with_nothing_to_remove_returns_a_copy():
    scene, grid, _ = build_room()
    ranges, _, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, POSE, grid)
    out, info = filter_scan(ranges, det, [])
    assert np.array_equal(out, ranges) and out is not ranges and info["guard"] is None


# -- tracked is not the same as removable ---------------------------------------------------------------------
def test_person_in_front_of_a_wall_is_removable_when_well_localised():
    scene, grid, _ = build_room(people=[(PERSON_A, 0.0), (PERSON_B, 1.0)])
    ranges, _, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, POSE, grid)
    assert len(det.clusters) == 2 and all(c.removable for c in det.clusters)


def test_displaced_pillar_is_a_candidate_but_not_removable():
    # Pose yaw off by 5 degrees: the mapped pillar (3.4 m away) shows up 0.3 m from where the map has it. It is
    # explained by the pose error margins, so it may be tracked but must never be blanked.
    scene, grid, _ = build_room()
    pose = (0.5, -0.3, 0.0)
    ranges, hit, amin, ainc = scan(scene, pose=pose)
    bad = (pose[0], pose[1], math.radians(5.0))
    det = detect(ranges, amin, ainc, bad, grid)
    pillar = [i for i, c in enumerate(det.clusters) if c.extent < 0.7 and np.all(hit[c.beams] == 4)]
    assert pillar, "the displaced pillar should be an unexplained candidate"
    assert not any(det.clusters[i].removable for i in pillar)
    assert det.unexplained_fraction < 0.25            # the global guard is not what protects the pillar here
    out, info = filter_scan(ranges, det, pillar)
    assert np.array_equal(out, ranges) and info["kept_clusters"] == len(pillar) and info["removed_beams"] == 0


def test_far_wall_piece_seen_at_a_grazing_angle_is_not_removable():
    # 3 m wall missing from the map, seen along its length: it breaks into pieces whose neighbours continue the surface.
    scene, grid, _ = build_room(extra_wall=((0.0, -3.0), (3.0, -3.0)))
    pose = (-4.0, -2.4, 0.0)
    ranges, hit, amin, ainc = scan(scene, pose=pose)
    det = detect(ranges, amin, ainc, pose, grid)
    pieces = [c for c in det.clusters if np.all(hit[c.beams] == 5)]
    assert pieces and not any(c.removable for c in pieces)


def test_filter_scan_leaves_non_removable_clusters_alone():
    scene, grid, _ = build_room(people=[(PERSON_A, 0.0)])
    ranges, _, amin, ainc = scan(scene)
    det = detect(ranges, amin, ainc, POSE, grid)
    assert len(det.clusters) == 1
    det.clusters[0].removable = False
    out, info = filter_scan(ranges, det, [0])
    assert np.array_equal(out, ranges) and info["kept_clusters"] == 1 and info["guard"] is None


# -- measurement noise ----------------------------------------------------------------------------------------
def test_measurement_cov_is_symmetric_positive_definite_and_grows_with_range():
    p = ScanParams()
    prev = 0.0
    # Below ~2.9 m the along-beam term (range_sigma) dominates and the largest eigenvalue is flat; beyond it the
    # bearing term (r * sigma_b) takes over and grows with range, so growth is strict from there on.
    for r in (3.5, 5.0, 6.5, 8.0):
        R = measurement_cov(r, 0.3, 0.7, p)
        assert np.allclose(R, R.T)
        w = np.linalg.eigvalsh(R)
        assert w.min() > 0
        assert w.max() > prev
        prev = w.max()
    flat = [np.linalg.eigvalsh(measurement_cov(r, 0.3, 0.7, p)).max() for r in (0.5, 1.0, 2.0, 8.0)]
    assert all(b >= a - 1e-12 for a, b in zip(flat, flat[1:]))
    # at range 0 only the range term (along the beam) and the centroid wander remain
    floor = measurement_cov(0.0, 0.0, 0.0, p)
    assert floor == pytest.approx(np.diag([p.range_sigma ** 2 + p.centroid_sigma ** 2, p.centroid_sigma ** 2]))


def test_measurement_cov_axes_follow_the_beam_direction():
    p = ScanParams(centroid_sigma=0.0)
    R = measurement_cov(5.0, 0.0, 0.0, p)          # beam along +x: range error on x, bearing error on y
    assert R[0, 0] == pytest.approx(p.range_sigma ** 2)
    assert R[1, 1] == pytest.approx((5.0 * math.radians(p.bearing_sigma)) ** 2)
    R90 = measurement_cov(5.0, 0.0, math.pi / 2, p)
    assert R90[1, 1] == pytest.approx(p.range_sigma ** 2) and R90[0, 0] == pytest.approx(R[1, 1])


def test_params_from_dict_ignores_other_components_keys():
    p = ScanParams.from_dict({"map_tolerance": 0.3, "accel_sigma": 1.0})
    assert p.map_tolerance == 0.3 and p.min_points == 3


# -- performance ----------------------------------------------------------------------------------------------
def test_detect_median_under_5_ms_with_four_people():
    people = [((3.0, 1.2), 0.0), ((-2.5, -2.0), 1.0), ((2.0, -2.5), 0.5), ((-3.0, 1.0), 2.0)]
    scene, grid, _ = build_room(people=people)
    ranges, _, amin, ainc = scan(scene)
    assert len(ranges) == 722
    det = detect(ranges, amin, ainc, POSE, grid)
    assert len(det.clusters) == 4
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        detect(ranges, amin, ainc, POSE, grid)
        times.append((time.perf_counter() - t0) * 1e3)
    assert statistics.median(times) < 5.0, statistics.median(times)
