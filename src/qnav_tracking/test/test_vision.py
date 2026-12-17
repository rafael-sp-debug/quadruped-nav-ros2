"""Joining camera boxes with LiDAR tracks: geometry, evidence and what must not count as evidence."""
import math

import numpy as np
import pytest

from qnav_tracking.vision import Camera, PersonClassifier, Seen, VisionParams, sighting

K = np.array([[537.0, 0, 640], [0, 537.0, 400], [0, 0, 1]])
H = 0.5                                     # height of the camera


def camera(x=0.0, y=0.0, yaw=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    forward, left = np.array([c, s, 0]), np.array([-s, c, 0])
    return Camera(K, np.zeros(5), 1280, 800, np.column_stack([-left, [0, 0, -1], forward]), np.array([x, y, H]))


def box_of(cam, x, y, height=1.7, width=0.5):
    """What a perfect detector returns for a person standing at (x, y), cut by the borders of the image."""
    b = math.atan2(y - cam.position[1], x - cam.position[0])
    sx, sy = -math.sin(b) * width / 2, math.cos(b) * width / 2
    left, right = cam.project((x + sx, y + sy, H)), cam.project((x - sx, y - sy, H))
    top, bottom = cam.project((x, y, height)), cam.project((x, y, 0.0))
    x0, x1 = np.clip([left[0], right[0]], 0, 1280)
    y0, y1 = np.clip([top[1], bottom[1]], 0, 800)
    return x0, y0, x1 - x0, y1 - y0


def seen(i, x, y, **kw):
    return Seen(i, x, y, position_var=0.01, unseen=0.0, **kw)


@pytest.mark.parametrize("x,y", [(2.0, 0.0), (4.0, 1.5), (6.0, -3.0)])
@pytest.mark.parametrize("pose", [(0, 0, 0), (1.0, -2.0, 2.2)])
def test_sighting_gives_direction_and_distance(x, y, pose):
    cam = camera(*pose)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    px, py = pose[0] + c * x - s * y, pose[1] + s * x + c * y
    got = sighting(box_of(cam, px, py), cam, VisionParams())
    assert got.bearing == pytest.approx(math.atan2(py - pose[1], px - pose[0]), abs=0.01)
    assert got.range == pytest.approx(math.hypot(x, y), rel=0.03)


def test_distance_from_the_height_when_the_feet_are_cut():
    cam = camera()
    x, y, w, h = box_of(cam, 3.0, 0.0)
    cut = Camera(K, np.zeros(5), 1280, int(y + h * 0.8), cam.rotation, cam.position)
    assert sighting((x, y, w, cut.height - y), cut, VisionParams()).range == pytest.approx(3.0, rel=0.03)
    assert sighting((x, 0, w, cut.height), cut, VisionParams()).range is None          # head cut too


def test_two_images_make_a_person_and_one_does_not():
    cam, c = camera(), PersonClassifier()
    assert c.probability(1) == 0.5
    assert c.update([seen(1, 3, 0.5)], [box_of(cam, 3, 0.5)], cam) == [1]
    assert 1 not in c.people
    c.update([seen(1, 3, 0.5)], [box_of(cam, 3, 0.5)], cam)
    assert 1 in c.people and c.probability(1) > 0.95


def test_object_in_view_without_a_box_is_not_a_person():
    cam, c = camera(), PersonClassifier()
    for _ in range(5):
        c.update([seen(1, 3, 0.5)], [], cam)
    assert 1 not in c.people and c.probability(1) < 0.1


def test_a_few_missed_images_do_not_undo_a_person_but_many_do():
    cam, c = camera(), PersonClassifier()
    for _ in range(4):
        c.update([seen(1, 3, 0)], [box_of(cam, 3, 0)], cam)
    for _ in range(3):
        c.update([seen(1, 3, 0)], [], cam)
    assert 1 in c.people
    for _ in range(6):
        c.update([seen(1, 3, 0)], [], cam)
    assert 1 not in c.people


@pytest.mark.parametrize("track", [
    seen(1, -3, 0),                                    # behind the robot
    seen(1, 1.0, 4.0),                                 # outside the image, to the side
    seen(1, 0.8, 0),                                   # too close
    seen(1, 7.5, 0),                                   # too far
    Seen(1, 3, 0, position_var=0.01, unseen=1.0),      # the LiDAR lost it
])
def test_no_evidence_when_the_camera_could_not_have_seen_it(track):
    c = PersonClassifier()
    c.update([track], [], camera())
    assert c.probability(1) == 0.5


def test_hidden_behind_somebody_is_no_evidence():
    cam, c = camera(), PersonClassifier()
    c.update([seen(1, 2, 0), seen(2, 5, 0.1)], [box_of(cam, 2, 0)], cam)
    assert c.probability(1) > 0.5 and c.probability(2) == 0.5


def test_same_direction_is_resolved_by_distance():
    cam = camera()
    for d, owner in ((2.0, 1), (5.0, 2)):
        assert PersonClassifier().update([seen(1, 2, 0), seen(2, 5, 0)], [box_of(cam, d, 0)], cam) == [owner]


def test_each_box_goes_to_its_own_track():
    cam = camera()
    tracks = [seen(1, 3, 0.4), seen(2, 3, -0.4), seen(3, 5, 2)]
    boxes = [box_of(cam, t.x, t.y) for t in reversed(tracks)]
    assert PersonClassifier().update(tracks, boxes, cam) == [3, 2, 1]


def test_box_far_from_every_track_belongs_to_nobody():
    cam, c = camera(), PersonClassifier()
    assert c.update([seen(1, 3, 2)], [box_of(cam, 3, -1)], cam) == [None]


def test_forgets_tracks_that_are_gone():
    cam, c = camera(), PersonClassifier()
    for _ in range(2):
        c.update([seen(1, 3, 0)], [box_of(cam, 3, 0)], cam)
    c.keep([2])
    assert not c.people and c.probability(1) == 0.5
