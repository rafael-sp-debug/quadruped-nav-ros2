import math

import numpy as np

from qnav_sim.tag_overlay import black_cells, quat_matrix, square, tag_bits, tag_in_base

# optical frame (z forward, x right, y down) of a camera looking along the robot's +x
R_BASE_CAM = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def test_tag_straight_ahead_faces_the_robot():
    # the tag's +z points back at the camera
    x, y, yaw = tag_in_base(R_BASE_CAM, [0.3, 0.0, 0.4], np.diag([1.0, -1.0, -1.0]), [0.0, 0.0, 2.0])
    assert abs(x - 2.3) < 1e-9 and abs(y) < 1e-9
    assert abs(abs(yaw) - math.pi) < 1e-9


def test_tag_to_the_right_of_the_image_is_on_the_robots_right():
    _, y, _ = tag_in_base(R_BASE_CAM, [0.0, 0.0, 0.0], np.diag([1.0, -1.0, -1.0]), [0.5, 0.0, 2.0])
    assert abs(y + 0.5) < 1e-9


def test_quat_matrix_quarter_turn():
    s = math.sqrt(0.5)
    assert np.allclose(quat_matrix(0, 0, s, s) @ [1, 0, 0], [0, 1, 0])


def test_bits_have_a_black_border_and_differ_between_ids():
    a, b = tag_bits(0), tag_bits(1)
    assert a.shape == (6, 6)
    assert a[0].all() and a[-1].all() and a[:, 0].all() and a[:, -1].all()
    assert (a != b).any()


def test_black_cells_stay_inside_the_outline():
    cells = black_cells(tag_bits(3), 0.6)
    assert len(cells) == int(tag_bits(3).sum())
    assert max(max(abs(x), abs(y)) for x, y in cells) < 0.3
    assert square(0.6)[0] == square(0.6)[-1]
