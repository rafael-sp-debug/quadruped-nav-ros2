"""Pre- and post-processing of the person detector; the network itself only when its file was fetched."""
import os

import numpy as np
import pytest

from qnav_perception.yolox import YoloxDetector, decode, letterbox, make_grid

MODEL = os.path.join(os.path.dirname(__file__), "..", "models", "yolox_s.onnx")


def test_letterbox_keeps_the_proportions_and_pads():
    img = np.zeros((800, 1280, 3), np.uint8)
    out, scale = letterbox(img, 640)
    assert out.shape == (416, 640, 3) and scale == 0.5
    assert out[:400].max() == 0 and (out[400:] == 114).all()


def row_for(grid, strides, box, scale, score, cls=0):
    """Index and raw values the network would give for a box (x, y, w, h) in original pixels."""
    x, y, w, h = box
    centre = np.array([x + w / 2, y + h / 2]) * scale
    i = int(np.argmin(np.abs(strides[:, 0] - 32) * 1e6 + np.hypot(*((grid + 0.5) * strides - centre).T)))
    row = np.zeros(85, np.float32)
    row[:2] = centre / strides[i] - grid[i]
    row[2:4] = np.log(np.array([w, h]) * scale / strides[i])
    row[4], row[5 + cls] = 1.0, score
    return i, row


def test_decode_round_trip_duplicates_and_other_classes():
    grid, strides = make_grid(640, 640)
    out = np.zeros((len(grid), 85), np.float32)
    out[:, 2:4] = 0.0
    for box, score, cls in (((100, 200, 80, 240), 0.9, 0), ((900, 100, 60, 300), 0.4, 0), ((500, 300, 90, 90), 0.9, 2)):
        i, row = row_for(grid, strides, box, 0.5, score, cls)
        out[i] = row
    j, dup = row_for(grid, strides, (104, 204, 80, 240), 0.5, 0.7)
    out[j + 1] = dup
    out[j + 1, :2] -= (1, 0)                      # same place, predicted by the next cell
    boxes = decode(out, grid, strides, 0.5, 1280, 800, 0.5, 0.45)
    assert len(boxes) == 1
    b = boxes[0]
    assert (b.x, b.y, b.width, b.height) == pytest.approx((100, 200, 80, 240), abs=0.5)
    assert b.score == pytest.approx(0.9)


def test_boxes_are_clipped_to_the_image():
    grid, strides = make_grid(640, 640)
    out = np.zeros((len(grid), 85), np.float32)
    i, row = row_for(grid, strides, (-40, 500, 200, 500), 0.5, 0.9)
    out[i] = row
    b, = decode(out, grid, strides, 0.5, 1280, 800, 0.5, 0.45)
    assert b.x == 0 and b.y + b.height <= 800


@pytest.mark.skipif(not os.path.isfile(MODEL), reason="scripts/fetch_perception_models.sh was not run")
def test_network_loads_and_finds_nobody_in_an_empty_image():
    assert YoloxDetector(MODEL)(np.full((800, 1280, 3), 200, np.uint8)) == []
