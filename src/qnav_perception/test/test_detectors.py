"""Choosing a detector by name, its options as parameters, and what is refused."""
import sys
import types

import numpy as np
import pytest

from qnav_perception.detectors import Box, checked, find, options_of
from qnav_perception.hog import HogDetector
from qnav_perception.yolox import YoloxDetector


def test_detector_of_somebody_else(monkeypatch):
    class Mine:
        def __init__(self, model: str = "w.bin", min_score: float = 0.3):
            self.model = model

        def __call__(self, bgr):
            return [Box(0.9, 1.0, 2.0, 30.0, 40.0)]

    module = types.ModuleType("their_package")
    module.Mine = Mine
    monkeypatch.setitem(sys.modules, "their_package", module)
    cls = find("their_package:Mine")
    assert options_of(cls) == {"model": "w.bin", "min_score": 0.3}
    assert cls(**options_of(cls))(np.zeros((100, 100, 3), np.uint8))[0].width == 30.0


@pytest.mark.parametrize("name,error", [("yolox", ValueError), ("qnav_perception.yolox:Nothing", ValueError),
                                        ("no_such_package:X", ModuleNotFoundError)])
def test_wrong_names_are_explained(name, error):
    with pytest.raises(error):
        find(name)


def test_options_need_simple_defaults():
    class NoDefault:
        def __init__(self, model):
            pass

    with pytest.raises(ValueError, match="model"):
        options_of(NoDefault)


def test_boxes_are_clipped_and_bad_ones_refused():
    assert checked([Box(0.9, -10, 20, 50, 500), Box(0.8, 300, 0, 10, 10)], 200, 100) == [Box(0.9, 0, 20, 40, 80)]
    with pytest.raises(ValueError):
        checked([Box(float("nan"), 0, 0, 10, 10)], 200, 100)


@pytest.mark.parametrize("cls", [YoloxDetector, HogDetector])
def test_built_in_detectors_have_usable_options(cls):
    assert find(f"{cls.__module__}:{cls.__name__}") is cls and options_of(cls)


def test_hog_runs_without_files():
    assert HogDetector()(np.full((400, 640, 3), 128, np.uint8)) == []
