"""What a person detector must look like, and how the node finds the one named in its configuration.

To use another network, write a class like this in any installed Python package:

    from qnav_perception.detectors import Box

    class MyDetector:
        def __init__(self, model: str = "/path/to/weights", min_score: float = 0.5):
            ...                                      # load the network, with any library
        def __call__(self, bgr):                     # image as a height x width x 3 uint8 array, BGR
            return [Box(score=0.9, x=100.0, y=50.0, width=80.0, height=240.0)]   # pixels of that image

and name it in the parameters of the node: `detector: my_package.my_module:MyDetector`. Every argument of the
constructor needs a default value, and becomes the ROS parameter `options.<argument>`.
"""
from __future__ import annotations

import importlib
import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

import numpy as np


@dataclass
class Box:
    """One person: confidence (0..1), top left corner and size in pixels of the image given to the detector."""
    score: float
    x: float
    y: float
    width: float
    height: float


Detector = Callable[[np.ndarray], List[Box]]


def find(name: str) -> type:
    """The class called `package.module:Class`."""
    module, sep, cls = name.partition(":")
    if not sep or not module or not cls:
        raise ValueError(f"detector must look like 'package.module:Class', got '{name}'")
    try:
        return getattr(importlib.import_module(module), cls)
    except AttributeError:
        raise ValueError(f"detector '{name}': module '{module}' has no '{cls}'") from None


def options_of(cls: type) -> Dict[str, Any]:
    """Arguments of the constructor with their default values."""
    out = {}
    for p in inspect.signature(cls).parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.default is p.empty or not isinstance(p.default, (bool, int, float, str)):
            raise ValueError(f"detector '{cls.__name__}': argument '{p.name}' needs a default value that is a "
                             "bool, int, float or str, because it becomes a ROS parameter")
        out[p.name] = p.default
    return out


def checked(boxes: List[Box], width: int, height: int) -> List[Box]:
    """The boxes clipped to the image, without the empty ones; ValueError if a detector returns something unusable."""
    out = []
    for b in boxes:
        if not all(math.isfinite(v) for v in (b.score, b.x, b.y, b.width, b.height)) or not 0.0 <= b.score <= 1.0:
            raise ValueError(f"the detector returned an invalid box: {b}")
        x0, y0 = max(b.x, 0.0), max(b.y, 0.0)
        x1, y1 = min(b.x + b.width, width), min(b.y + b.height, height)
        if x1 - x0 > 1 and y1 - y0 > 1:
            out.append(Box(b.score, x0, y0, x1 - x0, y1 - y0))
    return out
