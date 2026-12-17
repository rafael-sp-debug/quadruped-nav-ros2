"""Person detector: YOLOX (Ge et al., 2021) through OpenCV's DNN module. The default one (see detectors.py).

Only the "person" class of COCO is read. The network sees the whole image in BGR and 0..255, which is how YOLOX was
trained, scaled so that its longer side fits the input size. The shorter side is padded only up to the next multiple of
32 px, not to a square: a third less work on a 16:10 image.
"""
from __future__ import annotations

import os
from typing import List, Tuple

import cv2
import numpy as np

from qnav_perception.detectors import Box

STRIDES = (8, 16, 32)
PERSON = 5                    # column of class 0 (person), after x, y, w, h and objectness
PAD = 114


def letterbox(image: np.ndarray, size: int) -> Tuple[np.ndarray, float]:
    """The image with its longer side scaled to `size`, padded to multiples of 32 px, and the scale used."""
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    small = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
    rows, cols = (-(-n // STRIDES[-1]) * STRIDES[-1] for n in small.shape[:2])
    out = np.full((rows, cols, 3), PAD, np.uint8)
    out[:small.shape[0], :small.shape[1]] = small
    return out, scale


def make_grid(rows: int, cols: int) -> Tuple[np.ndarray, np.ndarray]:
    """Cell corner (N, 2) and stride (N, 1) of every output row."""
    cells, strides = [], []
    for s in STRIDES:
        y, x = np.mgrid[:rows // s, :cols // s]
        cells.append(np.stack([x, y], -1).reshape(-1, 2))
        strides.append(np.full((x.size, 1), s))
    return np.concatenate(cells).astype(np.float32), np.concatenate(strides).astype(np.float32)


def decode(output: np.ndarray, grid: np.ndarray, strides: np.ndarray, scale: float, width: int, height: int,
           min_score: float, nms_iou: float) -> List[Box]:
    """Raw network rows -> boxes in the original image, best first, clipped to it and without duplicates."""
    score = output[:, 4] * output[:, PERSON]
    keep = score >= min_score
    if not keep.any():
        return []
    out, s = output[keep], strides[keep]
    score = score[keep]
    centre = (out[:, :2] + grid[keep]) * s / scale
    half = np.exp(out[:, 2:4]) * s / scale / 2
    lo = np.clip(centre - half, 0, (width, height))
    hi = np.clip(centre + half, 0, (width, height))
    rects = np.hstack([lo, hi - lo])
    chosen = np.array(cv2.dnn.NMSBoxes(rects.tolist(), score.astype(float).tolist(), min_score, nms_iou)).reshape(-1)
    return [Box(float(score[i]), *map(float, rects[i])) for i in chosen if rects[i, 2] > 1 and rects[i, 3] > 1]


def default_model() -> str:
    """The file fetched by scripts/fetch_perception_models.sh, in the installed package."""
    from ament_index_python.packages import get_package_share_directory

    return os.path.join(get_package_share_directory("qnav_perception"), "models", "yolox_s.onnx")


class YoloxDetector:
    """Any YOLOX exported to ONNX (nano ... x) and trained on COCO; `model` empty = the YOLOX-s of this package."""

    def __init__(self, model: str = "", size: int = 640, min_score: float = 0.5, nms_iou: float = 0.45,
                 threads: int = 4):
        model = model or default_model()
        if not os.path.isfile(model):
            raise FileNotFoundError(f"person detector not found: {model}. Run scripts/fetch_perception_models.sh "
                                    "and rebuild")
        if threads > 0:
            cv2.setNumThreads(threads)
        self.net = cv2.dnn.readNetFromONNX(model)
        self.size, self.min_score, self.nms_iou = size, min_score, nms_iou
        self.shape = None                  # of the network input, with the grid that belongs to it

    def __call__(self, bgr: np.ndarray) -> List[Box]:
        padded, scale = letterbox(bgr, self.size)
        if padded.shape[:2] != self.shape:
            self.shape = padded.shape[:2]
            self.grid, self.strides = make_grid(*self.shape)
        self.net.setInput(cv2.dnn.blobFromImage(padded))
        out = self.net.forward()[0]
        if out.shape != (len(self.grid), 85):
            raise ValueError(f"unexpected network output {out.shape}: is the model a COCO YOLOX?")
        return decode(out, self.grid, self.strides, scale, bgr.shape[1], bgr.shape[0], self.min_score, self.nms_iou)
