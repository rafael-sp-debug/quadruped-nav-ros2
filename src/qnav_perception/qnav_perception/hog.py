"""Person detector without a neural network: HOG + SVM (Dalal and Triggs, 2005), included in OpenCV.

Nothing to download, but it misses people who are close, partly hidden or not upright. It is here to run the stack
without the network, and as a short example of another detector (see detectors.py).
"""
from __future__ import annotations

from typing import List

import cv2
import numpy as np

from qnav_perception.detectors import Box


class HogDetector:
    def __init__(self, width: int = 640, min_margin: float = 0.5, nms_iou: float = 0.45):
        self.width, self.min_margin, self.nms_iou = width, min_margin, nms_iou
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def __call__(self, bgr: np.ndarray) -> List[Box]:
        scale = self.width / bgr.shape[1]
        small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        rects, margins = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
        if len(rects) == 0:
            return []
        margins = np.asarray(margins, float).reshape(-1)
        keep = np.array(cv2.dnn.NMSBoxes([list(map(int, r)) for r in rects], margins.tolist(), self.min_margin,
                                         self.nms_iou)).reshape(-1)
        out = []
        for i in keep:
            x, y, w, h = (float(v) for v in rects[i])
            # its window has a margin around the person (16 px of 64 at each side, 16 of 128 above and below)
            x, w, y, h = x + w / 8, 0.75 * w, y + h / 16, 0.875 * h
            out.append(Box(float(1 / (1 + np.exp(-margins[i]))), x / scale, y / scale, w / scale, h / scale))
        return out
