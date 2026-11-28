"""Temporal object tracking and streamer facecam detection.

The crop planner already receives a per-frame saliency point.  This module adds
a lightweight MIL tracker so a salient object (a product, a pet, a game HUD)
keeps a stable screen position between detections.  It also detects a small,
persistent face in a corner: the usual webcam overlay in streamer footage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .models import FaceBox, FrameSample

log = logging.getLogger(__name__)


def initial_object_bbox(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return a plausible salient-object box in source pixels."""
    if frame is None or frame.size == 0:
        return None
    height, width = frame.shape[:2]
    if width < 32 or height < 32:
        return None
    scale = min(1.0, 320.0 / max(1, width))
    small = cv2.resize(
        frame,
        (max(32, int(width * scale)), max(32, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 55, 150)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    frame_area = float(small.shape[0] * small.shape[1])
    best: tuple[float, tuple[int, int, int, int]] | None = None
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = float(w * h)
        if area < frame_area * 0.015 or area > frame_area * 0.70:
            continue
        ratio = w / max(1, h)
        if ratio < 0.15 or ratio > 6.0:
            continue
        # Prefer large boxes near the centre; corners are often UI elements.
        cx = (x + w / 2) / max(1, small.shape[1])
        cy = (y + h / 2) / max(1, small.shape[0])
        centrality = 1.0 - min(1.0, abs(cx - 0.5) + abs(cy - 0.5))
        score = area * (0.65 + 0.35 * centrality)
        if best is None or score > best[0]:
            best = (score, (x, y, w, h))
    if best is None:
        # Centre fallback: the middle half of the frame.
        return (
            int(small.shape[1] * 0.25),
            int(small.shape[0] * 0.25),
            int(small.shape[1] * 0.5),
            int(small.shape[0] * 0.5),
        )
    x, y, w, h = best[1]
    factor = 1.0 / scale
    return (
        int(x * factor),
        int(y * factor),
        max(8, int(w * factor)),
        max(8, int(h * factor)),
    )


class SalientObjectTracker:
    """Track a salient box across frames with OpenCV's MIL tracker."""

    def __init__(self) -> None:
        self._tracker = None
        self._box: tuple[int, int, int, int] | None = None
        self._smooth: tuple[float, float] | None = None

    def reset(self) -> None:
        self._tracker = None
        self._box = None
        self._smooth = None

    def _start(self, frame: np.ndarray) -> None:
        box = initial_object_bbox(frame)
        if box is None or box[2] < 8 or box[3] < 8:
            self._tracker = None
            self._box = None
            return
        try:
            tracker = cv2.TrackerMIL_create()
            tracker.init(frame, box)
        except Exception:
            log.debug("Could not initialise object tracker", exc_info=True)
            self._tracker = None
            self._box = None
            return
        self._tracker = tracker
        self._box = box

    def update(self, frame: np.ndarray) -> tuple[float, float] | None:
        if frame is None or frame.size == 0:
            return None
        if self._tracker is None or self._box is None:
            self._start(frame)
            if self._tracker is None:
                return None
        try:
            ok, box = self._tracker.update(frame)
        except Exception:
            ok, box = False, None
        if not ok or box is None or box[2] < 8 or box[3] < 8:
            self._start(frame)
            if self._tracker is None or self._box is None:
                return None
            box = self._box
        height, width = frame.shape[:2]
        cx = min(1.0, max(0.0, (box[0] + box[2] / 2.0) / max(1, width)))
        cy = min(1.0, max(0.0, (box[1] + box[3] / 2.0) / max(1, height)))
        if self._smooth is None:
            self._smooth = (cx, cy)
        else:
            alpha = 0.45
            self._smooth = (
                self._smooth[0] + (cx - self._smooth[0]) * alpha,
                self._smooth[1] + (cy - self._smooth[1]) * alpha,
            )
        return self._smooth


@dataclass
class FacecamRegion:
    x: float
    y: float
    w: float
    h: float
    confidence: float = 0.0

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0


def _corner_of(face: FaceBox) -> str | None:
    if face.cx < 0.34:
        horizontal = "left"
    elif face.cx > 0.66:
        horizontal = "right"
    else:
        return None
    if face.cy < 0.34:
        vertical = "top"
    elif face.cy > 0.66:
        vertical = "bottom"
    else:
        return None
    return f"{vertical}_{horizontal}"


def detect_facecam_region(
    samples: Sequence[FrameSample],
) -> FacecamRegion | None:
    """Detect a small face that persists in the same corner (webcam overlay)."""
    if not samples:
        return None
    corners: dict[str, list[FaceBox]] = {}
    for sample in samples:
        for face in sample.faces:
            if face.w <= 0.01 or face.h <= 0.01:
                continue
            if face.w > 0.48 or face.h > 0.48:
                continue
            corner = _corner_of(face)
            if corner is None:
                continue
            corners.setdefault(corner, []).append(face)
    if not corners:
        return None
    minimum = max(3, int(len(samples) * 0.45))
    best_faces: list[FaceBox] = []
    for _key, faces in corners.items():
        if len(faces) < minimum:
            continue
        mean_area = sum(face.area for face in faces) / len(faces)
        if mean_area <= 0.004:
            continue
        if not best_faces or len(faces) > len(best_faces):
            best_faces = faces
    if not best_faces:
        return None
    xs = [face.x for face in best_faces]
    ys = [face.y for face in best_faces]
    ws = [face.w for face in best_faces]
    hs = [face.h for face in best_faces]
    x = float(np.median(xs))
    y = float(np.median(ys))
    w = float(np.median(ws))
    h = float(np.median(hs))
    # Expand around the face so hair and shoulders are included.
    margin_x = w * 0.55
    margin_y = h * 0.45
    x = max(0.0, x - margin_x)
    y = max(0.0, y - margin_y)
    w = min(1.0 - x, w + margin_x * 2)
    h = min(1.0 - y, h + margin_y * 2)
    confidence = min(1.0, len(best_faces) / max(1, len(samples)))
    return FacecamRegion(x=x, y=y, w=w, h=h, confidence=confidence)
