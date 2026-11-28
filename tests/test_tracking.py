"""Salient object tracking and streamer facecam detection tests."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from drearcut.core.models import FaceBox, FrameSample
from drearcut.core.tracking import (
    SalientObjectTracker,
    detect_facecam_region,
    initial_object_bbox,
)


class ObjectTrackingTest(unittest.TestCase):
    def test_initial_bbox_finds_a_large_object(self) -> None:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.rectangle(frame, (120, 80), (360, 280), (255, 255, 255), -1)
        box = initial_object_bbox(frame)
        assert box is not None
        x, y, w, h = box
        self.assertLess(x, 140)
        self.assertLess(y, 100)
        self.assertGreater(w, 150)
        self.assertGreater(h, 120)

    def test_tracker_follows_a_moving_object(self) -> None:
        rng = np.random.default_rng(4)
        background = rng.integers(0, 60, (240, 480, 3), dtype=np.uint8)
        tracker = SalientObjectTracker()
        centres = []
        for index in range(24):
            frame = background.copy()
            x = 60 + index * 10
            cv2.rectangle(frame, (x, 70), (x + 90, 190), (255, 255, 255), -1)
            cv2.putText(
                frame, "TEST", (x + 8, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2
            )
            centre = tracker.update(frame)
            self.assertIsNotNone(centre)
            centres.append(centre)
        self.assertGreater(centres[-1][0], centres[0][0] + 0.20)


class FacecamDetectionTest(unittest.TestCase):
    def test_persistent_corner_face_is_found(self) -> None:
        samples = [
            FrameSample(
                time=index * 0.5,
                faces=[FaceBox(x=0.72, y=0.06, w=0.16, h=0.20, confidence=0.9)],
            )
            for index in range(10)
        ]
        region = detect_facecam_region(samples)
        assert region is not None
        self.assertGreater(region.cx, 0.7)
        self.assertLess(region.cy, 0.35)

    def test_centered_faces_are_not_a_facecam(self) -> None:
        samples = [
            FrameSample(
                time=index,
                faces=[FaceBox(x=0.40, y=0.30, w=0.20, h=0.30)],
            )
            for index in range(10)
        ]
        self.assertIsNone(detect_facecam_region(samples))

    def test_no_faces_returns_none(self) -> None:
        self.assertIsNone(detect_facecam_region([FrameSample(time=0.0)]))


if __name__ == "__main__":
    unittest.main()
