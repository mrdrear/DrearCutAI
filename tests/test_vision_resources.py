"""The face cascade must be bundled, not only present in the developer's cv2."""

from __future__ import annotations

import unittest
from pathlib import Path

from drearcut.paths import resources_dir


class VisionResourceTest(unittest.TestCase):
    def test_face_cascade_is_packaged(self) -> None:
        cascade = (
            Path(resources_dir())
            / "models"
            / "haarcascade_frontalface_default.xml"
        )
        self.assertTrue(cascade.is_file(), cascade)
        self.assertGreater(cascade.stat().st_size, 500_000)

    def test_face_cascade_loads(self) -> None:
        from drearcut.core.vision import _load_haar_cascade

        classifier = _load_haar_cascade()
        self.assertFalse(classifier.empty(), "face cascade could not be loaded")


if __name__ == "__main__":
    unittest.main()
