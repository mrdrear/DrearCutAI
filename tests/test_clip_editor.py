"""Clip editor timeline integration tests (offscreen Qt)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from drearcut.core.database import Database  # noqa: E402
from drearcut.core.models import ClipRecord, ProjectRecord  # noqa: E402
from drearcut.ui import theme  # noqa: E402
from drearcut.ui.dialogs import ClipEditorDialog  # noqa: E402


class ClipEditorTimelineTest(unittest.TestCase):
    app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        theme.apply_theme(self.app)
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self._tmp.name) / "test.db")
        self.project = self.db.create_project(
            ProjectRecord(
                name="Demo",
                source_path=str(Path(self._tmp.name) / "missing.mp4"),
                duration=30.0,
            )
        )
        self.db.replace_clips(
            self.project.id,
            [
                ClipRecord(
                    project_id=self.project.id,
                    title="Clip",
                    start=4.0,
                    end=12.0,
                )
            ],
        )
        self.clip = self.db.list_clips(self.project.id)[0]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_timeline_updates_spins_and_collects_bounds(self) -> None:
        dialog = ClipEditorDialog(self.db, self.project, self.clip)
        try:
            dialog.timeline.set_range(5.0, 10.0)
            dialog._timeline_range_changed(5.0, 10.0)
            self.assertAlmostEqual(dialog.start_spin.value(), 5.0)
            self.assertAlmostEqual(dialog.end_spin.value(), 10.0)

            dialog.timeline.set_position(6.5)
            dialog._set_start_here()
            self.assertAlmostEqual(dialog.start_spin.value(), 6.5)
            self.assertAlmostEqual(dialog.end_spin.value(), 10.0)

            clip = dialog._collect()
            self.assertAlmostEqual(clip.start, 6.5)
            self.assertAlmostEqual(clip.end, 10.0)
        finally:
            dialog.done(0)

    def test_bounds_cannot_cross(self) -> None:
        dialog = ClipEditorDialog(self.db, self.project, self.clip)
        try:
            dialog.start_spin.setValue(15.0)
            self.assertGreaterEqual(
                dialog.end_spin.value() - dialog.start_spin.value(), 0.5
            )
            self.assertLessEqual(
                dialog.end_spin.value(), dialog.timeline.duration
            )
        finally:
            dialog.done(0)


if __name__ == "__main__":
    unittest.main()
