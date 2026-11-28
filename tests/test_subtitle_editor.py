"""Subtitle editor dialog and clip editor integration tests (offscreen Qt)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from drearcut.core.database import Database  # noqa: E402
from drearcut.core.models import (  # noqa: E402
    AnalysisBundle,
    ClipRecord,
    ProjectRecord,
    TranscriptSegment,
    TranscriptionResult,
)
from drearcut.core.subtitle_track import load_cues  # noqa: E402
from drearcut.core.subtitles import SubtitleCue  # noqa: E402
from drearcut.ui import theme  # noqa: E402
from drearcut.ui.dialogs import ClipEditorDialog  # noqa: E402
from drearcut.ui.subtitle_editor import SubtitleEditorDialog  # noqa: E402


class SubtitleEditorDialogTest(unittest.TestCase):
    app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        theme.apply_theme(self.app)

    def test_edits_are_returned_on_accept(self) -> None:
        dialog = SubtitleEditorDialog(
            [
                SubtitleCue(start=0.5, end=1.5, text="Первая"),
                SubtitleCue(start=2.0, end=3.0, text="Вторая"),
            ],
            5.0,
        )
        self.assertEqual(dialog.table.rowCount(), 2)
        dialog.table.item(0, 3).setText("Новый текст")
        dialog.accept()
        cues = dialog.cues()
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].text, "Новый текст")
        self.assertAlmostEqual(cues[0].start, 0.5)


class ClipEditorSubtitleTest(unittest.TestCase):
    app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        theme.apply_theme(self.app)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db = Database(self.root / "test.db")
        bundle = AnalysisBundle(
            transcription=TranscriptionResult(
                segments=[
                    TranscriptSegment(start=10.5, end=12.0, text="Привет из анализа")
                ]
            )
        )
        self.project = self.db.create_project(
            ProjectRecord(
                name="Demo",
                source_path=str(self.root / "missing.mp4"),
                duration=30.0,
                analysis_json=bundle.to_json(),
            )
        )
        self.db.replace_clips(
            self.project.id,
            [
                ClipRecord(
                    project_id=self.project.id,
                    title="Clip",
                    start=10.0,
                    end=20.0,
                )
            ],
        )
        self.clip = self.db.list_clips(self.project.id)[0]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_auto_cues_are_clip_relative(self) -> None:
        dialog = ClipEditorDialog(self.db, self.project, self.clip)
        try:
            cues = dialog._auto_cues(10.0, 20.0)
            self.assertTrue(cues)
            self.assertGreaterEqual(cues[0].start, 0.0)
            self.assertLess(cues[0].end, 10.0)
            self.assertIn("Привет", cues[0].text)
        finally:
            dialog.done(0)

    def test_edited_track_is_saved_and_shifted_with_bounds(self) -> None:
        dialog = ClipEditorDialog(self.db, self.project, self.clip)
        try:
            dialog._subtitle_cues = [
                SubtitleCue(start=0.5, end=2.0, text="Своя реплика")
            ]
            dialog._subtitle_origin = dialog.start_spin.value()
            with patch.dict(
                os.environ, {"DREARCUT_DATA_DIR": str(self.root)}
            ):
                clip = dialog._persist()
                self.assertIsNotNone(clip)
                self.assertTrue(clip.subtitle_path)
                target = Path(clip.subtitle_path)
                self.assertTrue(target.is_file())
                loaded = load_cues(target)
                self.assertEqual(len(loaded), 1)
                self.assertEqual(loaded[0].text, "Своя реплика")
                self.assertAlmostEqual(loaded[0].start, 0.5)

                dialog.start_spin.setValue(11.0)
                dialog._persist()
                shifted = load_cues(target)
                self.assertEqual(len(shifted), 1)
                self.assertAlmostEqual(shifted[0].start, 0.0)
                self.assertAlmostEqual(shifted[0].end, 1.0)
        finally:
            dialog.done(0)

    def test_clearing_cues_removes_track(self) -> None:
        dialog = ClipEditorDialog(self.db, self.project, self.clip)
        try:
            with patch.dict(
                os.environ, {"DREARCUT_DATA_DIR": str(self.root)}
            ):
                dialog._subtitle_cues = [
                    SubtitleCue(start=0.5, end=2.0, text="Своя")
                ]
                dialog._subtitle_origin = dialog.start_spin.value()
                clip = dialog._persist()
                target = Path(clip.subtitle_path)
                self.assertTrue(target.is_file())

                dialog._subtitle_cues = []
                clip = dialog._persist()
                self.assertEqual(clip.subtitle_path, "")
                self.assertFalse(target.exists())
        finally:
            dialog.done(0)


if __name__ == "__main__":
    unittest.main()
