"""Cleanup dialog and clip editor persistence tests (offscreen Qt)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from drearcut.core.cleanup import (  # noqa: E402
    CleanupConfig,
    cleanup_config_from_json,
)
from drearcut.core.database import Database  # noqa: E402
from drearcut.core.models import (  # noqa: E402
    AnalysisBundle,
    AudioEvent,
    AudioTimeline,
    ClipRecord,
    ProjectRecord,
    TranscriptSegment,
    TranscriptWord,
    TranscriptionResult,
)
from drearcut.ui import theme  # noqa: E402
from drearcut.ui.cleanup_dialog import CleanupDialog  # noqa: E402
from drearcut.ui.dialogs import ClipEditorDialog  # noqa: E402


def transcription() -> TranscriptionResult:
    return TranscriptionResult(
        segments=[
            TranscriptSegment(
                start=10.0,
                end=14.0,
                text="Ну вот это отличный момент",
                words=[
                    TranscriptWord(10.1, 10.3, "Ну"),
                    TranscriptWord(10.3, 10.5, "вот"),
                    TranscriptWord(10.8, 11.0, "это"),
                    TranscriptWord(11.1, 12.0, "отличный"),
                    TranscriptWord(12.1, 13.2, "момент"),
                ],
            )
        ]
    )


class CleanupDialogTest(unittest.TestCase):
    app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        theme.apply_theme(self.app)

    def test_preview_and_apply(self) -> None:
        dialog = CleanupDialog(
            transcription(),
            [AudioEvent(start=13.0, end=15.0, kind="silence")],
            10.0,
            20.0,
        )
        self.assertTrue(dialog.pauses_check.isChecked())
        self.assertTrue(dialog.fillers_check.isChecked())
        self.assertGreater(dialog.details.count(), 0)
        self.assertIn("Будет удалено", dialog.summary_label.text())
        self.assertTrue(dialog.apply_button.isEnabled())
        dialog._apply()
        assert dialog.result_config is not None
        self.assertTrue(dialog.result_config.remove_silences)
        self.assertTrue(dialog.result_config.remove_fillers)

    def test_disable_returns_no_config(self) -> None:
        dialog = CleanupDialog(
            transcription(),
            [AudioEvent(start=13.0, end=15.0, kind="silence")],
            10.0,
            20.0,
        )
        dialog._disable()
        self.assertIsNone(dialog.result_config)


class ClipEditorCleanupTest(unittest.TestCase):
    app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        theme.apply_theme(self.app)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db = Database(self.root / "test.db")
        bundle = AnalysisBundle(
            transcription=transcription(),
            audio=AudioTimeline(
                events=[
                    AudioEvent(start=13.0, end=15.0, kind="silence")
                ],
                duration=30.0,
            ),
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

    def test_cleanup_config_is_saved_with_clip(self) -> None:
        dialog = ClipEditorDialog(self.db, self.project, self.clip)
        try:
            dialog._cleanup_config = CleanupConfig(
                remove_silences=True, remove_fillers=True
            )
            plan = dialog._cleanup_plan(10.0, 20.0)
            assert plan is not None
            self.assertTrue(plan.has_cuts)
            clip = dialog._persist()
            assert clip is not None
            stored = self.db.get_clip(clip.id)
            assert stored is not None
            restored = cleanup_config_from_json(stored.cleanup_json)
            assert restored is not None
            self.assertTrue(restored.remove_silences)

            dialog._cleanup_config = None
            dialog._persist()
            cleared = self.db.get_clip(clip.id)
            assert cleared is not None
            self.assertEqual(cleared.cleanup_json, "")
        finally:
            dialog.done(0)


if __name__ == "__main__":
    unittest.main()
