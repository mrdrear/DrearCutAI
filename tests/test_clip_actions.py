"""Clip management tests: duplication and deletion keep project stats in sync."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from drearcut.core.database import Database
from drearcut.core.models import ClipRecord, ProjectRecord
from drearcut.core.subtitle_track import write_cues
from drearcut.core.subtitles import SubtitleCue


class ClipActionsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self._tmp.name) / "test.db")
        self.project = self.db.create_project(
            ProjectRecord(name="Demo", source_path=str(Path(self._tmp.name) / "video.mp4"))
        )
        self.clip = ClipRecord(
            project_id=self.project.id,
            title="Яркий момент",
            summary="Описание",
            tags=["смех", "финал"],
            start=4.0,
            end=16.0,
        )
        self.db.replace_clips(self.project.id, [self.clip])

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_duplicate_clip_creates_independent_copy(self) -> None:
        duplicate = self.db.duplicate_clip(self.clip.id)
        self.assertIsNotNone(duplicate)
        assert duplicate is not None
        self.assertNotEqual(duplicate.id, self.clip.id)
        self.assertEqual(duplicate.title, "Яркий момент (копия)")
        self.assertEqual(duplicate.start, self.clip.start)
        self.assertEqual(duplicate.end, self.clip.end)
        self.assertEqual(duplicate.feedback, 0)
        self.assertEqual(len(self.db.list_clips(self.project.id)), 2)
        project = self.db.get_project(self.project.id)
        self.assertIsNotNone(project)
        assert project is not None
        self.assertEqual(project.clip_count, 2)

    def test_duplicate_clip_copies_edited_subtitles(self) -> None:
        track = Path(self._tmp.name) / "source.srt"
        write_cues([SubtitleCue(start=0.5, end=2.0, text="Своя")], track)
        self.clip.subtitle_path = str(track)
        self.db.update_clip(self.clip)
        with patch.dict(os.environ, {"DREARCUT_DATA_DIR": self._tmp.name}):
            duplicate = self.db.duplicate_clip(self.clip.id)
        assert duplicate is not None
        self.assertNotEqual(duplicate.subtitle_path, self.clip.subtitle_path)
        copied = Path(duplicate.subtitle_path)
        self.assertTrue(copied.is_file())
        self.assertIn("Своя", copied.read_text(encoding="utf-8"))

    def test_delete_clip_updates_project_count(self) -> None:
        duplicate = self.db.duplicate_clip(self.clip.id)
        assert duplicate is not None
        self.db.delete_clip(duplicate.id)
        clips = self.db.list_clips(self.project.id)
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].id, self.clip.id)
        project = self.db.get_project(self.project.id)
        self.assertIsNotNone(project)
        assert project is not None
        self.assertEqual(project.clip_count, 1)


if __name__ == "__main__":
    unittest.main()
