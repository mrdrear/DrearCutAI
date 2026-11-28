"""Pause/filler cleanup planning, subtitle remapping and persistence tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from drearcut.core.cleanup import (
    CleanupConfig,
    CleanupSpan,
    build_keep_spans,
    cleanup_config_from_json,
    cleanup_config_to_json,
    detect_filler_spans,
    detect_silence_spans,
    plan_clip_cleanup,
    remap_cues,
    remap_time,
)
from drearcut.core.database import Database
from drearcut.core.models import (
    AudioEvent,
    ClipRecord,
    ProjectRecord,
    TranscriptSegment,
    TranscriptWord,
    TranscriptionResult,
)
from drearcut.core.subtitles import SubtitleCue, build_cues


def make_transcription() -> TranscriptionResult:
    return TranscriptionResult(
        language="ru",
        segments=[
            TranscriptSegment(
                start=0.0,
                end=4.0,
                text="Ну вот как бы это нормально",
                words=[
                    TranscriptWord(start=0.2, end=0.4, text="Ну"),
                    TranscriptWord(start=0.4, end=0.6, text="вот"),
                    TranscriptWord(start=1.0, end=1.1, text="как"),
                    TranscriptWord(start=1.1, end=1.25, text="бы"),
                    TranscriptWord(start=2.0, end=2.4, text="это"),
                    TranscriptWord(start=2.5, end=3.4, text="нормально"),
                ],
            )
        ],
    )


class CleanupDetectionTest(unittest.TestCase):
    def test_fillers_are_detected_and_labelled(self) -> None:
        spans = detect_filler_spans(make_transcription(), 0.0, 5.0)
        self.assertEqual(len(spans), 2)
        kinds = {span.kind for span in spans}
        self.assertEqual(kinds, {"filler"})
        labels = " ".join(span.label for span in spans).lower()
        self.assertIn("ну", labels)
        self.assertIn("как", labels)

    def test_regular_words_are_not_removed(self) -> None:
        spans = detect_filler_spans(make_transcription(), 0.0, 5.0)
        labels = " ".join(span.label for span in spans).lower()
        self.assertNotIn("нормально", labels)
        self.assertNotIn("это", labels)

    def test_silence_span_is_trimmed_at_both_edges(self) -> None:
        events = [AudioEvent(start=1.0, end=3.0, kind="silence")]
        spans = detect_silence_spans(events, 0.0, 10.0, min_silence=0.6)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0].start, 1.12)
        self.assertAlmostEqual(spans[0].end, 2.88)

    def test_silence_at_clip_start_keeps_the_edge(self) -> None:
        events = [AudioEvent(start=0.0, end=2.0, kind="silence")]
        spans = detect_silence_spans(events, 0.0, 10.0, min_silence=0.6)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0].start, 0.0)
        self.assertAlmostEqual(spans[0].end, 1.88)

    def test_short_silence_is_ignored(self) -> None:
        events = [AudioEvent(start=1.0, end=1.4, kind="silence")]
        spans = detect_silence_spans(events, 0.0, 10.0, min_silence=0.6)
        self.assertEqual(spans, [])


class CleanupPlanTest(unittest.TestCase):
    def test_plan_combines_fillers_and_silences(self) -> None:
        config = CleanupConfig(remove_silences=True, remove_fillers=True)
        events = [AudioEvent(start=4.0, end=6.0, kind="silence")]
        plan = plan_clip_cleanup(
            make_transcription(), events, 0.0, 10.0, config
        )
        assert plan is not None
        self.assertTrue(plan.has_cuts)
        self.assertGreater(plan.removed_seconds, 2.0)
        self.assertEqual(plan.filler_count, 2)
        self.assertEqual(plan.pause_count, 1)
        self.assertLess(plan.effective_duration, 8.0)
        self.assertAlmostEqual(
            plan.effective_duration,
            sum(end - start for start, end in plan.keep_spans),
        )

    def test_disabled_config_returns_none(self) -> None:
        config = CleanupConfig(remove_silences=False, remove_fillers=False)
        plan = plan_clip_cleanup(
            make_transcription(), [], 0.0, 10.0, config
        )
        self.assertIsNone(plan)

    def test_keep_spans_cover_the_clip(self) -> None:
        keep = build_keep_spans([CleanupSpan(1.0, 3.0)], 10.0)
        self.assertEqual(len(keep), 2)
        self.assertAlmostEqual(keep[0][0], 0.0)
        self.assertAlmostEqual(keep[0][1], 1.0)
        self.assertAlmostEqual(keep[1][0], 3.0)
        self.assertAlmostEqual(keep[1][1], 10.0)

    def test_tiny_speech_island_is_merged_away(self) -> None:
        spans = [CleanupSpan(1.0, 3.0), CleanupSpan(3.1, 9.8)]
        keep = build_keep_spans(spans, 10.0)
        self.assertEqual(keep, [(0.0, 10.0)])

    def test_remap_time_and_cues(self) -> None:
        keep = [(0.0, 1.0), (3.0, 10.0)]
        self.assertAlmostEqual(remap_time(0.5, keep), 0.5)
        self.assertAlmostEqual(remap_time(2.0, keep), 1.0)
        self.assertAlmostEqual(remap_time(4.0, keep), 2.0)
        self.assertAlmostEqual(remap_time(10.0, keep), 8.0)

        cues = [
            SubtitleCue(start=0.4, end=0.9, text="До"),
            SubtitleCue(start=1.2, end=2.4, text="Пауза"),
            SubtitleCue(start=3.5, end=4.5, text="После"),
        ]
        remapped = remap_cues(cues, keep)
        self.assertEqual([cue.text for cue in remapped], ["До", "После"])
        self.assertAlmostEqual(remapped[1].start, 1.5)
        self.assertAlmostEqual(remapped[1].end, 2.5)

    def test_build_cues_can_skip_filler_ranges(self) -> None:
        plan = plan_clip_cleanup(
            make_transcription(),
            [],
            0.0,
            5.0,
            CleanupConfig(remove_silences=False, remove_fillers=True),
        )
        assert plan is not None
        cues = build_cues(
            make_transcription(),
            0.0,
            5.0,
            skip_ranges=plan.filler_ranges,
        )
        text = " ".join(cue.text for cue in cues).lower()
        self.assertIn("нормально", text)
        self.assertNotIn("ну", text.split())
        self.assertNotIn("как", text.split())


class CleanupConfigTest(unittest.TestCase):
    def test_json_roundtrip_and_disabled_state(self) -> None:
        config = CleanupConfig(
            remove_silences=True, remove_fillers=False, min_silence=0.9
        )
        raw = cleanup_config_to_json(config)
        restored = cleanup_config_from_json(raw)
        assert restored is not None
        self.assertTrue(restored.remove_silences)
        self.assertFalse(restored.remove_fillers)
        self.assertAlmostEqual(restored.min_silence, 0.9)
        self.assertIsNone(cleanup_config_from_json(""))
        self.assertIsNone(cleanup_config_from_json("{broken"))
        self.assertIsNone(
            cleanup_config_from_json(
                json.dumps(
                    {"remove_silences": False, "remove_fillers": False}
                )
            )
        )


class CleanupPersistenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self._tmp.name) / "test.db")
        self.project = self.db.create_project(
            ProjectRecord(
                name="Demo", source_path=str(Path(self._tmp.name) / "v.mp4")
            )
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_cleanup_json_survives_database_roundtrip(self) -> None:
        config = CleanupConfig(remove_silences=True, remove_fillers=True)
        clip = ClipRecord(
            project_id=self.project.id,
            title="Clean",
            start=1.0,
            end=9.0,
            cleanup_json=cleanup_config_to_json(config),
        )
        self.db.replace_clips(self.project.id, [clip])
        loaded = self.db.get_clip(clip.id)
        assert loaded is not None
        restored = cleanup_config_from_json(loaded.cleanup_json)
        assert restored is not None
        self.assertTrue(restored.remove_silences)
        self.assertTrue(restored.remove_fillers)

        loaded.cleanup_json = ""
        self.db.update_clip(loaded)
        cleared = self.db.get_clip(clip.id)
        assert cleared is not None
        self.assertEqual(cleared.cleanup_json, "")

    def test_schema_version_is_current(self) -> None:
        with self.db.connection() as conn:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        self.assertGreaterEqual(version, 2)


if __name__ == "__main__":
    unittest.main()
