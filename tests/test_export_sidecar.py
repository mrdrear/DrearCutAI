"""SRT sidecar generation used by the export pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from drearcut.core.exporter import ExportService
from drearcut.core.models import (
    ClipRecord,
    ExportOptions,
    TranscriptSegment,
    TranscriptWord,
    TranscriptionResult,
)
from drearcut.core.subtitles import SubtitleCue


class SrtSidecarTest(unittest.TestCase):
    def test_writes_utf8_srt_next_to_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            video.write_bytes(b"placeholder")
            transcription = TranscriptionResult(
                segments=[
                    TranscriptSegment(
                        start=1.0,
                        end=3.0,
                        text="Привет мир",
                        words=[
                            TranscriptWord(start=1.0, end=2.0, text="Привет"),
                            TranscriptWord(start=2.0, end=3.0, text="мир"),
                        ],
                    )
                ]
            )
            clip = ClipRecord(title="Тест", start=0.0, end=5.0)
            options = ExportOptions(
                width=1080,
                height=1920,
                save_srt=True,
            )

            ExportService._write_srt_sidecar(
                video, transcription, clip, options, []
            )

            target = video.with_suffix(".srt")
            self.assertTrue(target.is_file())
            content = target.read_text(encoding="utf-8")
            self.assertIn("Привет", content)
            self.assertIn("-->", content)
            self.assertIn("00:00:01,000", content)

    def test_edited_cues_win_over_generated_subtitles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            video.write_bytes(b"placeholder")
            transcription = TranscriptionResult(
                segments=[
                    TranscriptSegment(start=1.0, end=3.0, text="Из анализа")
                ]
            )
            clip = ClipRecord(title="Тест", start=0.0, end=5.0)
            options = ExportOptions(width=1080, height=1920, save_srt=True)
            edited = [
                SubtitleCue(start=0.25, end=1.5, text="Своя реплика")
            ]

            ExportService._write_srt_sidecar(
                video, transcription, clip, options, [], edited_cues=edited
            )

            content = video.with_suffix(".srt").read_text(encoding="utf-8")
            self.assertIn("Своя реплика", content)
            self.assertNotIn("Из анализа", content)
            self.assertIn("00:00:00,250", content)

    def test_writes_metadata_next_to_video(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.mp4"
            video.write_bytes(b"placeholder")
            clip = ClipRecord(
                title="Яркий момент",
                summary="Короткое описание для публикации.",
                tags=["смех", "финал"],
                start=0.0,
                end=5.0,
            )

            ExportService._write_metadata_sidecar(video, clip)

            target = video.with_suffix(".txt")
            self.assertTrue(target.is_file())
            content = target.read_text(encoding="utf-8")
            self.assertIn("Яркий момент", content)
            self.assertIn("Короткое описание", content)
            self.assertIn("#смех #финал", content)


if __name__ == "__main__":
    unittest.main()
