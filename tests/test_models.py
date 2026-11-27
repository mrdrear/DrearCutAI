"""Regression tests for JSON round-tripping of analysis models.

Saved projects store the full analysis bundle as JSON.  Restoring nested
objects (transcript words, clips, frames) must yield real dataclasses, not raw
dictionaries, otherwise subtitle rendering and crop tracking silently fail.
"""

from __future__ import annotations

import json
import unittest

from drearcut.core.models import (
    AnalysisBundle,
    AudioEvent,
    AudioTimeline,
    FaceBox,
    FrameSample,
    MediaInfo,
    SceneBoundary,
    TranscriptSegment,
    TranscriptWord,
    TranscriptionResult,
    VisualTimeline,
)


class ModelsRoundTripTest(unittest.TestCase):
    def test_transcription_from_dict_restores_segments_and_words(self) -> None:
        payload = {
            "language": "ru",
            "language_probability": 0.98,
            "model": "small",
            "device": "cpu",
            "compute_type": "int8",
            "duration": 42.0,
            "segments": [
                {
                    "start": 1.0,
                    "end": 2.5,
                    "text": "Привет мир.",
                    "speaker": "SPEAKER_00",
                    "no_speech_probability": 0.01,
                    "words": [
                        {"start": 1.0, "end": 1.4, "text": "Привет", "probability": 0.9},
                        {"start": 1.5, "end": 2.5, "text": "мир.", "probability": 0.8},
                    ],
                }
            ],
        }
        result = TranscriptionResult.from_dict(payload)
        self.assertEqual(result.language, "ru")
        self.assertEqual(len(result.segments), 1)
        segment = result.segments[0]
        self.assertIsInstance(segment, TranscriptSegment)
        self.assertIsInstance(segment.words[0], TranscriptWord)
        self.assertEqual(segment.words[1].text, "мир.")
        self.assertEqual(segment.full_text if hasattr(segment, "full_text") else result.full_text, "Привет мир.")

    def test_visual_and_audio_timelines_restore_nested_objects(self) -> None:
        timeline = VisualTimeline(
            samples=[FrameSample(time=1.0, faces=[FaceBox(x=0.2, y=0.3)], saliency_x=0.4)],
            scenes=[SceneBoundary(start=0.0, end=5.0, score=0.7)],
            analyzed_seconds=5.0,
            sample_fps=2.0,
        )
        restored = VisualTimeline.from_dict(json.loads(json.dumps(timeline.to_dict())))
        self.assertIsInstance(restored.samples[0], FrameSample)
        self.assertIsInstance(restored.samples[0].faces[0], FaceBox)
        self.assertAlmostEqual(restored.samples[0].faces[0].x, 0.2)
        self.assertIsInstance(restored.scenes[0], SceneBoundary)

        audio = AudioTimeline(
            events=[AudioEvent(start=0.5, end=1.5, kind="laughter", strength=0.8)],
            duration=10.0,
        )
        restored_audio = AudioTimeline.from_dict(json.loads(json.dumps(audio.to_dict())))
        self.assertIsInstance(restored_audio.events[0], AudioEvent)
        self.assertEqual(restored_audio.events[0].kind, "laughter")

    def test_analysis_bundle_round_trip_keeps_typed_transcript(self) -> None:
        bundle = AnalysisBundle(
            media=MediaInfo(path="video.mp4", duration=60.0, has_audio=True),
            transcription=TranscriptionResult(
                language="ru",
                segments=[
                    TranscriptSegment(
                        start=0.0,
                        end=4.0,
                        text="Тестовая фраза.",
                        words=[TranscriptWord(start=0.0, end=2.0, text="Тестовая")],
                    )
                ],
            ),
        )
        restored = AnalysisBundle.from_dict(json.loads(bundle.to_json()))
        self.assertIsInstance(restored.transcription.segments[0], TranscriptSegment)
        self.assertIsInstance(restored.transcription.segments[0].words[0], TranscriptWord)
        self.assertEqual(restored.transcription.full_text, "Тестовая фраза.")


class RussianPluralTest(unittest.TestCase):
    def test_clip_count_text(self) -> None:
        from drearcut.core.models import clip_count_text, plural_ru

        cases = {
            0: "0 клипов",
            1: "1 клип",
            2: "2 клипа",
            4: "4 клипа",
            5: "5 клипов",
            11: "11 клипов",
            21: "21 клип",
            22: "22 клипа",
            25: "25 клипов",
            111: "111 клипов",
            121: "121 клип",
        }
        for count, expected in cases.items():
            self.assertEqual(clip_count_text(count), expected)
        self.assertEqual(
            plural_ru(3, "проект", "проекта", "проектов"), "проекта"
        )


if __name__ == "__main__":
    unittest.main()
