"""Local speaker diarization pilot tests."""

from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from drearcut.core.diarization import diarize_transcription, speaker_count
from drearcut.core.models import (
    TranscriptSegment,
    TranscriptWord,
    TranscriptionResult,
)


def write_alternating_tones(path: Path) -> TranscriptionResult:
    sample_rate = 16000
    segments = []
    chunks = []
    for index, frequency in enumerate((180, 420, 180, 420, 180, 420)):
        start = index * 1.2
        samples = np.arange(int(sample_rate * 1.2)) / sample_rate
        tone = (0.35 * np.sin(2 * np.pi * frequency * samples) * 32767).astype(
            np.int16
        )
        chunks.append(tone)
        word = TranscriptWord(
            start=start, end=start + 1.0, text=f"word{index}", probability=1.0
        )
        segments.append(
            TranscriptSegment(
                start=start,
                end=start + 1.0,
                text=f"word{index}",
                words=[word],
            )
        )
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(np.concatenate(chunks).tobytes())
    return TranscriptionResult(segments=segments, duration=7.2)


class DiarizationTest(unittest.TestCase):
    def test_two_alternating_voices_are_labelled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "voices.wav"
            transcription = write_alternating_tones(audio)
            result = diarize_transcription(audio, transcription)
            speakers = {segment.speaker for segment in result.segments}
            self.assertEqual(speakers, {"S1", "S2"})
            self.assertEqual(len(result.segments), 6)

    def test_speaker_count_uses_clip_range(self) -> None:
        segments = [
            TranscriptSegment(start=0, end=2, text="a", speaker="S1"),
            TranscriptSegment(start=3, end=5, text="b", speaker="S2"),
            TranscriptSegment(start=10, end=12, text="c", speaker="S3"),
        ]
        self.assertEqual(speaker_count(segments, 0.0, 6.0), 2)
        self.assertEqual(speaker_count(segments, 0.0, 20.0), 3)

    def test_missing_audio_returns_original(self) -> None:
        transcription = TranscriptionResult(
            segments=[
                TranscriptSegment(start=0, end=1, text="hello"),
                TranscriptSegment(start=1.2, end=2.4, text="world"),
            ]
        )
        result = diarize_transcription("missing.wav", transcription)
        self.assertIs(result, transcription)


if __name__ == "__main__":
    unittest.main()
