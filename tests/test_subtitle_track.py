"""Edited subtitle track import, export and shifting tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from drearcut.core.subtitle_track import (
    format_time_text,
    load_cues,
    parse_ass,
    parse_srt,
    parse_time_text,
    shift_cues,
    write_cues,
)
from drearcut.core.subtitles import SubtitleCue

SRT_SAMPLE = """1
00:00:01,000 --> 00:00:02,500
Привет, мир

2
00:01:03.250 --> 00:01:05,000
Вторая <i>реплика</i>
на двух строках
"""

ASS_SAMPLE = """[Script Info]
Title: Test
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize
Style: Default,Arial,48

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,{\\i1}Привет,{\\i0} мир\\Nвторая строка
Comment: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,ignored
"""


class SubtitleTimeTest(unittest.TestCase):
    def test_format_and_parse_roundtrip(self) -> None:
        for seconds in (0.0, 1.25, 61.07, 3599.99):
            text = format_time_text(seconds)
            self.assertAlmostEqual(parse_time_text(text), seconds, places=2)

    def test_parse_variants(self) -> None:
        self.assertAlmostEqual(parse_time_text("5.25"), 5.25)
        self.assertAlmostEqual(parse_time_text("0:05,250"), 5.25)
        self.assertAlmostEqual(parse_time_text("1:02:03.5"), 3723.5)
        with self.assertRaises(ValueError):
            parse_time_text("abc")

    def test_format_negative_is_zero(self) -> None:
        self.assertEqual(format_time_text(-4), "0:00.00")


class SubtitleParsingTest(unittest.TestCase):
    def test_parse_srt(self) -> None:
        cues = parse_srt(SRT_SAMPLE)
        self.assertEqual(len(cues), 2)
        self.assertAlmostEqual(cues[0].start, 1.0)
        self.assertAlmostEqual(cues[0].end, 2.5)
        self.assertEqual(cues[0].text, "Привет, мир")
        self.assertAlmostEqual(cues[1].start, 63.25)
        self.assertEqual(cues[1].text, "Вторая реплика\nна двух строках")

    def test_parse_ass(self) -> None:
        cues = parse_ass(ASS_SAMPLE)
        self.assertEqual(len(cues), 1)
        self.assertAlmostEqual(cues[0].start, 1.0)
        self.assertAlmostEqual(cues[0].end, 2.5)
        self.assertEqual(cues[0].text, "Привет, мир\nвторая строка")

    def test_srt_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "track.srt"
            cues = [
                SubtitleCue(start=0.5, end=1.75, text="Первая"),
                SubtitleCue(start=2.0, end=3.25, text="Вторая\nстрока"),
            ]
            write_cues(cues, target)
            loaded = load_cues(target)
            self.assertEqual(len(loaded), 2)
            self.assertAlmostEqual(loaded[0].start, 0.5)
            self.assertEqual(loaded[1].text, "Вторая\nстрока")

    def test_ass_export_and_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "track.ass"
            cues = [SubtitleCue(start=1.0, end=2.0, text="Реплика")]
            write_cues(cues, target)
            loaded = load_cues(target)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].text, "Реплика")

    def test_unknown_extension(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "track.vtt"
            target.write_text("WEBVTT", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cues(target)


class SubtitleShiftTest(unittest.TestCase):
    def test_shift_and_clamp(self) -> None:
        cues = [
            SubtitleCue(start=0.5, end=1.5, text="Первая"),
            SubtitleCue(start=2.0, end=3.0, text="Вторая"),
        ]
        shifted = shift_cues(cues, 0.75, duration=3.5)
        self.assertAlmostEqual(shifted[0].start, 1.25)
        self.assertAlmostEqual(shifted[1].end, 3.5)

    def test_negative_shift_drops_cues_before_zero(self) -> None:
        cues = [
            SubtitleCue(start=0.2, end=0.9, text="Рано"),
            SubtitleCue(start=2.0, end=3.0, text="Позже"),
        ]
        shifted = shift_cues(cues, -1.0, duration=3.0)
        self.assertEqual(len(shifted), 1)
        self.assertEqual(shifted[0].text, "Позже")
        self.assertAlmostEqual(shifted[0].start, 1.0)


if __name__ == "__main__":
    unittest.main()
