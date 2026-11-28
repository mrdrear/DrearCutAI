"""Unit tests for :mod:`drearcut.core.subtitles`.

The tests use only the standard library and the dependency-free domain models.
No Qt, OpenCV or ffmpeg installation is required.
"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from drearcut.core.models import (
    FaceBox,
    FrameSample,
    TranscriptSegment,
    TranscriptWord,
    TranscriptionResult,
)
from drearcut.core.subtitles import (
    STYLE_PRESETS,
    SubtitleCue,
    SubtitleRenderOptions,
    build_cues,
    build_subtitles,
    choose_position,
    format_ass_timestamp,
    format_srt_timestamp,
    preview_cues,
    render_ass,
    render_srt,
    wrap_text,
)


def make_transcription() -> TranscriptionResult:
    return TranscriptionResult(
        language="en",
        segments=[
            TranscriptSegment(
                start=10.0,
                end=12.4,
                text="Hello, world!",
                words=[
                    TranscriptWord(10.0, 10.4, "Hello,"),
                    TranscriptWord(10.4, 10.8, "world!"),
                    TranscriptWord(11.0, 11.5, "Again,"),
                    TranscriptWord(11.5, 12.0, "friend!"),
                ],
            ),
            TranscriptSegment(
                start=13.0,
                end=16.2,
                text="This is IMPORTANT and 42.",
                words=[
                    TranscriptWord(13.0, 13.3, "This"),
                    TranscriptWord(13.3, 13.6, "is"),
                    TranscriptWord(13.6, 14.2, "IMPORTANT"),
                    TranscriptWord(14.2, 14.6, "and"),
                    TranscriptWord(14.6, 15.1, "42."),
                ],
            ),
        ],
    )


def make_cues(**kwargs) -> list[SubtitleCue]:
    options = SubtitleRenderOptions(**kwargs)
    return build_cues(make_transcription(), 10.0, 16.2, options)


def make_cyrillic_transcription() -> TranscriptionResult:
    return TranscriptionResult(
        language="ru",
        segments=[
            TranscriptSegment(
                start=100.0,
                end=104.0,
                text="Привет, мир! Это тест.",
                words=[
                    TranscriptWord(100.0, 100.5, "Привет,"),
                    TranscriptWord(100.5, 101.0, "мир!"),
                    TranscriptWord(101.2, 101.5, "Это"),
                    TranscriptWord(101.5, 102.0, "тест."),
                ],
            )
        ],
    )


class SubtitleTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)

    def tearDown(self) -> None:
        self._temp.cleanup()

    # ------------------------------------------------------------------
    # Presets and options
    # ------------------------------------------------------------------
    def test_style_presets_and_default_options(self) -> None:
        self.assertTrue({"neon", "clean", "bold", "minimal"}.issubset(STYLE_PRESETS))
        neon = STYLE_PRESETS["neon"]
        self.assertIn("Arial", neon["font_names"])
        self.assertIn("Segoe UI", " ".join(neon["font_names"]))
        self.assertEqual(neon["primary_color"].upper(), "#FFFFFF")
        self.assertIn("#", neon["highlight_color"])
        self.assertLess(neon["back_alpha"], 255)
        self.assertIn(neon["border_style"], {1, 3})

        options = SubtitleRenderOptions()
        self.assertEqual(options.width, 1080)
        self.assertEqual(options.height, 1920)
        self.assertEqual(options.style, "neon")
        self.assertEqual(options.position, "auto")
        self.assertEqual(options.max_chars_per_line, 28)
        self.assertEqual(options.max_lines, 2)
        self.assertEqual(options.margin_v, 150)
        self.assertFalse(options.karaoke)
        self.assertTrue(options.highlight_keywords)
        self.assertIsNone(options.font_size)
        self.assertFalse(options.uppercase)
        self.assertTrue(options.safe_zones)

    def test_invalid_options_are_normalised(self) -> None:
        options = SubtitleRenderOptions(
            position="sideways", max_chars_per_line=0, max_lines=99, margin_v=-20
        )
        self.assertEqual(options.position, "auto")
        self.assertGreaterEqual(options.max_chars_per_line, 8)
        self.assertLessEqual(options.max_lines, 8)
        self.assertEqual(options.margin_v, 0)

    # ------------------------------------------------------------------
    # Cue building
    # ------------------------------------------------------------------
    def test_clip_relative_timing_and_word_times(self) -> None:
        cues = build_cues(make_transcription(), 10.0, 16.2)
        self.assertGreaterEqual(len(cues), 2)
        self.assertAlmostEqual(cues[0].start, 0.0, places=3)
        for cue in cues:
            self.assertGreater(cue.end, cue.start)
            self.assertGreaterEqual(cue.start, 0.0)
            self.assertLessEqual(cue.end, 6.2 + 1e-6)
            self.assertLessEqual(cue.start, 6.2 + 1e-6)
            for word in cue.words:
                self.assertGreaterEqual(word["start"], 0.0)
                self.assertLessEqual(word["end"], 6.2 + 1e-6)
                self.assertLessEqual(word["start"], word["end"])

        # Absolute times must not leak into the cue data.
        self.assertLess(cues[0].words[0]["start"], 1.0)
        self.assertEqual(build_cues(make_transcription(), 0.0, 5.0), [])

    def test_cues_never_overlap(self) -> None:
        transcription = TranscriptionResult(
            segments=[
                TranscriptSegment(
                    start=0.0,
                    end=5.0,
                    text="one two three four five six seven",
                ),
                TranscriptSegment(
                    start=3.5,
                    end=9.0,
                    text="eight nine ten eleven twelve",
                ),
                TranscriptSegment(
                    start=4.0,
                    end=6.0,
                    text="thirteen fourteen",
                    words=[
                        TranscriptWord(4.0, 4.4, "thirteen"),
                        TranscriptWord(4.4, 4.9, "fourteen"),
                    ],
                ),
            ]
        )
        cues = build_cues(transcription, 0.0, 10.0)
        self.assertGreaterEqual(len(cues), 2)
        for index, cue in enumerate(cues):
            self.assertGreaterEqual(cue.start, 0.0)
            self.assertLessEqual(cue.end, 10.0)
            self.assertLess(cue.start, cue.end)
            if index:
                self.assertLessEqual(cues[index - 1].end, cue.start + 1e-6)

    def test_long_text_splits_into_readable_cues(self) -> None:
        words = [
            "This",
            "is",
            "a",
            "long",
            "sentence",
            "that",
            "must",
            "be",
            "split",
            "into",
            "several",
            "readable",
            "subtitle",
            "cues.",
            "Another",
            "sentence",
            "follows",
            "right",
            "after",
            "it!",
        ]
        segment = TranscriptSegment(
            start=0.0,
            end=10.0,
            text=" ".join(words),
            words=[
                TranscriptWord(i * 0.45, i * 0.45 + 0.4, word)
                for i, word in enumerate(words)
            ],
        )
        cues = build_cues(TranscriptionResult(segments=[segment]), 0.0, 10.0)
        self.assertGreater(len(cues), 1)
        max_chars = 28 * 2
        for cue in cues:
            self.assertLessEqual(len(cue.text), max_chars)
            self.assertTrue(cue.text)
        self.assertEqual(" ".join(cue.text for cue in cues), " ".join(words))

    def test_missing_word_timestamps_are_synthesised(self) -> None:
        segment = TranscriptSegment(
            start=5.0,
            end=10.0,
            text="First sentence here. Second sentence follows.",
        )
        cues = build_cues(
            TranscriptionResult(segments=[segment]), 5.0, 10.0
        )
        self.assertGreaterEqual(len(cues), 1)
        self.assertEqual(
            " ".join(cue.text for cue in cues),
            "First sentence here. Second sentence follows.",
        )
        for cue in cues:
            self.assertTrue(cue.words)
            self.assertGreater(cue.end, cue.start)
            self.assertAlmostEqual(
                len(cue.words),
                len(cue.text.split()),
                delta=3,
            )
        for index, cue in enumerate(cues[1:], start=1):
            self.assertLessEqual(cues[index - 1].end, cue.start + 1e-6)

    def test_uppercase_option_applies_to_text_and_words(self) -> None:
        cues = make_cues(uppercase=True)
        self.assertTrue(cues)
        for cue in cues:
            self.assertEqual(cue.text, cue.text.upper())
            for word in cue.words:
                self.assertEqual(word["text"], word["text"].upper())

    # ------------------------------------------------------------------
    # Position selection
    # ------------------------------------------------------------------
    def test_position_defaults_to_bottom_without_faces(self) -> None:
        cues = make_cues()
        options = SubtitleRenderOptions()
        self.assertEqual(
            choose_position(cues, [], options, 10.0, 16.2),
            "bottom",
        )
        no_faces = [FrameSample(time=12.0, faces=[])]
        self.assertEqual(
            choose_position(cues, no_faces, options, 10.0, 16.2),
            "bottom",
        )

    def test_position_moves_up_for_lower_face(self) -> None:
        cues = make_cues()
        options = SubtitleRenderOptions()
        lower_face = [
            FrameSample(
                time=12.0,
                faces=[FaceBox(x=0.38, y=0.66, w=0.24, h=0.24, confidence=0.9)],
            )
        ]
        self.assertEqual(
            choose_position(cues, lower_face, options, 10.0, 16.2),
            "top",
        )
        upper_face = [
            FrameSample(
                time=12.0,
                faces=[FaceBox(x=0.38, y=0.10, w=0.24, h=0.20, confidence=0.9)],
            )
        ]
        self.assertEqual(
            choose_position(cues, upper_face, options, 10.0, 16.2),
            "bottom",
        )

    def test_explicit_position_is_always_honoured(self) -> None:
        cues = make_cues()
        lower_face = [
            FrameSample(
                time=12.0,
                faces=[FaceBox(x=0.38, y=0.70, w=0.24, h=0.24, confidence=0.9)],
            )
        ]
        bottom = SubtitleRenderOptions(position="bottom")
        self.assertEqual(choose_position(cues, lower_face, bottom, 10.0, 16.2), "bottom")
        top = SubtitleRenderOptions(position="top")
        self.assertEqual(choose_position(cues, [], top, 10.0, 16.2), "top")

    # ------------------------------------------------------------------
    # ASS rendering
    # ------------------------------------------------------------------
    def test_ass_has_valid_header_and_style(self) -> None:
        cues = make_cues()
        path = render_ass(
            cues,
            self.root / "subtitles.ass",
            SubtitleRenderOptions(),
            position="top",
            title="DrearCut test",
        )
        self.assertIsInstance(path, Path)
        self.assertTrue(path.is_file())
        content = path.read_text(encoding="utf-8")
        self.assertTrue(content.startswith("[Script Info]"))
        self.assertIn("ScriptType: v4.00+", content)
        self.assertIn("PlayResX: 1080", content)
        self.assertIn("PlayResY: 1920", content)
        self.assertIn("[V4+ Styles]", content)
        self.assertIn("Format: Name, Fontname, Fontsize", content)
        self.assertIn("[Events]", content)
        self.assertIn("Title: DrearCut test", content)
        self.assertIn("\\fad(", content)
        self.assertIn("Dialogue:", content)

        style_line = next(
            line for line in content.splitlines() if line.startswith("Style: ")
        )
        style_values = style_line[len("Style: ") :].split(",")
        self.assertEqual(len(style_values), 23)
        self.assertIn(style_values[1], {"Segoe UI Semibold", "Segoe UI", "Arial"})
        self.assertEqual(style_values[18], "8")  # top alignment

        dialogue_re = re.compile(
            r"^Dialogue: 0,\d+:\d{2}:\d{2}\.\d{2},\d+:\d{2}:\d{2}\.\d{2},"
        )
        dialogues = [
            line for line in content.splitlines() if line.startswith("Dialogue:")
        ]
        self.assertTrue(dialogues)
        for line in dialogues:
            self.assertRegex(line, dialogue_re)
            self.assertNotIn("\r", line)

    def test_ass_uses_clip_relative_dialogue_times(self) -> None:
        cues = build_cues(make_transcription(), 10.0, 16.2)
        path = render_ass(cues, self.root / "relative.ass", SubtitleRenderOptions())
        content = path.read_text(encoding="utf-8")
        starts = re.findall(r"^Dialogue: 0,(\d+:\d{2}:\d{2}\.\d{2}),", content, re.M)
        self.assertTrue(starts)
        self.assertTrue(starts[0].startswith("0:00:0"))
        for stamp in starts:
            hours, minutes, seconds = stamp.split(":")
            self.assertLess(int(hours), 1)
            self.assertLess(int(minutes), 1)
            self.assertLess(float(seconds), 7.0)

    def test_cyrillic_survives_utf8_roundtrip(self) -> None:
        cues = build_cues(make_cyrillic_transcription(), 100.0, 104.0)
        path = render_ass(cues, self.root / "russian.ass", SubtitleRenderOptions())
        content = path.read_text(encoding="utf-8")
        self.assertIn("Привет", content)
        self.assertIn("мир", content)
        self.assertIn("тест", content)
        # A byte-level UTF-8 read must also contain the text (no cp1251 output).
        raw = path.read_bytes()
        self.assertIn("Привет".encode("utf-8"), raw)

    def test_wrapping_and_fade_in_ass(self) -> None:
        cue = SubtitleCue(
            start=0.0,
            end=3.0,
            text="one two three four five six seven eight nine ten eleven twelve",
        )
        path = render_ass(
            [cue],
            self.root / "wrap.ass",
            SubtitleRenderOptions(max_chars_per_line=12, max_lines=2),
        )
        content = path.read_text(encoding="utf-8")
        dialogue = next(
            line for line in content.splitlines() if line.startswith("Dialogue:")
        )
        self.assertIn("\\N", dialogue)
        self.assertEqual(dialogue.count("\\N"), 1)
        self.assertIn("\\fad(", dialogue)

    def test_keyword_highlighting_can_be_disabled(self) -> None:
        cue = SubtitleCue(start=0.0, end=2.0, text="This is IMPORTANT and 42!")
        highlighted = render_ass(
            [cue], self.root / "highlight.ass", SubtitleRenderOptions()
        ).read_text(encoding="utf-8")
        dialogue = next(
            line for line in highlighted.splitlines() if line.startswith("Dialogue:")
        )
        self.assertIn("\\1c", dialogue)
        self.assertIn("IMPORTANT", dialogue)
        self.assertIn("42!", dialogue)

        plain = render_ass(
            [cue],
            self.root / "plain.ass",
            SubtitleRenderOptions(highlight_keywords=False),
        ).read_text(encoding="utf-8")
        self.assertNotIn("\\1c", plain)

    def test_ass_special_characters_are_escaped(self) -> None:
        cue = SubtitleCue(
            start=0.0,
            end=2.0,
            text="Hello {world} and \\ path\nsecond line",
        )
        content = render_ass(
            [cue],
            self.root / "escape.ass",
            SubtitleRenderOptions(safe_zones=False),
        ).read_text(encoding="utf-8")
        self.assertNotIn("{world}", content)
        self.assertIn("\\{world\\}", content)
        dialogues = [
            line for line in content.splitlines() if line.startswith("Dialogue:")
        ]
        self.assertEqual(len(dialogues), 1)
        self.assertNotIn("\n", dialogues[0])

    def test_karaoke_tags_and_word_timings(self) -> None:
        cue = SubtitleCue(
            start=0.0,
            end=1.2,
            text="one two three",
            words=[
                {"start": 0.0, "end": 0.4, "text": "one"},
                {"start": 0.4, "end": 0.8, "text": "two"},
                {"start": 0.8, "end": 1.2, "text": "three"},
            ],
        )
        karaoke = render_ass(
            [cue],
            self.root / "karaoke.ass",
            SubtitleRenderOptions(karaoke=True),
        ).read_text(encoding="utf-8")
        dialogue = next(
            line for line in karaoke.splitlines() if line.startswith("Dialogue:")
        )
        timings = [int(value) for value in re.findall(r"\\k(\d+)", dialogue)]
        self.assertEqual(len(timings), 3)
        self.assertTrue(all(value > 0 for value in timings))
        self.assertAlmostEqual(sum(timings), 120, delta=2)

        clean = render_ass(
            [cue],
            self.root / "clean.ass",
            SubtitleRenderOptions(karaoke=False),
        ).read_text(encoding="utf-8")
        self.assertNotIn("\\k", clean)

    def test_empty_transcript_is_robust(self) -> None:
        empty = TranscriptionResult()
        self.assertEqual(build_cues(empty, 0.0, 10.0), [])
        self.assertEqual(preview_cues(empty, 0.0, 10.0), [])
        self.assertEqual(choose_position([], [], SubtitleRenderOptions(), 0.0, 10.0), "bottom")

        ass_path = render_ass([], self.root / "empty.ass", SubtitleRenderOptions())
        ass_text = ass_path.read_text(encoding="utf-8")
        self.assertIn("[Script Info]", ass_text)
        self.assertNotIn("Dialogue:", ass_text)

        srt_path = render_srt([], self.root / "empty.srt")
        self.assertEqual(srt_path.read_text(encoding="utf-8"), "")

        built = build_subtitles(
            empty, 0.0, 10.0, self.root / "empty-built.ass", SubtitleRenderOptions()
        )
        self.assertTrue(built.is_file())
        self.assertNotIn("Dialogue:", built.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # SRT, preview, high-level
    # ------------------------------------------------------------------
    def test_srt_generation(self) -> None:
        cues = [
            SubtitleCue(start=0.0, end=1.5, text="Hello"),
            SubtitleCue(start=1.5, end=3.0, text="Привет, мир"),
        ]
        path = render_srt(cues, self.root / "subtitles.srt")
        content = path.read_text(encoding="utf-8")
        self.assertIn("1\n00:00:00,000 --> 00:00:01,500\nHello", content)
        self.assertIn("2\n00:00:01,500 --> 00:00:03,000\nПривет, мир", content)
        self.assertIn("Привет".encode("utf-8"), path.read_bytes())
        self.assertTrue(content.endswith("\n"))

    def test_preview_cues_shape(self) -> None:
        preview = preview_cues(make_transcription(), 10.0, 16.2)
        self.assertTrue(preview)
        for item in preview:
            self.assertEqual(set(item), {"start", "end", "text", "words"})
            self.assertIsInstance(item["start"], float)
            self.assertIsInstance(item["end"], float)
            self.assertIsInstance(item["text"], str)
            for word in item["words"]:
                self.assertEqual(set(word), {"start", "end", "text"})

    def test_build_subtitles_selects_position_and_formats(self) -> None:
        lower_face = [
            FrameSample(
                time=12.0,
                faces=[FaceBox(x=0.38, y=0.70, w=0.24, h=0.24, confidence=0.9)],
            )
        ]
        ass_path = build_subtitles(
            make_transcription(),
            10.0,
            16.2,
            self.root / "built.ass",
            SubtitleRenderOptions(),
            frame_samples=lower_face,
            fmt="ass",
        )
        content = ass_path.read_text(encoding="utf-8")
        style_line = next(
            line for line in content.splitlines() if line.startswith("Style: ")
        )
        self.assertEqual(style_line[len("Style: ") :].split(",")[18], "8")

        srt_path = build_subtitles(
            make_transcription(),
            10.0,
            16.2,
            self.root / "built.srt",
            SubtitleRenderOptions(),
            frame_samples=[],
            fmt="srt",
        )
        self.assertTrue(srt_path.is_file())
        self.assertIn("-->", srt_path.read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            build_subtitles(
                make_transcription(),
                10.0,
                16.2,
                self.root / "bad.vtt",
                fmt="vtt",
            )

    # ------------------------------------------------------------------
    # Small helpers and serialisation
    # ------------------------------------------------------------------
    def test_subtitle_cue_to_dict(self) -> None:
        cue = SubtitleCue(
            start=1.25,
            end=2.5,
            text="Hello",
            words=[{"start": 1.25, "end": 2.5, "text": "Hello"}],
        )
        data = cue.to_dict()
        self.assertEqual(
            set(data), {"start", "end", "text", "words", "speaker"}
        )
        self.assertEqual(data["text"], "Hello")
        self.assertEqual(data["speaker"], "")
        self.assertEqual(data["words"][0]["text"], "Hello")
        self.assertAlmostEqual(cue.duration, 1.25)

    def test_timestamp_and_wrap_helpers(self) -> None:
        self.assertEqual(format_ass_timestamp(3661.239), "1:01:01.24")
        self.assertEqual(format_ass_timestamp(-5), "0:00:00.00")
        self.assertEqual(format_srt_timestamp(1.5), "00:00:01,500")
        wrapped = wrap_text("one two three four five", 9, 2)
        lines = wrapped.split("\n")
        self.assertLessEqual(len(lines), 2)
        self.assertEqual(" ".join(lines), "one two three four five")


if __name__ == "__main__":
    unittest.main()
