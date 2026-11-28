"""Content tools: overlays, hooks, logo, covers and streamer composition."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from drearcut.core.content import (
    BrandKit,
    OverlayPlan,
    build_overlay_ass,
    load_logo,
    make_cover,
    mix_music,
    overlay_logo,
    streamer_frame,
    variant_hook_texts,
)
from drearcut.core.exporter import ExportService
from drearcut.core.models import (
    ClipRecord,
    ExportOptions,
    ProjectRecord,
    TranscriptSegment,
    TranscriptWord,
    TranscriptionResult,
)
from drearcut.paths import find_ffmpeg
from drearcut.core.subtitles import SubtitleCue, SubtitleRenderOptions, render_ass, render_srt
from drearcut.core.tracking import FacecamRegion


class OverlayTest(unittest.TestCase):
    def test_ass_contains_hook_cta_and_handle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "overlay.ass"
            plan = OverlayPlan(
                width=540,
                height=960,
                hook_text="Этот момент взорвал чат",
                hook_duration=2.5,
                cta_text="Подпишись",
                cta_duration=2.0,
                handle="mrdrear",
                accent="#8B5CF6",
            )
            path = build_overlay_ass(target, plan, 10.0)
            assert path is not None
            text = path.read_text(encoding="utf-8")
            self.assertIn("PlayResX: 540", text)
            self.assertIn("Style: Hook", text)
            self.assertIn("Этот момент взорвал чат", text)
            self.assertIn("Подпишись", text)
            self.assertIn("@mrdrear", text)
            self.assertIn("Dialogue:", text)

    def test_empty_plan_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(
                build_overlay_ass(Path(tmp) / "x.ass", OverlayPlan(), 5.0)
            )

    def test_variant_hooks_are_distinct(self) -> None:
        clip = ClipRecord(
            title="Заголовок",
            summary="Первое предложение. Второе предложение.",
            transcript="Текст речи",
        )
        variants = variant_hook_texts(clip, 3)
        self.assertEqual(len(variants), 3)
        self.assertEqual(len(set(variants)), 3)
        self.assertIn("Заголовок", variants[0])


class LogoAndCoverTest(unittest.TestCase):
    def test_logo_is_composited(self) -> None:
        frame = np.zeros((240, 180, 3), dtype=np.uint8)
        logo = np.zeros((30, 20, 4), dtype=np.uint8)
        logo[:, :, 2] = 255
        logo[:, :, 3] = 255
        overlay_logo(frame, logo, position="top_right", opacity=1.0, margin=0)
        self.assertGreater(int(frame[0:30, 160:180, 2].max()), 200)
        self.assertEqual(int(frame[100, 100, 2]), 0)

    def test_cover_is_written(self) -> None:
        frame = np.full((360, 640, 3), 40, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "cover.jpg"
            make_cover(
                frame,
                target,
                title="Заголовок обложки",
                handle="mrdrear",
                accent="#8B5CF6",
                width=540,
                height=960,
            )
            self.assertTrue(target.is_file())
            image = cv2.imread(str(target))
            self.assertEqual(image.shape[:2], (960, 540))

    def test_brand_kit_defaults(self) -> None:
        class Settings:
            def get(self, key, default=None):
                return default

        kit = BrandKit.from_settings(Settings())
        self.assertEqual(kit.accent, "#8B5CF6")
        self.assertEqual(kit.logo_position, "top_right")


class StreamerTest(unittest.TestCase):
    def test_streamer_layout_puts_camera_below(self) -> None:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        frame[:, :] = (0, 0, 200)
        frame[20:180, 480:620] = (200, 0, 0)
        region = FacecamRegion(x=0.72, y=0.04, w=0.25, h=0.45)
        result = streamer_frame(frame, region, 540, 960, accent="#8B5CF6")
        self.assertEqual(result.shape, (960, 540, 3))
        self.assertGreater(int(result[100, 100, 2]), 150)
        self.assertGreater(int(result[850, 300, 0]), 150)

    def test_streamer_without_facecam_falls_back_to_fit(self) -> None:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        result = streamer_frame(frame, None, 540, 960)
        self.assertEqual(result.shape, (960, 540, 3))


class SpeakerSubtitleTest(unittest.TestCase):
    def test_build_cues_preserves_speakers(self) -> None:
        from drearcut.core.subtitles import build_cues

        transcription = TranscriptionResult(
            segments=[
                TranscriptSegment(
                    start=0.0,
                    end=1.0,
                    text="Привет",
                    speaker="S1",
                    words=[TranscriptWord(0.0, 1.0, "Привет")],
                ),
                TranscriptSegment(
                    start=1.1,
                    end=2.0,
                    text="Ответ",
                    speaker="S2",
                    words=[TranscriptWord(1.1, 2.0, "Ответ")],
                ),
            ]
        )
        cues = build_cues(transcription, 0.0, 2.0)
        self.assertEqual([cue.speaker for cue in cues], ["S1", "S2"])

    def test_ass_and_srt_include_speaker_labels(self) -> None:
        cue = SubtitleCue(start=0.0, end=1.5, text="Привет", speaker="S1")
        options = SubtitleRenderOptions(
            width=1080, height=1920, speaker_labels=True
        )
        with tempfile.TemporaryDirectory() as tmp:
            ass = Path(tmp) / "subs.ass"
            render_ass([cue], ass, options)
            self.assertIn("S1", ass.read_text(encoding="utf-8"))
            srt = Path(tmp) / "subs.srt"
            render_srt([cue], srt)
            self.assertIn("S1: Привет", srt.read_text(encoding="utf-8"))


class ExportContentPlanTest(unittest.TestCase):
    def test_variant_paths_get_a_suffix(self) -> None:
        service = ExportService.__new__(ExportService)
        project = ProjectRecord(name="Project", source_path="x.mp4")
        clip = ClipRecord(title="Clip", start=0, end=5)
        options = ExportOptions()
        with tempfile.TemporaryDirectory() as tmp:
            first = service._resolve_output_path(
                Path(tmp), project, clip, options, 0, 0
            )
            second = service._resolve_output_path(
                Path(tmp), project, clip, options, 0, 1
            )
            self.assertNotEqual(first.name, second.name)
            self.assertIn("_v2", second.name)

    def test_overlay_plan_uses_variant_hook(self) -> None:
        service = ExportService.__new__(ExportService)
        clip = ClipRecord(
            title="Первый хук",
            summary="Второй хук. Дальше текст.",
            start=0,
            end=10,
        )
        options = ExportOptions(
            hook_enabled=True,
            hook_duration=2.0,
            cta_enabled=True,
            cta_text="Подпишись",
            cta_duration=1.0,
        )
        first = service._overlay_plan(clip, options, 540, 960, 10.0, 0, 2)
        second = service._overlay_plan(clip, options, 540, 960, 10.0, 1, 2)
        self.assertEqual(first.hook_text, "Первый хук")
        self.assertNotEqual(second.hook_text, first.hook_text)
        self.assertEqual(first.cta_text, "Подпишись")
        self.assertEqual(first.hook_duration, 2.0)


class MusicMixTest(unittest.TestCase):
    def test_music_is_mixed_with_voice(self) -> None:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            self.skipTest("FFmpeg is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "voice.mp4"
            music = Path(tmp) / "music.wav"
            output = Path(tmp) / "mixed.mp4"
            base = [
                str(ffmpeg),
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
            ]
            import subprocess

            subprocess.run(
                base
                + [
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=320x240:rate=25:duration=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=220:sample_rate=48000:duration=1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(video),
                ],
                check=True,
            )
            subprocess.run(
                base
                + [
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=330:sample_rate=48000:duration=0.5",
                    "-c:a",
                    "pcm_s16le",
                    str(music),
                ],
                check=True,
            )
            mix_music(video, music, output, volume=0.2, ducking=True)
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 1024)


if __name__ == "__main__":
    unittest.main()
