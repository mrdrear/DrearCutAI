"""Tests for the FFmpeg media service and acoustic event analysis."""

from __future__ import annotations

import math
import shutil
import struct
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from drearcut.core.audio_analysis import (  # noqa: E402
    analyze_audio,
    analyze_samples,
    event_salience,
)
from drearcut.core.media import MediaService  # noqa: E402
from drearcut.errors import (  # noqa: E402
    CancelledError,
    FFmpegNotFoundError,
    MediaError,
)
from drearcut.core.models import AudioTimeline  # noqa: E402

SAMPLE_RATE = 16000
DURATION = 8.0


# ---------------------------------------------------------------------------
# Signal / file helpers
# ---------------------------------------------------------------------------


def build_demo_signal(
    sample_rate: int = SAMPLE_RATE, duration: float = DURATION
) -> np.ndarray:
    """A deterministic signal with a loud burst, laugh-like AM and speech-like AM."""
    rng = np.random.default_rng(20261127)
    count = int(round(sample_rate * duration))
    times = np.arange(count, dtype=np.float64) / sample_rate
    signal = np.zeros(count, dtype=np.float64)

    burst = (times >= 1.0) & (times < 2.0)
    signal[burst] += 0.6 * np.sin(2.0 * np.pi * 440.0 * times[burst])

    laugh = (times >= 2.8) & (times < 4.8)
    laugh_t = times[laugh]
    carrier = (
        0.22 * np.sin(2.0 * np.pi * 300.0 * laugh_t)
        + 0.14 * np.sin(2.0 * np.pi * 600.0 * laugh_t)
        + 0.09 * np.sin(2.0 * np.pi * 1200.0 * laugh_t)
        + 0.06 * np.sin(2.0 * np.pi * 2400.0 * laugh_t)
        + 0.08 * rng.standard_normal(laugh_t.size)
    )
    laugh_envelope = 0.18 + 0.42 * (
        0.5 + 0.5 * np.sin(2.0 * np.pi * 5.5 * laugh_t)
    )
    signal[laugh] += carrier * laugh_envelope

    speech = (times >= 5.4) & (times < 7.0)
    speech_t = times[speech]
    speech_envelope = 0.08 + 0.16 * (
        0.5 - 0.5 * np.cos(2.0 * np.pi * 1.2 * speech_t)
    )
    signal[speech] += rng.standard_normal(speech_t.size) * speech_envelope

    return np.clip(signal, -1.0, 1.0).astype(np.float32)


def write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    pcm = np.clip(mono, -1.0, 1.0)
    encoded = np.round(pcm * 32767.0).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(encoded.tobytes())
    return path


def write_float_wav(
    path: Path, samples: np.ndarray, sample_rate: int, channels: int = 1
) -> Path:
    """Write WAVE_FORMAT_IEEE_FLOAT without third-party libraries."""
    array = np.asarray(samples, dtype="<f4")
    if channels > 1:
        array = array.reshape(-1, channels)
    data = array.astype("<f4", copy=False).tobytes()
    block_align = channels * 4
    byte_rate = sample_rate * block_align
    fmt = struct.pack(
        "<HHIIHH",
        3,  # WAVE_FORMAT_IEEE_FLOAT
        channels,
        sample_rate,
        byte_rate,
        block_align,
        32,
    )
    payload = (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt))
        + fmt
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def overlapping_events(
    timeline: AudioTimeline, kind: str, start: float, end: float
) -> list:
    matches = []
    for event in timeline.events:
        if event.kind != kind:
            continue
        overlap = min(event.end, end) - max(event.start, start)
        if overlap >= 0.05:
            matches.append(event)
    return matches


def make_test_avi(path: Path) -> bool:
    """Create a tiny MJPEG AVI with OpenCV; return False if unavailable."""
    import cv2

    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120)
    )
    if not writer.isOpened():
        writer.release()
        return False
    try:
        for index in range(10):
            frame = np.full((120, 160, 3), index * 18, dtype=np.uint8)
            cv2.putText(
                frame,
                str(index),
                (12, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 255),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0


# ---------------------------------------------------------------------------
# Audio analysis tests
# ---------------------------------------------------------------------------


class AudioAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temp = tempfile.TemporaryDirectory(prefix="drearcut_audio_")
        cls.root = Path(cls._temp.name)
        cls.signal = build_demo_signal()
        cls.wav_path = write_pcm16_wav(
            cls.root / "Тест аудио с пробелами.wav", cls.signal, SAMPLE_RATE
        )
        cls.timeline = analyze_samples(cls.signal, SAMPLE_RATE)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    def test_timeline_shape_and_statistics(self) -> None:
        timeline = self.timeline
        self.assertIsInstance(timeline, AudioTimeline)
        self.assertAlmostEqual(timeline.duration, DURATION, places=2)
        self.assertGreater(timeline.peak_dbfs, -100.0)
        self.assertLessEqual(timeline.peak_dbfs, 6.0)
        self.assertGreater(timeline.integrated_lufs, -100.0)
        self.assertTrue(timeline.notes)
        self.assertTrue(
            any("эвристик" in note.lower() for note in timeline.notes),
            "timeline notes must explain the heuristic nature",
        )
        known_kinds = {
            "loud_reaction",
            "silence",
            "speech_dynamic",
            "laughter",
            "scream",
            "audio_change",
        }
        self.assertGreater(len(timeline.events), 3)
        self.assertLess(len(timeline.events), 40, "events must not be per-frame noise")
        previous_start = -1.0
        for event in timeline.events:
            self.assertIn(event.kind, known_kinds)
            self.assertGreaterEqual(event.start, 0.0)
            self.assertLessEqual(event.end, timeline.duration + 1e-6)
            self.assertGreater(event.end, event.start)
            self.assertGreaterEqual(event.start, previous_start)
            previous_start = event.start
            self.assertGreaterEqual(event.strength, 0.0)
            self.assertLessEqual(event.strength, 1.0)
            self.assertTrue(event.label)
            confidence = event.details.get("confidence")
            if confidence is not None:
                self.assertGreaterEqual(float(confidence), 0.0)
                self.assertLessEqual(float(confidence), 1.0)

    def test_loud_burst_is_detected(self) -> None:
        matches = overlapping_events(self.timeline, "loud_reaction", 1.0, 2.0)
        self.assertTrue(matches, "the 440 Hz burst should be a loud reaction")
        event = matches[0]
        self.assertLess(event.start, 1.15)
        self.assertGreater(event.end, 1.8)
        self.assertGreater(event.details.get("peak_dbfs", -100.0), -30.0)

    def test_silence_is_detected(self) -> None:
        self.assertTrue(overlapping_events(self.timeline, "silence", 0.2, 0.8))
        self.assertTrue(overlapping_events(self.timeline, "silence", 2.2, 2.6))
        self.assertTrue(overlapping_events(self.timeline, "silence", 7.2, 7.9))

    def test_laughter_is_only_possible(self) -> None:
        matches = overlapping_events(self.timeline, "laughter", 3.0, 4.5)
        self.assertTrue(matches, "5.5 Hz modulated noise should be flagged")
        event = matches[0]
        self.assertIn("озможн", event.label)
        self.assertTrue(event.details.get("possible"))
        self.assertGreater(event.details.get("modulation_hz", 0.0), 3.0)
        self.assertLess(event.details.get("modulation_hz", 99.0), 9.0)
        self.assertGreaterEqual(event.details.get("confidence", 0.0), 0.55)

    def test_speech_dynamics_are_detected(self) -> None:
        matches = overlapping_events(self.timeline, "speech_dynamic", 5.5, 6.8)
        self.assertTrue(matches, "dynamic speech-like audio should be detected")
        event = matches[0]
        self.assertGreater(event.strength, 0.30)

    def test_analyze_audio_reads_wav_with_unicode_path(self) -> None:
        progress: list[float] = []
        timeline = analyze_audio(self.wav_path, progress=progress.append)
        self.assertAlmostEqual(timeline.duration, DURATION, places=2)
        self.assertTrue(timeline.events)
        self.assertEqual(progress[0], 0.0)
        self.assertAlmostEqual(progress[-1], 1.0, places=6)
        self.assertLessEqual(len(progress), 30)
        self.assertTrue(
            all(0.0 <= value <= 1.0 for value in progress),
            "progress values must stay in 0..1",
        )

    def test_analyze_audio_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            analyze_audio(self.root / "нет такого файла.wav")

    def test_progress_is_bounded_and_monotonic(self) -> None:
        progress: list[float] = []
        analyze_samples(self.signal, SAMPLE_RATE, progress=progress.append)
        self.assertGreaterEqual(len(progress), 2)
        self.assertLessEqual(len(progress), 30)
        self.assertEqual(progress[0], 0.0)
        self.assertAlmostEqual(progress[-1], 1.0, places=6)
        for previous, current in zip(progress, progress[1:]):
            self.assertGreaterEqual(current + 1e-9, previous)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in progress))

    def test_cancellation_before_work(self) -> None:
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(CancelledError):
            analyze_samples(self.signal, SAMPLE_RATE, cancel=cancel)
        with self.assertRaises(CancelledError):
            analyze_audio(self.wav_path, cancel=cancel)

    def test_cancellation_during_work(self) -> None:
        cancel = threading.Event()

        def on_progress(value: float) -> None:
            if value >= 0.1:
                cancel.set()

        with self.assertRaises(CancelledError):
            analyze_samples(
                self.signal,
                SAMPLE_RATE,
                progress=on_progress,
                cancel=cancel,
            )

    def test_short_silent_empty_and_non_finite_input(self) -> None:
        short = analyze_samples(np.zeros(int(SAMPLE_RATE * 0.01)), SAMPLE_RATE)
        self.assertAlmostEqual(short.duration, 0.01, places=3)
        self.assertEqual(short.events, [])

        empty = analyze_samples(np.zeros(0, dtype=np.float32), SAMPLE_RATE)
        self.assertEqual(empty.duration, 0.0)
        self.assertEqual(empty.events, [])
        self.assertEqual(empty.peak_dbfs, -100.0)
        self.assertTrue(empty.notes)

        silence = analyze_samples(np.zeros(SAMPLE_RATE * 2, dtype=np.float32), SAMPLE_RATE)
        self.assertTrue(silence.events)
        self.assertEqual(silence.events[0].kind, "silence")
        self.assertAlmostEqual(silence.events[0].start, 0.0, places=2)
        self.assertAlmostEqual(silence.events[0].end, 2.0, places=2)
        self.assertEqual(silence.peak_dbfs, -100.0)
        self.assertEqual(silence.integrated_lufs, -100.0)

        broken = np.array(
            [np.nan, np.inf, -np.inf, 0.2, -0.2, 0.1, -0.1, 0.0],
            dtype=np.float32,
        )
        timeline = analyze_samples(broken, SAMPLE_RATE)
        self.assertTrue(math.isfinite(timeline.peak_dbfs))
        self.assertTrue(math.isfinite(timeline.integrated_lufs))
        for event in timeline.events:
            self.assertTrue(math.isfinite(event.start))
            self.assertTrue(math.isfinite(event.end))
            self.assertTrue(math.isfinite(event.strength))

    def test_int16_input_is_normalised(self) -> None:
        pcm = (self.signal * 32767.0).astype(np.int16)
        timeline = analyze_samples(pcm, SAMPLE_RATE)
        self.assertGreater(timeline.peak_dbfs, -20.0)
        self.assertTrue(timeline.events)

    def test_event_salience_weights_regions(self) -> None:
        loud = event_salience(self.timeline, 1.0, 2.0)
        quiet = event_salience(self.timeline, 0.1, 0.9)
        self.assertGreaterEqual(loud, 0.0)
        self.assertLessEqual(loud, 1.0)
        self.assertGreater(loud, quiet)
        self.assertEqual(event_salience(self.timeline, 3.0, 3.0), 0.0)
        self.assertEqual(event_salience(self.timeline, float("nan"), 1.0), 0.0)
        reversed_score = event_salience(self.timeline, 2.0, 1.0)
        self.assertAlmostEqual(reversed_score, loud, places=4)
        empty = AudioTimeline()
        self.assertEqual(event_salience(empty, 0.0, 1.0), 0.0)


class WavDecodingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="drearcut_wav_")
        self.root = Path(self._temp.name)
        self.service = MediaService()

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_decode_pcm16(self) -> None:
        samples = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
        path = write_pcm16_wav(self.root / "pcm16.wav", samples, 16000)
        decoded, rate = self.service.decode_audio_samples(path)
        self.assertEqual(rate, 16000)
        self.assertEqual(decoded.dtype, np.float32)
        self.assertEqual(decoded.ndim, 1)
        self.assertEqual(decoded.size, 1000)
        self.assertGreater(float(np.max(np.abs(decoded))), 0.4)

    def test_decode_float_stereo_and_downmix(self) -> None:
        count = 8000
        times = np.arange(count, dtype=np.float64) / 16000.0
        left = 0.25 * np.sin(2.0 * np.pi * 220.0 * times)
        right = np.zeros(count)
        interleaved = np.column_stack([left, right]).astype(np.float32)
        path = write_float_wav(self.root / "float_stereo.wav", interleaved, 16000, 2)
        decoded, rate = self.service.decode_audio_samples(path)
        self.assertEqual(rate, 16000)
        self.assertEqual(decoded.size, count)
        self.assertAlmostEqual(float(np.max(decoded)), 0.125, places=2)
        self.assertTrue(np.all(np.isfinite(decoded)))

    def test_decode_missing_and_corrupt_wav(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.service.decode_audio_samples(self.root / "missing.wav")
        corrupt = self.root / "corrupt.wav"
        corrupt.write_bytes(b"RIFF\x00\x00\x00\x00WAVEjunk")
        with self.assertRaises(MediaError):
            self.service.decode_audio_samples(corrupt)


# ---------------------------------------------------------------------------
# Media service tests that do not need FFmpeg
# ---------------------------------------------------------------------------


class MediaServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="drearcut_media_")
        self.root = Path(self._temp.name)
        self.service = MediaService()

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_ensure_available_contract(self) -> None:
        try:
            ffmpeg, ffprobe = self.service.ensure_available()
        except FFmpegNotFoundError as exc:
            self.assertIn("ffmpeg", str(exc).lower())
            self.assertTrue(getattr(exc, "hint", ""))
        else:
            self.assertTrue(ffmpeg.is_file())
            self.assertTrue(ffprobe.is_file())
            self.assertEqual(self.service.ensure_available(), (ffmpeg, ffprobe))

    def test_missing_tools_error_is_clear(self) -> None:
        with mock.patch(
            "drearcut.core.media.find_ffmpeg", return_value=None
        ), mock.patch("drearcut.core.media.find_ffprobe", return_value=None):
            with self.assertRaises(FFmpegNotFoundError) as context:
                MediaService().ensure_available()
        message = str(context.exception).lower()
        self.assertIn("ffmpeg", message)
        self.assertIn("ffprobe", message)
        self.assertTrue(context.exception.hint)

    def test_missing_source_is_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.service.probe(self.root / "нет файла.mp4")

    def test_empty_and_corrupt_files_raise_media_error(self) -> None:
        empty = self.root / "empty.mp4"
        empty.write_bytes(b"")
        with self.assertRaises(MediaError):
            self.service.probe(empty)

        corrupt = self.root / "corrupt.mp4"
        corrupt.write_bytes(b"this is definitely not a video" * 50)
        with self.assertRaises(MediaError):
            self.service.probe(corrupt)

    def test_probe_fallback_and_frame_extraction_with_opencv(self) -> None:
        ascii_avi = self.root / "fallback.avi"
        if not make_test_avi(ascii_avi):
            self.skipTest("OpenCV VideoWriter cannot create a test AVI")
        unicode_avi = self.root / "Тестовое видео с пробелами.avi"
        shutil.copyfile(ascii_avi, unicode_avi)

        with mock.patch("drearcut.core.media.find_ffprobe", return_value=None):
            fallback_service = MediaService()
            info = fallback_service.probe(unicode_avi)
            info_output = fallback_service.validate_output(ascii_avi)
        self.assertAlmostEqual(info.duration, 1.0, delta=0.15)
        self.assertEqual(info.width, 160)
        self.assertEqual(info.height, 120)
        self.assertAlmostEqual(info.fps, 10.0, delta=0.5)
        self.assertGreater(info.size_bytes, 0)
        self.assertFalse(info.has_audio)
        self.assertGreater(info_output.duration, 0.0)

        with mock.patch("drearcut.core.media.find_ffmpeg", return_value=None):
            frame_service = MediaService()
            thumbnail = frame_service.extract_frame(
                ascii_avi, 0.5, self.root / "кадр.jpg", width=80
            )
        self.assertTrue(thumbnail.is_file())
        self.assertGreater(thumbnail.stat().st_size, 0)
        try:
            from PIL import Image
        except Exception:  # pragma: no cover - Pillow is a project dependency
            self.skipTest("Pillow unavailable")
        with Image.open(thumbnail) as image:
            self.assertEqual(image.width, 80)
            self.assertGreater(image.height, 0)

    def test_extract_audio_without_ffmpeg_has_clear_error(self) -> None:
        path = write_pcm16_wav(
            self.root / "source.wav", np.zeros(1000, dtype=np.float32), 16000
        )
        with mock.patch(
            "drearcut.core.media.find_ffmpeg", return_value=None
        ), mock.patch("drearcut.core.media.find_ffprobe", return_value=None):
            service = MediaService()
            with self.assertRaises(FFmpegNotFoundError):
                service.extract_audio(path, self.root / "out.wav")

    def test_parse_rotation_fps_and_stream_metadata(self) -> None:
        dummy = self.root / "metadata.mp4"
        dummy.write_bytes(b"placeholder")
        payload = {
            "format": {
                "duration": "12.5",
                "size": "1234567",
                "bit_rate": "800000",
                "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
            },
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1920,
                    "height": 1080,
                    "avg_frame_rate": "30000/1001",
                    "side_data_list": [{"rotation": -90}],
                    "disposition": {"attached_pic": 0},
                },
                {"codec_type": "audio", "codec_name": "aac"},
            ],
        }
        info = self.service._parse_probe_payload(payload, dummy)
        self.assertAlmostEqual(info.duration, 12.5, places=3)
        self.assertEqual(info.rotation, 270)
        self.assertEqual((info.width, info.height), (1080, 1920))
        self.assertAlmostEqual(info.fps, 30000.0 / 1001.0, places=4)
        self.assertEqual(info.video_codec, "h264")
        self.assertEqual(info.audio_codec, "aac")
        self.assertTrue(info.has_audio)
        self.assertEqual(info.bitrate, 800000)
        self.assertIn("mp4", info.container)

        tag_payload = {
            "format": {"duration": "3.0", "size": "1000", "format_name": "mov,mp4"},
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "hevc",
                    "width": 640,
                    "height": 360,
                    "r_frame_rate": "25/1",
                    "tags": {"rotate": "90"},
                }
            ],
        }
        tag_info = self.service._parse_probe_payload(tag_payload, dummy)
        self.assertEqual(tag_info.rotation, 90)
        self.assertEqual((tag_info.width, tag_info.height), (360, 640))
        self.assertAlmostEqual(tag_info.fps, 25.0, places=3)
        self.assertFalse(tag_info.has_audio)

        with self.assertRaises(MediaError):
            self.service._parse_probe_payload(
                {
                    "format": {"duration": "1.0", "size": "100"},
                    "streams": [{"codec_type": "audio", "codec_name": "aac"}],
                },
                dummy,
            )


# ---------------------------------------------------------------------------
# Optional FFmpeg integration tests (skipped when the bundle is absent)
# ---------------------------------------------------------------------------


class FFmpegIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temp = tempfile.TemporaryDirectory(prefix="drearcut_ffmpeg_")
        cls.root = Path(cls._temp.name)
        cls.service = MediaService()
        try:
            cls.ffmpeg, cls.ffprobe = cls.service.ensure_available()
        except FFmpegNotFoundError as exc:
            cls._temp.cleanup()
            raise unittest.SkipTest(f"FFmpeg/ffprobe unavailable: {exc}")

        cls.mp4 = cls.root / "Тестовое видео с пробелами.mp4"
        base_args = [
            cls.ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=25:duration=1.2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=1.2",
            "-shortest",
            "-pix_fmt",
            "yuv420p",
        ]
        last_error: Exception | None = None
        for codec_args in (["-c:v", "libx264", "-c:a", "aac"], ["-c:v", "mpeg4", "-c:a", "aac"]):
            try:
                cls.service.run_checked(
                    [*base_args, *codec_args, str(cls.mp4)], timeout=120
                )
                if cls.mp4.is_file() and cls.mp4.stat().st_size > 0:
                    break
            except Exception as exc:  # try a more portable encoder once
                last_error = exc
        else:
            cls._temp.cleanup()
            raise unittest.SkipTest(f"could not generate synthetic MP4: {last_error}")
        if not cls.mp4.is_file() or cls.mp4.stat().st_size <= 0:
            cls._temp.cleanup()
            raise unittest.SkipTest("synthetic MP4 generation produced no file")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    def test_probe_mp4_with_unicode_path(self) -> None:
        info = self.service.probe(self.mp4)
        self.assertAlmostEqual(info.duration, 1.2, delta=0.12)
        self.assertEqual(info.width, 320)
        self.assertEqual(info.height, 240)
        self.assertAlmostEqual(info.fps, 25.0, delta=0.2)
        self.assertTrue(info.has_audio)
        self.assertTrue(info.video_codec)
        self.assertIn("aac", info.audio_codec.lower())
        self.assertGreater(info.size_bytes, 0)
        self.assertEqual(info.rotation, 0)
        self.assertIn("mp4", info.container.lower())

    def test_extract_audio_decode_and_progress(self) -> None:
        destination = self.root / "Извлечённая дорожка.wav"
        progress: list[float] = []
        result = self.service.extract_audio(
            self.mp4,
            destination,
            sample_rate=16000,
            channels=1,
            on_progress=progress.append,
        )
        self.assertEqual(result, destination)
        self.assertTrue(destination.is_file())
        samples, rate = self.service.decode_audio_samples(destination)
        self.assertEqual(rate, 16000)
        self.assertEqual(samples.dtype, np.float32)
        self.assertAlmostEqual(samples.size / rate, 1.2, delta=0.12)
        self.assertGreater(float(np.max(np.abs(samples))), 0.01)
        self.assertTrue(progress)
        self.assertAlmostEqual(progress[-1], 1.0, places=6)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in progress))

    def test_extract_frame_thumbnail_and_validate(self) -> None:
        destination = self.root / "Кадр 001.jpg"
        result = self.service.extract_frame(self.mp4, 0.4, destination, width=200)
        self.assertEqual(result, destination)
        self.assertTrue(destination.is_file())
        self.assertGreater(destination.stat().st_size, 0)

        from PIL import Image

        with Image.open(destination) as image:
            self.assertEqual(image.width, 200)
            self.assertEqual(image.height, 150)

        thumbnail = self.service.generate_thumbnail(
            self.mp4, self.root / "Миниатюра.jpg", at_seconds=0.6, width=96
        )
        with Image.open(thumbnail) as image:
            self.assertEqual(image.width, 96)

        info = self.service.validate_output(self.mp4)
        self.assertAlmostEqual(info.duration, 1.2, delta=0.12)

    def test_preview_proxy(self) -> None:
        destination = self.root / "preview.mp4"
        self.service.make_preview_proxy(self.mp4, destination, max_height=120)
        info = self.service.probe(destination)
        self.assertLessEqual(info.height, 120)
        self.assertGreater(info.width, 0)
        self.assertAlmostEqual(info.duration, 1.2, delta=0.2)

    def test_version_and_filter_introspection(self) -> None:
        version = self.service.ffmpeg_version()
        self.assertTrue(version)
        self.assertNotEqual(version.lower(), "unknown")
        self.assertTrue(self.service.has_filter("scale"))
        self.assertFalse(self.service.has_filter("this_filter_does_not_exist_xyz"))

    def test_cancelled_extract_audio(self) -> None:
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(CancelledError):
            self.service.extract_audio(
                self.mp4, self.root / "cancelled.wav", cancel=cancel
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
