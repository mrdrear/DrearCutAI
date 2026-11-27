"""Link import: URL validation, yt-dlp output parsing and download plumbing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from drearcut.core.download_utils import CancelledDownload
from drearcut.core.link_import import (
    LinkImportError,
    LinkImportService,
    LinkVideoInfo,
    normalize_url,
    parse_progress_line,
    provider_label,
    safe_video_stem,
    unique_path,
)


class FakeProcess:
    def __init__(self, code: int = 0):
        self.code = code

    def wait(self, timeout: int | None = None) -> int:
        return self.code

    def poll(self) -> int:
        return self.code


class UrlNormalizationTest(unittest.TestCase):
    def test_full_https_url_is_kept(self) -> None:
        url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
        self.assertEqual(normalize_url(url), url)

    def test_missing_scheme_is_completed(self) -> None:
        self.assertEqual(
            normalize_url("youtube.com/watch?v=abc"),
            "https://youtube.com/watch?v=abc",
        )
        self.assertEqual(
            normalize_url("www.youtube.com/watch?v=abc"),
            "https://www.youtube.com/watch?v=abc",
        )

    def test_quotes_and_spaces_are_trimmed(self) -> None:
        self.assertEqual(
            normalize_url('  "https://vk.com/video-1_2"  '),
            "https://vk.com/video-1_2",
        )

    def test_invalid_values_raise(self) -> None:
        for value in ("", "   ", "not a link", "ftp://youtube.com/watch?v=1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_url(value)

    def test_local_addresses_are_rejected(self) -> None:
        for value in (
            "http://localhost/video",
            "http://127.0.0.1/video",
            "http://192.168.1.10/video",
            "http://10.0.0.5/video",
            "http://169.254.1.1/video",
            "http://[::1]/video",
            "http://[fe80::1]/video",
            "http://router.localhost/video",
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    normalize_url(value)

    def test_provider_labels(self) -> None:
        self.assertEqual(provider_label("https://youtu.be/abc"), "YouTube")
        self.assertEqual(provider_label("https://m.vk.com/video-1_2"), "VK Видео")
        self.assertEqual(provider_label("https://vkvideo.ru/video-1_2"), "VK Видео")
        self.assertEqual(provider_label("https://rutube.ru/video/abc/"), "Rutube")
        self.assertEqual(provider_label("https://example.org/video"), "Другой сервис")


class FilenameTest(unittest.TestCase):
    def test_invalid_characters_are_removed(self) -> None:
        self.assertEqual(
            safe_video_stem('Лучший / клип: "2026" <full>?'),
            "Лучший клип 2026 full",
        )

    def test_empty_and_reserved_names(self) -> None:
        self.assertEqual(safe_video_stem(""), "video")
        self.assertEqual(safe_video_stem("CON"), "video CON")
        self.assertEqual(safe_video_stem("..."), "video")

    def test_long_titles_are_truncated(self) -> None:
        stem = safe_video_stem("я" * 300)
        self.assertEqual(len(stem), 88)

    def test_unique_path_adds_counter(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            first = unique_path(root, "clip", ".mp4")
            self.assertEqual(first.name, "clip.mp4")
            first.write_bytes(b"x")
            second = unique_path(root, "clip", ".mp4")
            self.assertEqual(second.name, "clip (2).mp4")


class ProgressParsingTest(unittest.TestCase):
    def test_percent_size_and_speed(self) -> None:
        parsed = parse_progress_line(
            "[download]  42.5% of  120.00MiB at  3.50MiB/s ETA 00:10"
        )
        assert parsed is not None
        self.assertAlmostEqual(parsed["percent"], 42.5)
        self.assertEqual(parsed["total"], int(120 * 1024 * 1024))
        self.assertAlmostEqual(parsed["speed"], 3.5 * 1024 * 1024)

    def test_fragment_lines_are_supported(self) -> None:
        parsed = parse_progress_line(
            "[download]  10.0% of ~ 55.00MiB at  1.00MiB/s ETA 00:50 (frag 1/9)"
        )
        assert parsed is not None
        self.assertAlmostEqual(parsed["percent"], 10.0)
        self.assertEqual(parsed["total"], int(55 * 1024 * 1024))

    def test_other_lines_are_ignored(self) -> None:
        for line in (
            "[youtube] Extracting URL",
            "[download] Destination: video.mp4",
            "[Merger] Merging formats",
            "",
        ):
            with self.subTest(line=line):
                self.assertIsNone(parse_progress_line(line))


class FormatSelectorTest(unittest.TestCase):
    def test_height_cap_is_applied(self) -> None:
        selector = LinkImportService._format_selector(720)
        self.assertIn("[height<=720]", selector)
        self.assertIn("avc1", selector)

    def test_unlimited_selector(self) -> None:
        selector = LinkImportService._format_selector(0)
        self.assertNotIn("height<=", selector)


class ResultDiscoveryTest(unittest.TestCase):
    def test_printed_final_path_wins(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            video = root / "token.mp4"
            video.write_bytes(b"video")
            printed = root / "final.txt"
            printed.write_text(str(video), encoding="utf-8")
            found = LinkImportService._find_result(root, "token", printed)
            self.assertEqual(found, video)

    def test_fallback_uses_largest_video(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            small = root / "video_small.mp4"
            large = root / "video_large.mkv"
            small.write_bytes(b"a")
            large.write_bytes(b"b" * 10)
            (root / "video.part").write_bytes(b"x" * 100)
            found = LinkImportService._find_result(root, "token", root / "missing.txt")
            self.assertEqual(found, large)

    def test_missing_video_raises(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(LinkImportError):
                LinkImportService._find_result(root, "token", root / "missing.txt")


class ServicePlumbingTest(unittest.TestCase):
    def _service(self) -> LinkImportService:
        service = LinkImportService()
        service.executable = lambda: Path("yt-dlp.exe")  # type: ignore[method-assign]
        return service

    def test_probe_reads_metadata(self) -> None:
        payload = (
            '{"_type": "video", "id": "abc", "title": "Тестовое видео", '
            '"duration": 93.5, "uploader": "Канал", '
            '"webpage_url": "https://youtube.com/watch?v=abc", "thumbnail": "x"}'
        )
        service = self._service()
        service._spawn = lambda command, cancel, stall_timeout: (  # type: ignore[method-assign]
            FakeProcess(0),
            iter(["[youtube] Extracting URL", payload]),
        )
        info = service.probe("https://youtube.com/watch?v=abc")
        self.assertIsInstance(info, LinkVideoInfo)
        self.assertEqual(info.title, "Тестовое видео")
        self.assertAlmostEqual(info.duration, 93.5)
        self.assertEqual(info.uploader, "Канал")

    def test_probe_rejects_playlist(self) -> None:
        payload = '{"_type": "playlist", "title": "Список"}'
        service = self._service()
        service._spawn = lambda command, cancel, stall_timeout: (  # type: ignore[method-assign]
            FakeProcess(0),
            iter([payload]),
        )
        with self.assertRaises(LinkImportError) as context:
            service.probe("https://youtube.com/playlist?list=abc")
        self.assertIn("плейлист", context.exception.message.lower())

    def test_probe_maps_private_video_error(self) -> None:
        service = self._service()
        service._spawn = lambda command, cancel, stall_timeout: (  # type: ignore[method-assign]
            FakeProcess(1),
            iter(["ERROR: [youtube] abc: Private video. This video is private."]),
        )
        with self.assertRaises(LinkImportError) as context:
            service.probe("https://youtube.com/watch?v=abc")
        self.assertIn("недоступно", context.exception.message.lower())

    def test_download_saves_file_and_reports_progress(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source.mp4"
            source.write_bytes(b"video-bytes")
            service = self._service()
            commands: list[list[str]] = []

            def spawn(command, cancel, stall_timeout):
                commands.append(command)
                return FakeProcess(0), iter(
                    [
                        "[download]  50.0% of  1.00MiB at  1.00MiB/s ETA 00:01",
                        "[download] 100.0% of  1.00MiB at  1.00MiB/s ETA 00:00",
                        "[Merger] Merging formats into output.mp4",
                    ]
                )

            service._spawn = spawn  # type: ignore[method-assign]
            service._find_result = lambda work, token, printed: source  # type: ignore[method-assign]
            events: list[dict] = []
            info = LinkVideoInfo(
                url="https://youtube.com/watch?v=abc",
                title='Тест: "клип"/1',
                duration=30.0,
                uploader="Канал",
                webpage_url="https://youtube.com/watch?v=abc",
            )
            with patch("drearcut.core.link_import.find_ffmpeg", return_value=Path("ffmpeg.exe")):
                with patch("drearcut.core.link_import.downloads_dir", return_value=root):
                    result = service.download(info, max_height=720, progress=events.append)
            self.assertTrue(Path(result["path"]).is_file())
            self.assertEqual(Path(result["path"]).name, "Тест клип 1.mp4")
            self.assertEqual(result["title"], info.title)
            self.assertEqual(result["bytes"], len(b"video-bytes"))
            self.assertTrue(events)
            self.assertEqual(events[-1]["phase"], "done")
            self.assertTrue(any(event.get("phase") == "merge" for event in events))
            download_events = [event for event in events if event.get("phase") == "download"]
            self.assertTrue(download_events)
            self.assertIn("detail", download_events[-1])
            self.assertIn("%", download_events[-1]["detail"])
            command = commands[0]
            self.assertIn("--ffmpeg-location", command)
            self.assertIn("--merge-output-format", command)
            self.assertIn("[height<=720]", " ".join(command))

    def test_download_propagates_cancellation(self) -> None:
        service = self._service()

        def spawn(command, cancel, stall_timeout):
            def lines():
                raise CancelledDownload("stopped")
                yield ""  # pragma: no cover

            return FakeProcess(0), lines()

        service._spawn = spawn  # type: ignore[method-assign]
        info = LinkVideoInfo(url="https://youtube.com/watch?v=abc", title="x")
        with patch("drearcut.core.link_import.find_ffmpeg", return_value=Path("ffmpeg.exe")):
            with self.assertRaises(CancelledDownload):
                service.download(info, cancel=Event())

    def test_download_without_ffmpeg_raises_friendly_error(self) -> None:
        service = self._service()
        info = LinkVideoInfo(url="https://youtube.com/watch?v=abc", title="x")
        with patch("drearcut.core.link_import.find_ffmpeg", return_value=None):
            with self.assertRaises(LinkImportError) as context:
                service.download(info)
        self.assertIn("FFmpeg", context.exception.message)


if __name__ == "__main__":
    unittest.main()
