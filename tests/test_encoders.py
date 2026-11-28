"""Hardware encoder detection and FFmpeg argument tests."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from drearcut.core import encoders

LISTING = """Encoders:
 V..... = Video
 A..... = Audio
 ------
 V....D libx264              libx264 H.264 / AVC / MPEG-4 AVC (codec h264)
 V....D libx264rgb           libx264 RGB H.264 / AVC (codec h264)
 V....D h264_nvenc           NVIDIA NVENC H.264 encoder (codec h264)
 V....D h264_amf             AMD AMF H.264 Encoder (codec h264)
 V..... h264_qsv             H.264 / AVC (Intel Quick Sync Video) (codec h264)
 A....D aac                  AAC (Advanced Audio Coding)
"""


class EncoderListingTest(unittest.TestCase):
    def test_parse_listing(self) -> None:
        names = encoders.parse_encoder_listing(LISTING)
        self.assertIn("libx264", names)
        self.assertIn("h264_nvenc", names)
        self.assertIn("h264_amf", names)
        self.assertIn("h264_qsv", names)
        self.assertIn("aac", names)
        self.assertNotIn("=", names)

    def test_parse_empty_listing(self) -> None:
        self.assertEqual(encoders.parse_encoder_listing(""), set())
        self.assertEqual(encoders.parse_encoder_listing("garbage"), set())


class ResolveEncoderTest(unittest.TestCase):
    LISTED = {"libx264", "h264_nvenc", "h264_amf", "h264_qsv"}

    def _resolve(self, requested, available, listed=None):
        listed = self.LISTED if listed is None else listed
        with patch.object(
            encoders, "list_ffmpeg_encoders", return_value=set(listed)
        ):
            return encoders.resolve_encoder(
                requested, "ffmpeg", available=available
            )

    def test_auto_prefers_nvidia(self) -> None:
        codec, note = self._resolve(
            "auto", {"h264_nvenc": True, "h264_amf": True}
        )
        self.assertEqual(codec, "h264_nvenc")
        self.assertEqual(note, "")

    def test_auto_falls_back_through_vendors(self) -> None:
        codec, note = self._resolve(
            "auto", {"h264_nvenc": False, "h264_amf": True}
        )
        self.assertEqual(codec, "h264_amf")
        self.assertEqual(note, "")

    def test_auto_uses_cpu_when_nothing_works(self) -> None:
        codec, note = self._resolve("auto", {})
        self.assertEqual(codec, "libx264")
        self.assertEqual(note, "")

    def test_requested_encoder_that_fails_warns(self) -> None:
        codec, note = self._resolve("h264_nvenc", {"h264_nvenc": False})
        self.assertEqual(codec, "libx264")
        self.assertIn("NVIDIA NVENC", note)
        self.assertIn("x264", note)

    def test_requested_encoder_absent_from_build_warns(self) -> None:
        codec, note = self._resolve(
            "h264_qsv", {"h264_qsv": True}, listed={"libx264"}
        )
        self.assertEqual(codec, "libx264")
        self.assertIn("Intel Quick Sync", note)

    def test_requested_encoder_that_works_is_kept(self) -> None:
        codec, note = self._resolve("h264_amf", {"h264_amf": True})
        self.assertEqual(codec, "h264_amf")
        self.assertEqual(note, "")

    def test_cpu_aliases(self) -> None:
        for requested in ("libx264", "cpu", "x264", "unknown"):
            codec, note = self._resolve(requested, {})
            self.assertEqual(codec, "libx264")
            self.assertEqual(note, "")


class EncoderArgsTest(unittest.TestCase):
    def test_libx264_uses_crf(self) -> None:
        args = encoders.video_encoder_args("libx264", video_bitrate="8M")
        self.assertEqual(args[:2], ["-c:v", "libx264"])
        self.assertIn("-crf", args)
        self.assertIn("18", args)
        self.assertIn("-level", args)
        self.assertIn("16M", args)

    def test_nvenc_uses_cq(self) -> None:
        args = encoders.video_encoder_args("h264_nvenc", video_bitrate="10M")
        self.assertEqual(args[:2], ["-c:v", "h264_nvenc"])
        self.assertIn("-cq", args)
        self.assertIn("p5", args)
        self.assertIn("20M", args)
        self.assertNotIn("-crf", args)

    def test_amf_uses_vbr_peak(self) -> None:
        args = encoders.video_encoder_args("h264_amf", video_bitrate="6M")
        self.assertEqual(args[:2], ["-c:v", "h264_amf"])
        self.assertIn("vbr_peak", args)
        self.assertIn("12M", args)

    def test_qsv_uses_nv12(self) -> None:
        args = encoders.video_encoder_args("h264_qsv", video_bitrate="6M")
        self.assertEqual(args[:2], ["-c:v", "h264_qsv"])
        self.assertIn("nv12", args)
        self.assertIn("-global_quality", args)

    def test_unknown_codec_falls_back_to_x264(self) -> None:
        args = encoders.video_encoder_args("h265_magic", video_bitrate="8M")
        self.assertEqual(args[1], "libx264")


if __name__ == "__main__":
    unittest.main()
