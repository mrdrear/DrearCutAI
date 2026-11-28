"""Hardware video encoder discovery and FFmpeg argument builders.

DrearCut ships with an FFmpeg build that contains NVENC (NVIDIA), AMF (AMD)
and QSV (Intel) encoders, but a compiled-in encoder still needs working
hardware and drivers.  Available names are cheap to list; a tiny test encode
is the only reliable proof that a hardware encoder works on this machine.
Both checks are cached per process, and the expensive functional probe is only
run once per export job or when the user asks for a specific encoder.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Mapping

log = logging.getLogger(__name__)

#: Codec name -> (label, hardware?) for every encoder the UI offers.
ENCODER_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "Авто (быстрый)"),
    ("libx264", "Процессор (x264)"),
    ("h264_nvenc", "NVIDIA NVENC"),
    ("h264_amf", "AMD AMF (beta)"),
    ("h264_qsv", "Intel Quick Sync (beta)"),
)

ENCODER_LABELS: dict[str, str] = dict(ENCODER_CHOICES)

#: Encoders tried in order when the user keeps the default "auto" setting.
AUTO_ORDER: tuple[str, ...] = ("h264_nvenc", "h264_amf", "h264_qsv")

_ENCODER_NAME = re.compile(r"^\s*[VAS][A-Z.]{5}\s+(\S+)")


def parse_encoder_listing(output: str) -> set[str]:
    """Return codec names from ``ffmpeg -encoders`` output."""
    names: set[str] = set()
    for line in (output or "").splitlines():
        match = _ENCODER_NAME.match(line)
        if match:
            name = match.group(1)
            # The first lines of ``ffmpeg -encoders`` are a legend of the
            # form "V..... = Video"; it is not an encoder.
            if name and not name.startswith("="):
                names.add(name)
    return names


def _no_window_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


_listed_cache: dict[tuple[str, float], set[str]] = {}
_tested_cache: dict[tuple[str, str], bool] = {}


def _cache_key(ffmpeg: str | Path) -> tuple[str, float]:
    path = Path(ffmpeg)
    try:
        stamp = path.stat().st_mtime
    except OSError:
        stamp = 0.0
    return str(path.resolve()), stamp


def list_ffmpeg_encoders(ffmpeg: str | Path, timeout: float = 10.0) -> set[str]:
    """Names of encoders compiled into this FFmpeg build (cached)."""
    key = _cache_key(ffmpeg)
    if key in _listed_cache:
        return _listed_cache[key]
    try:
        result = subprocess.run(
            [str(ffmpeg), "-hide_banner", "-nostdin", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            creationflags=_no_window_flags(),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        names = parse_encoder_listing(result.stdout or "")
    except Exception as exc:  # missing binary, timeout, permission denied
        log.debug("Could not list FFmpeg encoders: %s", exc)
        names = set()
    _listed_cache[key] = names
    return names


def test_encoder(
    ffmpeg: str | Path, codec: str, timeout: float = 12.0
) -> bool:
    """Run a two-frame null encode to prove the encoder really works."""
    if codec == "libx264":
        return True
    key = (_cache_key(ffmpeg)[0], codec)
    if key in _tested_cache:
        return _tested_cache[key]
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x240:rate=30",
        "-frames:v",
        "2",
        "-an",
        "-c:v",
        codec,
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            creationflags=_no_window_flags(),
        )
        ok = result.returncode == 0
    except Exception as exc:
        log.debug("Encoder test failed for %s: %s", codec, exc)
        ok = False
    if not ok:
        log.info("Hardware encoder %s is not usable on this system", codec)
    _tested_cache[key] = ok
    return ok


def resolve_encoder(
    requested: str,
    ffmpeg: str | Path,
    available: Mapping[str, bool] | None = None,
) -> tuple[str, str]:
    """Pick the encoder codec to use.

    Returns ``(codec, note)`` where ``note`` is a user-facing warning when a
    requested hardware encoder had to be replaced by the CPU fallback.
    """
    requested = (requested or "auto").strip()
    listed = list_ffmpeg_encoders(ffmpeg)

    def usable(codec: str) -> bool:
        if codec == "libx264":
            return True
        if codec not in listed:
            return False
        if available is not None:
            return bool(available.get(codec, False))
        return test_encoder(ffmpeg, codec)

    if requested in ("", "auto"):
        for codec in AUTO_ORDER:
            if usable(codec):
                return codec, ""
        return "libx264", ""

    if requested in ("cpu", "x264"):
        requested = "libx264"
    if requested == "libx264" or requested not in ENCODER_LABELS:
        return "libx264", ""

    if usable(requested):
        return requested, ""

    label = ENCODER_LABELS.get(requested, requested)
    return (
        "libx264",
        f"{label} недоступен на этом компьютере — экспорт выполнен на "
        "процессоре (x264).",
    )


def _double_bitrate(bitrate: str) -> str:
    match = re.match(r"^(\d+(?:\.\d+)?)\s*([kKmM]?)$", (bitrate or "").strip())
    if not match:
        return "16M"
    value = float(match.group(1))
    suffix = (match.group(2) or "M").upper()
    return f"{value * 2:g}{suffix}"


def video_encoder_args(
    codec: str,
    *,
    video_bitrate: str = "8M",
) -> list[str]:
    """FFmpeg output arguments for the selected H.264 encoder.

    Hardware encoders use constant-quality mode capped by the requested
    bitrate.  Any unknown or empty codec falls back to libx264 so an invalid
    setting can never break an export.
    """
    bitrate = video_bitrate or "8M"
    bufsize = _double_bitrate(bitrate)
    if codec == "h264_nvenc":
        return [
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p5",
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            "19",
            "-b:v",
            bitrate,
            "-maxrate",
            bitrate,
            "-bufsize",
            bufsize,
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "high",
        ]
    if codec == "h264_amf":
        return [
            "-c:v",
            "h264_amf",
            "-quality",
            "quality",
            "-rc",
            "vbr_peak",
            "-b:v",
            bitrate,
            "-maxrate",
            bitrate,
            "-bufsize",
            bufsize,
            "-pix_fmt",
            "yuv420p",
            "-profile:v",
            "high",
        ]
    if codec == "h264_qsv":
        return [
            "-c:v",
            "h264_qsv",
            "-preset",
            "medium",
            "-global_quality",
            "20",
            "-b:v",
            bitrate,
            "-maxrate",
            bitrate,
            "-bufsize",
            bufsize,
            "-pix_fmt",
            "nv12",
        ]
    return [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-b:v",
        bitrate,
        "-maxrate",
        bitrate,
        "-bufsize",
        bufsize,
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-level",
        "4.1",
    ]
