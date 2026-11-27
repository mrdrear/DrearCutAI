"""FFmpeg-backed media probing and extraction helpers.

The service is deliberately Qt-free so it can be used by background workers,
CLI tools and tests.  FFmpeg/ffprobe are preferred everywhere; OpenCV (and, as a
last resort, PyAV) is used only to keep probing and still-frame extraction
usable on machines where the bundled tools are not installed yet.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import struct
import subprocess
import threading
import time
import wave
from collections import deque
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Callable, Sequence

import numpy as np

from ..errors import CancelledError, FFmpegNotFoundError, MediaError
from ..paths import components_root, find_ffmpeg, find_ffprobe
from .models import MediaInfo

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float], None]

_FFMPEG_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TOOL_VERSION_RE = re.compile(r"ffmpeg version\s+(\S+)", re.IGNORECASE)


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))


def _is_cancelled(cancel: object | None) -> bool:
    """Accept ``threading.Event`` (or anything with ``is_set``/truthiness)."""
    if cancel is None:
        return False
    is_set = getattr(cancel, "is_set", None)
    if callable(is_set):
        try:
            return bool(is_set())
        except Exception:  # pragma: no cover - defensive against odd objects
            return False
    try:
        return bool(cancel)  # type: ignore[arg-type]
    except Exception:  # pragma: no cover
        return False


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _as_int(value: object, default: int = 0) -> int:
    try:
        return int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default


def _tail(text: str, limit: int = 4000) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else "…" + text[-limit:]


class MediaService:
    """Probe media files and run common FFmpeg extraction operations.

    All subprocesses are started without a shell and with a hidden console
    window on Windows.  Paths are passed as individual arguments, so spaces and
    Cyrillic characters are safe.
    """

    def __init__(
        self,
        ffmpeg: str | Path | None = None,
        ffprobe: str | Path | None = None,
    ):
        self._ffmpeg = Path(ffmpeg).expanduser() if ffmpeg else None
        self._ffprobe = Path(ffprobe).expanduser() if ffprobe else None
        self._resolved = False
        self._lock = threading.RLock()
        self._version: str | None = None
        self._filters: set[str] | None = None

    # ------------------------------------------------------------------
    # Executable discovery
    # ------------------------------------------------------------------
    def ensure_available(self) -> tuple[Path, Path]:
        """Return cached ``(ffmpeg, ffprobe)`` paths or raise a clear error."""
        with self._lock:
            if (
                self._resolved
                and self._ffmpeg is not None
                and self._ffprobe is not None
                and self._ffmpeg.is_file()
                and self._ffprobe.is_file()
            ):
                return self._ffmpeg, self._ffprobe

            ffmpeg = self._ffmpeg if self._ffmpeg and self._ffmpeg.is_file() else find_ffmpeg()
            ffprobe: Path | None = (
                self._ffprobe if self._ffprobe and self._ffprobe.is_file() else None
            )
            # Prefer an explicit ffprobe or the sibling of an explicit ffmpeg
            # before searching globally, so the pair stays version-consistent.
            if ffprobe is None and ffmpeg is not None:
                sibling = ffmpeg.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
                if sibling.is_file():
                    ffprobe = sibling
            if ffprobe is None:
                ffprobe = find_ffprobe()

            missing: list[str] = []
            if not ffmpeg:
                missing.append("ffmpeg")
            if not ffprobe:
                missing.append("ffprobe")
            if missing:
                expected_dir = components_root() / "ffmpeg" / "bin"
                exe_suffix = ".exe" if os.name == "nt" else ""
                expected = expected_dir / f"ffmpeg{exe_suffix}"
                expected_probe = expected_dir / f"ffprobe{exe_suffix}"
                message = (
                    f"Не найден компонент {', '.join(missing)}. "
                    f"Ожидался встроенный набор: {expected} и {expected_probe}. "
                    "Установите FFmpeg в настройках DrearCut AI или задайте "
                    "переменные DREARCUT_FFMPEG и DREARCUT_FFPROBE."
                )
                raise FFmpegNotFoundError(
                    message,
                    hint="Откройте «Настройки → AI и модели» и установите компоненты DrearCut.",
                    details=f"ffmpeg={ffmpeg!r}; ffprobe={ffprobe!r}",
                )

            assert ffmpeg is not None and ffprobe is not None
            self._ffmpeg = ffmpeg.resolve()
            self._ffprobe = ffprobe.resolve()
            self._resolved = True
            logger.info("FFmpeg: %s | ffprobe: %s", self._ffmpeg, self._ffprobe)
            return self._ffmpeg, self._ffprobe

    def _ffmpeg_optional(self) -> Path | None:
        if self._ffmpeg and self._ffmpeg.is_file():
            return self._ffmpeg
        return find_ffmpeg()

    def _ffprobe_optional(self) -> Path | None:
        if self._ffprobe and self._ffprobe.is_file():
            return self._ffprobe
        return find_ffprobe()

    # ------------------------------------------------------------------
    # Process helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _child_env() -> dict[str, str]:
        env = os.environ.copy()
        # Keep diagnostics readable and avoid locale-dependent decoding of
        # non-ASCII paths in child processes.
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env["PYTHONUTF8"] = "1"
        return env

    @staticmethod
    def _notify(on_progress: ProgressCallback | None, value: float) -> None:
        if on_progress is None:
            return
        try:
            on_progress(_clamp01(value))
        except Exception:  # pragma: no cover - UI callback must not kill a job
            logger.exception("Ошибка в callback прогресса")

    @staticmethod
    def _parse_progress_line(line: str) -> float | None:
        line = line.strip()
        if not line:
            return None
        key, _, raw = line.partition("=")
        if not raw:
            return None
        key = key.strip()
        raw = raw.strip()
        try:
            if key in ("out_time_us", "out_time_ms"):
                # Despite the historical name, out_time_ms is microseconds too.
                return max(0.0, float(raw) / 1_000_000.0)
            if key == "out_time":
                match = re.fullmatch(r"(\d+):(\d{2}):(\d{2}(?:\.\d+)?)", raw)
                if match:
                    hours, minutes, seconds = match.groups()
                    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        except (TypeError, ValueError):
            return None
        return None

    def run_checked(
        self,
        args: Sequence[str | Path],
        *,
        timeout: float | None = None,
        cancel: object | None = None,
        on_progress: ProgressCallback | None = None,
        total_duration: float | None = None,
        capture_stdout: bool = False,
        cwd: str | Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run a command list, forwarding progress/cancel and hiding the console.

        The command is *never* passed through a shell.  FFmpeg commands may add
        ``-progress pipe:2`` to report machine-readable progress on stderr.
        """
        command = [str(part) for part in args]
        if not command:
            raise ValueError("Список аргументов команды пуст")

        if _is_cancelled(cancel):
            raise CancelledError("Операция отменена.")

        stdout_pipe = subprocess.PIPE if capture_stdout else subprocess.DEVNULL
        stderr_tail: deque[str] = deque(maxlen=240)
        stdout_lines: list[str] = []
        progress_queue: SimpleQueue[float] = SimpleQueue()
        lock = threading.Lock()

        def read_stream(stream, sink, parse_progress: bool) -> None:
            try:
                for raw_line in iter(stream.readline, ""):
                    line = _ANSI_RE.sub("", raw_line)
                    if parse_progress:
                        with lock:
                            stderr_tail.append(line.rstrip("\r\n"))
                        seconds = self._parse_progress_line(line)
                        if seconds is not None:
                            progress_queue.put(seconds)
                    else:
                        sink.append(line)
            except Exception:  # pragma: no cover - pipe closed during kill
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        creationflags = _FFMPEG_NO_WINDOW if os.name == "nt" else 0
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=stdout_pipe,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
                env=self._child_env(),
                cwd=str(cwd) if cwd else None,
            )
        except FileNotFoundError as exc:
            raise FFmpegNotFoundError(
                f"Не удалось запустить внешний компонент: {command[0]}",
                details=str(exc),
            ) from exc
        except OSError as exc:
            raise MediaError(
                f"Не удалось запустить внешний компонент: {command[0]}",
                details=str(exc),
            ) from exc

        stdout_thread: threading.Thread | None = None
        if process.stdout is not None:
            stdout_thread = threading.Thread(
                target=read_stream, args=(process.stdout, stdout_lines, False), daemon=True
            )
            stdout_thread.start()
        stderr_thread = threading.Thread(
            target=read_stream, args=(process.stderr, [], True), daemon=True
        )
        stderr_thread.start()

        def kill_process() -> None:
            try:
                if process.poll() is None:
                    process.kill()
            except Exception:
                pass
            try:
                process.wait(timeout=5)
            except Exception:
                pass

        deadline = time.monotonic() + timeout if timeout and timeout > 0 else None
        last_progress = 0.0
        self._notify(on_progress, 0.0)
        try:
            while process.poll() is None:
                if _is_cancelled(cancel):
                    kill_process()
                    raise CancelledError("Операция отменена.")
                if deadline is not None and time.monotonic() >= deadline:
                    kill_process()
                    raise MediaError(
                        f"Внешний процесс не завершился за {timeout:.0f} с.",
                        details=" ".join(command[:4]),
                    )
                if total_duration and total_duration > 0:
                    while True:
                        try:
                            seconds = progress_queue.get_nowait()
                        except Empty:
                            break
                        value = min(0.999, max(0.0, seconds / total_duration))
                        if value - last_progress >= 0.01:
                            last_progress = value
                            self._notify(on_progress, value)
                time.sleep(0.04)
        finally:
            try:
                process.wait(timeout=10)
            except Exception:
                pass
            if stderr_thread is not None:
                stderr_thread.join(timeout=2)
            if stdout_thread is not None:
                stdout_thread.join(timeout=2)

        returncode = process.returncode if process.returncode is not None else -1
        stderr_text = "".join(stderr_tail)
        stdout_text = "".join(stdout_lines)
        result = subprocess.CompletedProcess(command, returncode, stdout_text, stderr_text)

        if returncode != 0:
            details = _tail(stderr_text)
            message = f"FFmpeg завершился с кодом {returncode}."
            if details:
                message += f" {details}"
            raise MediaError(
                message,
                hint="Проверьте, что файл не повреждён и формат поддерживается.",
                details=" ".join(command),
            )

        self._notify(on_progress, 1.0)
        return result

    # ------------------------------------------------------------------
    # Probing
    # ------------------------------------------------------------------
    def probe(self, path: str | Path) -> MediaInfo:
        """Read container/stream metadata using ffprobe, with OpenCV fallback."""
        source = Path(path).expanduser()
        self._validate_source(source)

        ffprobe = self._ffprobe_optional()
        if ffprobe is not None:
            try:
                info = self._probe_with_ffprobe(source, ffprobe)
                if info.duration <= 0 or info.width <= 0 or info.height <= 0:
                    fallback = self._try_probe_fallback(source)
                    if fallback is not None:
                        self._fill_missing(info, fallback)
                if info.width <= 0 or info.height <= 0:
                    raise MediaError(
                        "В файле не найдена видеодорожка с корректными размерами.",
                        hint="Файл повреждён или не является видео.",
                        details=str(source),
                    )
                if info.duration <= 0:
                    raise MediaError(
                        "Не удалось определить длительность видео.",
                        hint="Файл повреждён или использует неподдерживаемый контейнер.",
                        details=str(source),
                    )
                logger.debug(
                    "probe %s: %.2fs %sx%s @ %.2ffps", source, info.duration,
                    info.width, info.height, info.fps,
                )
                return info
            except FFmpegNotFoundError:
                # ffprobe disappeared between discovery and execution.
                logger.warning("ffprobe исчез, используется резервный анализ: %s", source)
            except MediaError:
                # Do not mask a real ffprobe diagnostic with an OpenCV guess.
                raise

        info = self._try_probe_fallback(source)
        if info is None:
            raise MediaError(
                f"Не удалось открыть видео: {source.name}",
                hint="Файл повреждён или кодек не поддерживается.",
            )
        logger.debug("Резервный probe %s: %.2fs %sx%s", source, info.duration, info.width, info.height)
        if info.duration <= 0:
            raise MediaError(
                "Не удалось определить длительность видео.",
                hint="Файл повреждён или использует неподдерживаемый контейнер.",
                details=str(source),
            )
        return info

    def _validate_source(self, source: Path) -> None:
        try:
            if not source.exists():
                raise FileNotFoundError(f"Файл не найден: {source}")
            if not source.is_file():
                raise MediaError(f"Путь не является файлом: {source}")
            size = source.stat().st_size
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise MediaError(f"Не удалось прочитать файл: {source}", details=str(exc)) from exc
        if size <= 0:
            raise MediaError(
                f"Файл пуст: {source}",
                hint="Выберите другой файл или проверьте, что копирование завершилось.",
            )

    def _probe_with_ffprobe(self, source: Path, ffprobe: Path) -> MediaInfo:
        args = [
            ffprobe,
            "-v",
            "error",
            "-hide_banner",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(source),
        ]
        try:
            result = self.run_checked(args, timeout=60, capture_stdout=True)
        except MediaError as exc:
            raise MediaError(
                f"Не удалось прочитать метаданные: {source.name}",
                hint="Файл повреждён или формат не поддерживается.",
                details=exc.details or exc.message,
            ) from exc
        try:
            payload = json.loads(result.stdout or "{}")
        except json.JSONDecodeError as exc:
            raise MediaError(
                f"ffprobe вернул некорректный JSON для {source.name}",
                details=_tail(result.stdout or result.stderr),
            ) from exc
        return self._parse_probe_payload(payload, source)

    def _parse_probe_payload(self, payload: dict, source: Path) -> MediaInfo:
        streams = payload.get("streams") or []
        if not isinstance(streams, list):
            streams = []
        fmt = payload.get("format") or {}
        if not isinstance(fmt, dict):
            fmt = {}

        video_streams = [
            stream
            for stream in streams
            if isinstance(stream, dict)
            and stream.get("codec_type") == "video"
            and not (stream.get("disposition") or {}).get("attached_pic")
        ]
        if not video_streams:
            video_streams = [
                stream
                for stream in streams
                if isinstance(stream, dict) and stream.get("codec_type") == "video"
            ]
        if not video_streams:
            raise MediaError(
                f"В файле нет видеодорожки: {source.name}",
                hint="Выберите видеофайл с изображением.",
            )
        video = video_streams[0]
        audio_streams = [
            stream
            for stream in streams
            if isinstance(stream, dict) and stream.get("codec_type") == "audio"
        ]
        audio = audio_streams[0] if audio_streams else {}

        rotation = self._stream_rotation(video)
        width = _as_int(video.get("width"))
        height = _as_int(video.get("height"))
        if rotation in (90, 270):
            width, height = height, width

        duration = _as_float(fmt.get("duration"))
        if duration <= 0:
            durations = [
                _as_float(video.get("duration")),
                _as_float(audio.get("duration")),
            ]
            duration = max(durations) if durations else 0.0

        fps = self._parse_rate(video.get("avg_frame_rate"))
        if fps <= 0:
            fps = self._parse_rate(video.get("r_frame_rate"))
        if fps <= 0:
            fps = self._parse_rate(video.get("frame_rate"))

        size_bytes = _as_int(fmt.get("size"))
        if size_bytes <= 0:
            try:
                size_bytes = source.stat().st_size
            except OSError:
                size_bytes = 0
        bitrate = _as_int(fmt.get("bit_rate"))
        if bitrate <= 0:
            bitrate = _as_int(video.get("bit_rate")) + _as_int(audio.get("bit_rate"))
        if bitrate <= 0 and duration > 0:
            bitrate = int(size_bytes * 8 / duration)

        container = str(fmt.get("format_name") or fmt.get("format_long_name") or "")
        if not container:
            container = source.suffix.lstrip(".").lower()

        has_audio = bool(audio)
        return MediaInfo(
            path=str(source),
            duration=max(0.0, duration),
            width=max(0, width),
            height=max(0, height),
            fps=max(0.0, fps),
            video_codec=str(video.get("codec_name") or video.get("codec_long_name") or ""),
            audio_codec=str(audio.get("codec_name") or "") if has_audio else "",
            has_audio=has_audio,
            size_bytes=max(0, size_bytes),
            bitrate=max(0, bitrate),
            rotation=rotation,
            container=container,
        )

    @staticmethod
    def _parse_rate(value: object) -> float:
        if value is None:
            return 0.0
        text = str(value).strip()
        if not text or text in {"N/A", "0/0"}:
            return 0.0
        try:
            if "/" in text:
                numerator, denominator = text.split("/", 1)
                denominator_value = float(denominator)
                if denominator_value == 0:
                    return 0.0
                result = float(numerator) / denominator_value
            else:
                result = float(text)
        except (TypeError, ValueError, ZeroDivisionError):
            return 0.0
        if not math.isfinite(result) or result <= 0 or result > 1000:
            return 0.0
        return result

    @classmethod
    def _stream_rotation(cls, stream: dict) -> int:
        candidates: list[object] = []
        for side_data in stream.get("side_data_list") or []:
            if isinstance(side_data, dict) and "rotation" in side_data:
                candidates.append(side_data.get("rotation"))
        tags = stream.get("tags") or {}
        if isinstance(tags, dict):
            for key, value in tags.items():
                if str(key).lower() in {"rotate", "rotation"}:
                    candidates.append(value)
        for candidate in candidates:
            try:
                degrees = int(round(float(candidate)))
            except (TypeError, ValueError):
                continue
            snapped = int(round(degrees / 90.0)) * 90
            return snapped % 360
        return 0

    def _try_probe_fallback(self, source: Path) -> MediaInfo | None:
        try:
            return self._probe_with_opencv(source)
        except MediaError:
            try:
                return self._probe_with_av(source)
            except Exception as exc:  # pragma: no cover - av is optional
                logger.debug("Резервный probe не удался для %s: %s", source, exc)
                return None

    @staticmethod
    def _fill_missing(info: MediaInfo, fallback: MediaInfo) -> None:
        if info.duration <= 0:
            info.duration = fallback.duration
        if info.width <= 0 or info.height <= 0:
            info.width = fallback.width
            info.height = fallback.height
        if info.fps <= 0:
            info.fps = fallback.fps
        if not info.video_codec:
            info.video_codec = fallback.video_codec
        if not info.container:
            info.container = fallback.container

    def _probe_with_opencv(self, source: Path) -> MediaInfo:
        try:
            import cv2  # type: ignore
        except Exception as exc:  # pragma: no cover - dependency may be absent
            raise MediaError("OpenCV недоступен для резервного анализа видео.", details=str(exc)) from exc

        # OpenCV's FFmpeg backend has historically struggled with some
        # non-ASCII Windows paths.  Retrying through an ASCII temp link is not
        # portable, so PyAV is tried by callers when this fails.
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            raise MediaError(
                f"Не удалось открыть видео: {source.name}",
                hint="Файл повреждён или кодек не поддерживается.",
            )
        try:
            width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
            height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            if not math.isfinite(fps) or fps <= 0 or fps > 1000:
                fps = 0.0
            frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
            duration = frame_count / fps if frame_count > 0 and fps > 0 else 0.0
            if duration <= 0:
                try:
                    capture.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0)
                    end_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    if math.isfinite(end_ms) and end_ms > 0:
                        duration = end_ms / 1000.0
                except Exception:
                    pass
            if width <= 0 or height <= 0 or frame_count <= 0:
                # The seek above may have moved to EOF; rewind before validating.
                try:
                    capture.set(cv2.CAP_PROP_POS_MSEC, 0.0)
                except Exception:
                    pass
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise MediaError(
                        f"В файле не найдено пригодное видео: {source.name}",
                        hint="Файл повреждён или содержит только аудио.",
                    )
                height, width = int(frame.shape[0]), int(frame.shape[1])
            rotation = 0
            orientation = getattr(cv2, "CAP_PROP_ORIENTATION_META", None)
            if orientation is not None:
                try:
                    rotation = int(round(float(capture.get(orientation) or 0.0))) % 360
                except Exception:
                    rotation = 0
            size_bytes = source.stat().st_size
            return MediaInfo(
                path=str(source),
                duration=max(0.0, float(duration)),
                width=max(0, width),
                height=max(0, height),
                fps=max(0.0, fps),
                video_codec="",
                audio_codec="",
                has_audio=False,
                size_bytes=size_bytes,
                bitrate=int(size_bytes * 8 / duration) if duration > 0 else 0,
                rotation=rotation,
                container=source.suffix.lstrip(".").lower(),
            )
        finally:
            capture.release()

    def _probe_with_av(self, source: Path) -> MediaInfo:
        try:
            import av  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise MediaError("PyAV недоступен для резервного анализа.", details=str(exc)) from exc
        try:
            with av.open(str(source)) as container:
                video = next((s for s in container.streams if s.type == "video"), None)
                if video is None:
                    raise MediaError(f"В файле нет видеодорожки: {source.name}")
                audio = next((s for s in container.streams if s.type == "audio"), None)
                duration = 0.0
                if container.duration:
                    duration = float(container.duration) / 1_000_000.0
                elif video.duration and video.time_base:
                    duration = float(video.duration * video.time_base)
                fps = float(video.average_rate) if video.average_rate else 0.0
                if duration <= 0 and video.frames and fps > 0:
                    duration = float(video.frames) / fps
                width = int(video.codec_context.width or 0)
                height = int(video.codec_context.height or 0)
                if width <= 0 or height <= 0:
                    raise MediaError(f"Не удалось определить размеры видео: {source.name}")
                size_bytes = source.stat().st_size
                return MediaInfo(
                    path=str(source),
                    duration=max(0.0, duration),
                    width=width,
                    height=height,
                    fps=max(0.0, fps),
                    video_codec=str(video.codec_context.name or ""),
                    audio_codec=str(audio.codec_context.name or "") if audio else "",
                    has_audio=audio is not None,
                    size_bytes=size_bytes,
                    bitrate=int(size_bytes * 8 / duration) if duration > 0 else 0,
                    rotation=0,
                    container=str(getattr(container.format, "name", "") or ""),
                )
        except MediaError:
            raise
        except Exception as exc:
            raise MediaError(
                f"Не удалось прочитать видео: {source.name}", details=str(exc)
            ) from exc

    def validate_output(self, path: str | Path) -> MediaInfo:
        """Probe an output file, requiring a usable video stream and duration."""
        info = self.probe(path)
        if info.width <= 0 or info.height <= 0:
            raise MediaError(f"В выходном файле нет видеодорожки: {path}")
        if info.duration <= 0:
            raise MediaError(f"В выходном файле нулевая длительность: {path}")
        return info

    # ------------------------------------------------------------------
    # Audio extraction / decoding
    # ------------------------------------------------------------------
    def extract_audio(
        self,
        source: str | Path,
        dest: str | Path,
        sample_rate: int = 16000,
        channels: int = 1,
        start: float | None = None,
        duration: float | None = None,
        on_progress: ProgressCallback | None = None,
        cancel: object | None = None,
    ) -> Path:
        """Extract a PCM16 WAV track, suitable for Whisper and DSP analysis."""
        ffmpeg, _ = self.ensure_available()
        source_path = Path(source).expanduser()
        destination = Path(dest).expanduser()
        self._validate_source(source_path)
        if _is_cancelled(cancel):
            raise CancelledError("Операция отменена.")
        try:
            sample_rate = int(sample_rate)
            channels = int(channels)
        except (TypeError, ValueError) as exc:
            raise ValueError("sample_rate и channels должны быть целыми числами") from exc
        if sample_rate <= 0 or channels <= 0:
            raise ValueError("sample_rate и channels должны быть положительными")
        destination.parent.mkdir(parents=True, exist_ok=True)

        start_value = max(0.0, _as_float(start)) if start is not None else None
        duration_value = _as_float(duration)
        if duration_value <= 0:
            duration_value = 0.0
        if _is_cancelled(cancel):
            raise CancelledError("Операция отменена.")

        total: float | None = duration_value if duration_value > 0 else None
        if on_progress and total is None:
            try:
                total = max(0.0, self.probe(source_path).duration - (start_value or 0.0))
            except Exception:
                total = None

        args: list[str | Path] = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
        ]
        if on_progress:
            args.extend(["-progress", "pipe:2", "-nostats"])
        if start_value:
            args.extend(["-ss", f"{start_value:.6f}"])
        args.extend(["-i", str(source_path), "-vn", "-sn", "-dn"])
        args.extend(["-acodec", "pcm_s16le", "-ar", str(sample_rate), "-ac", str(channels)])
        if duration_value > 0:
            args.extend(["-t", f"{duration_value:.6f}"])
        args.extend(["-f", "wav", str(destination)])

        existed = destination.exists()
        try:
            self.run_checked(
                args,
                cancel=cancel,
                on_progress=on_progress,
                total_duration=total,
            )
        except Exception:
            if not existed:
                try:
                    destination.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

        if not destination.is_file() or destination.stat().st_size <= 0:
            raise MediaError(
                f"FFmpeg не создал аудиофайл: {destination}",
                hint="Проверьте, что в видео есть звуковая дорожка.",
            )
        logger.info(
            "Аудио извлечено: %s → %s (%s Гц, %s кан.)",
            source_path, destination, sample_rate, channels,
        )
        return destination

    def decode_audio_samples(self, audio_path: str | Path) -> tuple[np.ndarray, int]:
        """Decode a WAV file to mono float32 samples in ``[-1, 1]``.

        Standard PCM WAVs are read with :mod:`wave`; WAVE_FORMAT_IEEE_FLOAT and
        extensible headers (which FFmpeg can emit for ``pcm_f32le``) are parsed
        with a small RIFF fallback so float files work without extra packages.
        """
        path = Path(audio_path).expanduser()
        self._validate_source(path)

        try:
            with wave.open(str(path), "rb") as handle:
                channels = handle.getnchannels()
                sample_width = handle.getsampwidth()
                sample_rate = handle.getframerate()
                frame_count = handle.getnframes()
                compression = handle.getcomptype()
                if compression != "NONE":
                    raise MediaError(
                        f"Сжатый WAV не поддерживается: {path.name}",
                        details=f"compression={compression}",
                    )
                raw = handle.readframes(frame_count)
        except (wave.Error, EOFError) as exc:
            logger.debug("wave не открыл %s (%s), пробуем RIFF-разбор", path, exc)
            return self._decode_wav_manual(path)
        except MediaError:
            raise

        samples = self._decode_pcm_bytes(raw, sample_width, channels)
        if sample_rate <= 0 or channels <= 0:
            raise MediaError(f"Некорректный WAV-заголовок: {path.name}")
        return samples, int(sample_rate)

    @staticmethod
    def _decode_pcm_bytes(raw: bytes, sample_width: int, channels: int) -> np.ndarray:
        if channels <= 0:
            raise MediaError("В WAV указано нулевое число каналов")
        if not raw:
            return np.zeros(0, dtype=np.float32)

        if sample_width == 1:
            values = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            values = (values - 128.0) / 128.0
        elif sample_width == 2:
            values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sample_width == 3:
            if len(raw) % 3:
                raw = raw[: len(raw) - (len(raw) % 3)]
            octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            packed = (
                octets[:, 0].astype(np.int32)
                | (octets[:, 1].astype(np.int32) << 8)
                | (octets[:, 2].astype(np.int32) << 16)
            )
            packed = np.where(packed >= (1 << 23), packed - (1 << 24), packed)
            values = packed.astype(np.float32) / 8_388_608.0
        elif sample_width == 4:
            values = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2_147_483_648.0
        else:
            raise MediaError(f"Неподдерживаемая разрядность WAV: {sample_width * 8} бит")

        usable = (values.size // channels) * channels
        if usable == 0:
            return np.zeros(0, dtype=np.float32)
        values = values[:usable].reshape(-1, channels)
        if channels > 1:
            values = values.mean(axis=1, dtype=np.float32)
        else:
            values = values[:, 0]
        return np.clip(values, -1.0, 1.0).astype(np.float32, copy=False)

    def _decode_wav_manual(self, path: Path) -> tuple[np.ndarray, int]:
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise MediaError(f"Не удалось прочитать WAV: {path}", details=str(exc)) from exc
        if len(payload) < 12 or payload[:4] not in (b"RIFF", b"RF64") or payload[8:12] != b"WAVE":
            raise MediaError(
                f"Файл не является WAV: {path.name}",
                hint="Декодирование поддерживает только WAV/PCM и float WAV.",
            )

        fmt: dict[str, int] | None = None
        data: bytes | None = None
        offset = 12
        while offset + 8 <= len(payload):
            chunk_id = payload[offset : offset + 4]
            chunk_size = struct.unpack_from("<I", payload, offset + 4)[0]
            body = offset + 8
            available = max(0, len(payload) - body)
            take = available if chunk_size == 0 or chunk_size > available else chunk_size
            if chunk_id == b"fmt " and take >= 16:
                tag, channels, rate, _byte_rate, _align, bits = struct.unpack_from(
                    "<HHIIHH", payload, body
                )
                if tag == 0xFFFE and take >= 40:
                    sub_tag = struct.unpack_from("<H", payload, body + 24)[0]
                    tag = sub_tag
                fmt = {"tag": tag, "channels": channels, "rate": rate, "bits": bits}
            elif chunk_id == b"data" and data is None:
                data = payload[body : body + take]
            offset = body + chunk_size + (chunk_size & 1)
            if chunk_size == 0:
                break

        if fmt is None or data is None:
            raise MediaError(f"Повреждён WAV-файл: {path.name}")
        channels = fmt["channels"]
        rate = fmt["rate"]
        bits = fmt["bits"]
        tag = fmt["tag"]
        if channels <= 0 or rate <= 0:
            raise MediaError(f"Некорректный WAV-заголовок: {path.name}")

        if tag == 3:  # IEEE float
            if bits == 32:
                values = np.frombuffer(data, dtype="<f4").astype(np.float32)
            elif bits == 64:
                values = np.frombuffer(data, dtype="<f8").astype(np.float32)
            else:
                raise MediaError(f"Неподдерживаемая float-разрядность WAV: {bits} бит")
            values = np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=-1.0)
        elif tag == 1:  # integer PCM
            return self._decode_pcm_bytes(data, max(1, bits // 8), channels), int(rate)
        else:
            raise MediaError(f"Неподдерживаемый формат WAV (tag={tag})")

        usable = (values.size // channels) * channels
        if usable == 0:
            return np.zeros(0, dtype=np.float32), int(rate)
        values = values[:usable].reshape(-1, channels)
        if channels > 1:
            values = values.mean(axis=1, dtype=np.float32)
        else:
            values = values[:, 0]
        return np.clip(values, -1.0, 1.0).astype(np.float32, copy=False), int(rate)

    # ------------------------------------------------------------------
    # Still frames and proxies
    # ------------------------------------------------------------------
    def extract_frame(
        self,
        source: str | Path,
        at_seconds: float,
        dest: str | Path,
        width: int = 960,
    ) -> Path:
        """Extract one JPEG/PNG frame near ``at_seconds`` (FFmpeg preferred)."""
        source_path = Path(source).expanduser()
        destination = Path(dest).expanduser()
        self._validate_source(source_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        timestamp = max(0.0, _as_float(at_seconds))
        width_value = int(width) if width is not None else 0

        ffmpeg = self._ffmpeg_optional()
        if ffmpeg is None:
            return self._extract_frame_opencv(source_path, timestamp, destination, width_value)

        args: list[str | Path] = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{timestamp:.6f}",
            "-i",
            str(source_path),
            "-frames:v",
            "1",
            "-an",
            "-sn",
        ]
        if width_value > 0:
            args.extend(["-vf", f"scale={width_value}:-2"])
        if destination.suffix.lower() in {".jpg", ".jpeg"}:
            args.extend(["-q:v", "2"])
        args.extend(["-update", "1", str(destination)])
        self.run_checked(args, timeout=120)
        if not destination.is_file() or destination.stat().st_size <= 0:
            raise MediaError(
                f"FFmpeg не создал кадр: {destination}",
                hint="Проверьте, что время кадра находится внутри видео.",
            )
        return destination

    def generate_thumbnail(
        self,
        source: str | Path,
        dest: str | Path,
        at_seconds: float = 0.0,
        width: int = 640,
    ) -> Path:
        """Alias with thumbnail-friendly defaults."""
        return self.extract_frame(source, at_seconds, dest, width=width)

    def _extract_frame_opencv(
        self, source: Path, at_seconds: float, dest: Path, width: int
    ) -> Path:
        try:
            import cv2  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise FFmpegNotFoundError(
                "FFmpeg недоступен, а OpenCV не установлен для извлечения кадра.",
                details=str(exc),
            ) from exc
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            raise MediaError(f"Не удалось открыть видео: {source.name}")
        try:
            capture.set(cv2.CAP_PROP_POS_MSEC, at_seconds * 1000.0)
            ok, frame = capture.read()
            if (not ok or frame is None) and at_seconds > 0:
                capture.set(cv2.CAP_PROP_POS_MSEC, 0.0)
                ok, frame = capture.read()
            if not ok or frame is None:
                raise MediaError(f"Не удалось извлечь кадр: {source.name}")
            if width > 0 and frame.shape[1] != width:
                scale = width / float(frame.shape[1])
                frame = cv2.resize(
                    frame,
                    (width, max(2, int(round(frame.shape[0] * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            suffix = dest.suffix.lower()
            extension = ".png" if suffix == ".png" else ".webp" if suffix == ".webp" else ".jpg"
            if extension == ".jpg":
                ok, encoded = cv2.imencode(extension, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            else:
                ok, encoded = cv2.imencode(extension, frame)
            if not ok:
                raise MediaError(f"Не удалось закодировать кадр: {dest.name}")
            dest.write_bytes(encoded.tobytes())
        finally:
            capture.release()
        return dest

    def make_preview_proxy(
        self,
        source: str | Path,
        dest: str | Path,
        max_height: int = 720,
        on_progress: ProgressCallback | None = None,
        cancel: object | None = None,
    ) -> Path:
        """Create a small H.264/AAC preview proxy, capped at ``max_height``."""
        ffmpeg, _ = self.ensure_available()
        source_path = Path(source).expanduser()
        destination = Path(dest).expanduser()
        self._validate_source(source_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        height_limit = max(16, int(max_height))
        if _is_cancelled(cancel):
            raise CancelledError("Операция отменена.")

        info: MediaInfo | None = None
        try:
            info = self.probe(source_path)
        except Exception:
            info = None

        scale_filter: str | None = None
        total: float | None = None
        if info is not None:
            total = info.duration
            if info.width > 0 and info.height > 0 and info.height > height_limit:
                target_height = height_limit - (height_limit % 2)
                target_width = int(round(info.width * target_height / info.height))
                target_width = max(2, target_width - (target_width % 2))
                scale_filter = f"scale={target_width}:{target_height}"
        if scale_filter is None:
            # Let FFmpeg's expression evaluator avoid upscaling.  The comma is
            # escaped because it separates filters in a filtergraph.
            scale_filter = f"scale=-2:min({height_limit}\\,ih)"

        args: list[str | Path] = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
        ]
        if on_progress:
            args.extend(["-progress", "pipe:2", "-nostats"])
        args.extend(
            [
                "-i",
                str(source_path),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-vf",
                scale_filter,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "26",
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if destination.suffix.lower() in {".mp4", ".m4v", ".mov"}:
            args.extend(["-movflags", "+faststart"])
        args.extend(["-c:a", "aac", "-b:a", "96k", str(destination)])

        existed = destination.exists()
        try:
            self.run_checked(
                args,
                cancel=cancel,
                on_progress=on_progress,
                total_duration=total,
            )
        except Exception:
            if not existed:
                try:
                    destination.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        if not destination.is_file() or destination.stat().st_size <= 0:
            raise MediaError(f"FFmpeg не создал preview-файл: {destination}")
        logger.info("Preview создан: %s → %s", source_path, destination)
        return destination

    # ------------------------------------------------------------------
    # Tool introspection
    # ------------------------------------------------------------------
    def ffmpeg_version(self) -> str:
        with self._lock:
            if self._version:
                return self._version
        ffmpeg, _ = self.ensure_available()
        result = self.run_checked(
            [ffmpeg, "-hide_banner", "-version"], timeout=20, capture_stdout=True
        )
        text = result.stdout or result.stderr or ""
        first_line = text.splitlines()[0] if text.splitlines() else ""
        match = _TOOL_VERSION_RE.search(first_line)
        version = match.group(1) if match else (first_line.strip() or "unknown")
        with self._lock:
            self._version = version
        return version

    def has_filter(self, name: str) -> bool:
        """Return whether the bundled FFmpeg exposes an audio/video filter."""
        wanted = (name or "").strip()
        if not wanted:
            return False
        try:
            ffmpeg, _ = self.ensure_available()
        except FFmpegNotFoundError:
            return False

        with self._lock:
            if self._filters is None:
                try:
                    result = self.run_checked(
                        [ffmpeg, "-hide_banner", "-filters"],
                        timeout=20,
                        capture_stdout=True,
                    )
                    filters: set[str] = set()
                    for line in (result.stdout or "").splitlines():
                        parts = line.split()
                        if len(parts) >= 3 and re.fullmatch(r"[TSC.]{1,4}", parts[0]):
                            if "->" in parts[2] or "|" in parts[2] or "=" in parts[2]:
                                filters.add(parts[1])
                    self._filters = filters
                except Exception as exc:
                    logger.warning("Не удалось получить список фильтров FFmpeg: %s", exc)
                    self._filters = set()
            return wanted in self._filters


__all__ = ["MediaService"]
