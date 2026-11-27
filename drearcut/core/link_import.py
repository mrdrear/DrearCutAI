"""Import videos from YouTube, VK Video and other services via yt-dlp.

The downloader is a managed component: the app installs the standalone
``yt-dlp.exe`` into its own data folder and never relies on a system Python or
a manually installed tool.  Downloaded files are stored in ``downloads/`` and
then follow the exact same local analysis pipeline as picked files.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Callable, Iterable
from urllib.parse import urlparse

from ..errors import LinkImportError
from ..paths import downloads_dir, find_ffmpeg, temp_dir
from .components import ComponentManager
from .download_utils import CancelledDownload

log = logging.getLogger(__name__)

ProgressCallback = Callable[[dict], None]

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}

PROVIDERS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("youtube.com", "youtu.be", "youtube-nocookie.com"), "YouTube"),
    (("vk.com", "vkvideo.ru", "vk.ru"), "VK Видео"),
    (("rutube.ru",), "Rutube"),
    (("dzen.ru", "zen.yandex.ru"), "Дзен"),
    (("tiktok.com",), "TikTok"),
    (("instagram.com",), "Instagram"),
    (("twitter.com", "x.com"), "X"),
    (("vimeo.com",), "Vimeo"),
    (("twitch.tv",), "Twitch"),
    (("ok.ru", "odnoklassniki.ru"), "Одноклассники"),
    (("mail.ru", "my.mail.ru"), "Mail.ru"),
    (("facebook.com", "fb.watch"), "Facebook"),
    (("boosty.to",), "Boosty"),
)

_PERCENT_RE = re.compile(r"\[download\]\s+([0-9]+(?:\.[0-9]+)?)%")
_SIZE_RE = re.compile(r"\bof\s+~?\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?i?B)")
_SPEED_RE = re.compile(r"\bat\s+([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?i?B)/s")
_UNITS = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "TiB": 1024**4}


def _human_bytes(value: int) -> str:
    size = float(max(0, value))
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if size < 1024 or unit == "ГБ":
            return f"{size:.1f} {unit}".replace(".0 ", " ")
        size /= 1024.0
    return f"{size:.1f} ГБ"


_INVALID_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


@dataclass
class LinkVideoInfo:
    url: str
    title: str
    duration: float = 0.0
    uploader: str = ""
    webpage_url: str = ""
    thumbnail: str = ""


def normalize_url(raw: str) -> str:
    """Return a canonical http(s) URL or raise a user-facing ValueError."""
    value = (raw or "").strip().strip("\"'")
    if not value:
        raise ValueError("Вставьте ссылку на видео.")
    if any(character.isspace() for character in value):
        raise ValueError("Ссылка не должна содержать пробелы.")
    if not re.match(r"^https?://", value, re.IGNORECASE):
        if re.match(r"^(?:www\.)?[A-Za-z0-9.-]+\.[A-Za-z]{2,}/", value):
            value = "https://" + value
        else:
            raise ValueError("Нужна полная ссылка, например https://youtube.com/watch?v=…")
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower()
    if parsed.scheme.lower() not in ("http", "https") or not host or "." not in host:
        raise ValueError("Не удалось распознать адрес видео.")
    if host in {"localhost", "0.0.0.0"} or host.endswith(".localhost"):
        raise ValueError("Локальные адреса не поддерживаются.")
    try:
        address = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        address = None
    if address is not None and (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_reserved
    ):
        raise ValueError("Локальные адреса не поддерживаются.")
    return value


def provider_label(url: str) -> str:
    try:
        host = (urlparse(normalize_url(url)).hostname or "").lower()
    except ValueError:
        host = (urlparse(url).hostname or "").lower()
    for suffixes, label in PROVIDERS:
        if any(host == suffix or host.endswith("." + suffix) for suffix in suffixes):
            return label
    return "Другой сервис"


def safe_video_stem(title: str, *, max_length: int = 88) -> str:
    stem = _INVALID_FILENAME.sub(" ", title or "")
    stem = re.sub(r"\s+", " ", stem).strip(" .")
    stem = stem[:max_length].rstrip(" .")
    if not stem:
        stem = "video"
    if stem.split(".")[0].upper() in _RESERVED_NAMES:
        stem = f"video {stem}"
    return stem


def unique_path(directory: Path, stem: str, suffix: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}{suffix}"
    counter = 2
    while candidate.exists():
        candidate = directory / f"{stem} ({counter}){suffix}"
        counter += 1
    return candidate


def parse_progress_line(line: str) -> dict | None:
    """Parse a yt-dlp ``[download] ...`` line into percent/bytes/speed."""
    match = _PERCENT_RE.search(line)
    if not match:
        return None
    try:
        percent = max(0.0, min(100.0, float(match.group(1))))
    except ValueError:
        return None
    total = 0
    size = _SIZE_RE.search(line)
    if size:
        try:
            total = int(float(size.group(1)) * _UNITS.get(size.group(2), 1))
        except ValueError:
            total = 0
    speed = 0.0
    speed_match = _SPEED_RE.search(line)
    if speed_match:
        try:
            speed = float(speed_match.group(1)) * _UNITS.get(speed_match.group(2), 1)
        except ValueError:
            speed = 0.0
    return {"percent": percent, "total": total, "speed": speed}


def _clean_error(lines: Iterable[str]) -> str:
    cleaned = [_ANSI_RE.sub("", line).strip() for line in lines]
    errors = [line for line in cleaned if line.startswith("ERROR:")]
    selected = errors[-4:] if errors else [line for line in cleaned if line][-8:]
    return "\n".join(selected)[-4000:]


def _failure(text: str) -> LinkImportError:
    lower = text.lower()
    if "sign in" in lower or "not a bot" in lower or "confirm you" in lower:
        return LinkImportError(
            "YouTube просит подтвердить, что запрос сделан человеком.",
            hint=(
                "Откройте видео в браузере и убедитесь, что оно доступно без входа. "
                "Если сервис требует аккаунт, скачайте файл вручную и добавьте его с компьютера."
            ),
            details=text,
        )
    if "private video" in lower or "video unavailable" in lower or "removed" in lower:
        return LinkImportError(
            "Видео недоступно по этой ссылке.",
            hint="Проверьте доступ: ролик мог быть удалён, скрыт или ограничен по региону.",
            details=text,
        )
    if "unsupported url" in lower or "no video formats" in lower:
        return LinkImportError(
            "Сервис не поддерживает эту ссылку.",
            hint="Вставьте прямую ссылку на страницу видео, а не на профиль или плейлист.",
            details=text,
        )
    if "javascript runtime" in lower or "js runtime" in lower or "n challenge" in lower:
        return LinkImportError(
            "YouTube не смог обработать защиту видео.",
            hint=(
                "Попробуйте другую ссылку или скачайте файл через браузер. "
                "Если на компьютере есть Node.js или Deno, приложение использует его автоматически."
            ),
            details=text,
        )
    if "ffmpeg" in lower:
        return LinkImportError(
            "Для склейки видео нужен FFmpeg.",
            hint="Установите компонент FFmpeg в разделе «AI и модели».",
            details=text,
        )
    return LinkImportError(
        "Не удалось скачать видео по ссылке.",
        hint=(
            "Проверьте интернет и откройте ссылку в браузере. "
            "Некоторые сервисы требуют входа или блокируют автоматические загрузки."
        ),
        details=text,
    )


class LinkImportService:
    """Download a single public video with the managed yt-dlp executable."""

    def __init__(self, components: ComponentManager | None = None):
        self.components = components or ComponentManager()

    # ------------------------------------------------------------------
    # Tool discovery
    # ------------------------------------------------------------------
    def executable(self) -> Path:
        path = self.components.ytdlp_path()
        if not path or not self.components.ytdlp_ready():
            raise LinkImportError(
                "Загрузчик видео не установлен.",
                hint="Откройте «AI и модели» и установите компонент «Загрузчик по ссылке».",
            )
        return path

    def available(self) -> bool:
        try:
            return bool(self.components.ytdlp_path()) and self.components.ytdlp_ready()
        except Exception:
            return False

    @staticmethod
    def _no_window_flags() -> int:
        return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

    @staticmethod
    def _js_runtime_args() -> list[str]:
        """Enable an installed JS runtime, which YouTube increasingly needs."""
        candidates: list[tuple[str, list[Path]]] = [
            (
                "deno",
                [
                    Path(os.environ.get("LOCALAPPDATA", "")) / "Deno" / "bin" / "deno.exe",
                    Path.home() / ".deno" / "bin" / "deno.exe",
                ],
            ),
            (
                "node",
                [
                    Path(os.environ.get("ProgramFiles", "")) / "nodejs" / "node.exe",
                    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "nodejs" / "node.exe",
                ],
            ),
            ("bun", [Path.home() / ".bun" / "bin" / "bun.exe"]),
        ]
        for name, paths in candidates:
            on_path = shutil.which(name)
            if on_path:
                return ["--js-runtimes", name]
            for path in paths:
                if path.is_file():
                    return ["--js-runtimes", f"{name}:{path}"]
        return []

    def _base_command(self, executable: Path) -> list[str]:
        return [
            str(executable),
            "--no-playlist",
            "--no-warnings",
            "--no-colors",
            "--socket-timeout",
            "20",
            "--retries",
            "5",
            "--fragment-retries",
            "5",
            *self._js_runtime_args(),
        ]

    # ------------------------------------------------------------------
    # Process plumbing
    # ------------------------------------------------------------------
    @staticmethod
    def _terminate(process: subprocess.Popen) -> None:
        if process.poll() is not None:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=12,
                    creationflags=LinkImportService._no_window_flags(),
                )
            else:
                process.terminate()
        except Exception:
            log.debug("Could not terminate yt-dlp process", exc_info=True)
        try:
            process.wait(timeout=8)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass

    def _spawn(
        self, command: list[str], cancel: Event | None, *, stall_timeout: float
    ) -> tuple[subprocess.Popen, Iterable[str]]:
        log.info("Running URL downloader: %s", " ".join(command[:2]))
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=self._no_window_flags(),
            )
        except OSError as exc:
            raise LinkImportError(
                "Не удалось запустить загрузчик видео.",
                hint="Переустановите компонент «Загрузчик по ссылке» в разделе «AI и модели».",
                details=str(exc),
            ) from exc
        assert process.stdout is not None
        lines: queue.Queue[str | None] = queue.Queue()

        def reader() -> None:
            try:
                for line in process.stdout:
                    lines.put(line)
            except Exception:
                log.debug("yt-dlp output reader stopped", exc_info=True)
            finally:
                lines.put(None)

        threading.Thread(target=reader, name="yt-dlp-output", daemon=True).start()

        def iterator() -> Iterable[str]:
            last_output = time.monotonic()
            while True:
                if cancel is not None and cancel.is_set():
                    self._terminate(process)
                    raise CancelledDownload("Загрузка видео отменена")
                try:
                    line = lines.get(timeout=0.25)
                except queue.Empty:
                    if time.monotonic() - last_output > stall_timeout:
                        self._terminate(process)
                        raise LinkImportError(
                            "Сервис не отвечает.",
                            hint="Проверьте интернет и повторите попытку.",
                        )
                    continue
                if line is None:
                    return
                last_output = time.monotonic()
                yield line.rstrip("\r\n")

        return process, iterator()

    # ------------------------------------------------------------------
    # Probe / download
    # ------------------------------------------------------------------
    def probe(self, url: str, *, cancel: Event | None = None) -> LinkVideoInfo:
        url = normalize_url(url)
        executable = self.executable()
        command = self._base_command(executable) + [
            "--dump-single-json",
            "--skip-download",
            url,
        ]
        process, lines = self._spawn(command, cancel, stall_timeout=180)
        collected = list(lines)
        code = process.wait(timeout=20)
        output = "\n".join(collected)
        if code != 0:
            raise _failure(_clean_error(collected))
        start = output.find("{")
        if start < 0:
            raise _failure(output)
        try:
            payload, _ = json.JSONDecoder().raw_decode(output[start:])
        except json.JSONDecodeError:
            raise _failure(output)
        if payload.get("_type") == "playlist":
            raise LinkImportError(
                "Это ссылка на плейлист.",
                hint="Вставьте ссылку на одно видео — приложение создаёт отдельный проект для каждого ролика.",
            )
        title = str(payload.get("title") or payload.get("fulltitle") or "Видео по ссылке").strip()
        duration = 0.0
        try:
            duration = float(payload.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        return LinkVideoInfo(
            url=url,
            title=title[:200],
            duration=max(0.0, duration),
            uploader=str(payload.get("uploader") or payload.get("channel") or "")[:120],
            webpage_url=str(payload.get("webpage_url") or url),
            thumbnail=str(payload.get("thumbnail") or ""),
        )

    @staticmethod
    def _format_selector(max_height: int) -> str:
        if max_height > 0:
            cap = f"[height<={int(max_height)}]"
            return (
                f"bv*{cap}[vcodec^=avc1]+ba[ext=m4a]/"
                f"b{cap}[vcodec^=avc1]/"
                f"bv*{cap}+ba/b{cap}"
            )
        return "bv*[vcodec^=avc1]+ba[ext=m4a]/bv*+ba/b"

    @staticmethod
    def _find_result(temp: Path, token: str, final_path_file: Path) -> Path:
        if final_path_file.is_file():
            content = final_path_file.read_text(encoding="utf-8", errors="replace")
            for line in reversed(content.splitlines()):
                raw = line.strip().strip("\"'")
                if not raw:
                    continue
                path = Path(raw)
                if not path.is_absolute():
                    path = (temp / path).resolve()
                if path.is_file() and path.stat().st_size > 0:
                    return path
        candidates = [
            path
            for path in temp.glob(f"{token}.*")
            if path.is_file()
            and path.suffix.lower() in VIDEO_SUFFIXES
            and not path.name.endswith(".part")
            and path.stat().st_size > 0
        ]
        if not candidates:
            candidates = [
                path
                for path in temp.iterdir()
                if path.is_file()
                and path.suffix.lower() in VIDEO_SUFFIXES
                and path.stat().st_size > 0
            ]
        if not candidates:
            raise LinkImportError(
                "Загрузка завершилась, но видеофайл не найден.",
                hint="Попробуйте ещё раз или скачайте видео вручную.",
            )
        return max(candidates, key=lambda item: item.stat().st_size)

    def download(
        self,
        info: LinkVideoInfo,
        *,
        max_height: int = 1080,
        progress: ProgressCallback | None = None,
        cancel: Event | None = None,
    ) -> dict:
        executable = self.executable()
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise LinkImportError(
                "Для загрузки нужен FFmpeg.",
                hint="Установите FFmpeg в разделе «AI и модели» и повторите попытку.",
            )
        token = "video_" + uuid.uuid4().hex[:10]
        work = Path(tempfile.mkdtemp(prefix="link_", dir=str(temp_dir())))
        final_path_file = work / "final_path.txt"
        output_template = work / f"{token}.%(ext)s"
        command = self._base_command(executable) + [
            "--newline",
            "--progress",
            "--ffmpeg-location",
            str(ffmpeg.parent),
            "--format",
            self._format_selector(max_height),
            "--merge-output-format",
            "mp4/mkv",
            "--print-to-file",
            "after_move:filepath",
            str(final_path_file),
            "--output",
            str(output_template),
            info.url,
        ]

        def emit(payload: dict) -> None:
            if not progress:
                return
            try:
                progress(payload)
            except Exception:
                log.debug("Link download progress callback raised", exc_info=True)

        collected: list[str] = []
        highest = 0.0
        started = time.monotonic()
        try:
            process, lines = self._spawn(command, cancel, stall_timeout=300)
            emit(
                {
                    "phase": "download",
                    "message": f"Скачиваем: {info.title[:90]}",
                    "progress": 0.06,
                    "title": info.title,
                }
            )
            for line in lines:
                if line:
                    collected.append(line)
                parsed = parse_progress_line(line)
                if parsed:
                    fraction = parsed["percent"] / 100.0
                    highest = max(highest, fraction)
                    total_bytes = int(parsed["total"] or 0)
                    done_bytes = int(fraction * total_bytes) if total_bytes else 0
                    detail_parts = [f"{parsed['percent']:.1f}%"]
                    if done_bytes and total_bytes:
                        detail_parts.append(
                            f"{_human_bytes(done_bytes)} из {_human_bytes(total_bytes)}"
                        )
                    elif done_bytes:
                        detail_parts.append(_human_bytes(done_bytes))
                    if parsed["speed"] > 0:
                        detail_parts.append(f"{_human_bytes(int(parsed['speed']))}/с")
                    emit(
                        {
                            "phase": "download",
                            "message": f"Скачиваем: {info.title[:90]}",
                            "progress": 0.06 + 0.86 * highest,
                            "percent": parsed["percent"],
                            "done": done_bytes,
                            "total": total_bytes,
                            "speed": parsed["speed"],
                            "detail": " · ".join(detail_parts),
                        }
                    )
                    continue
                if any(
                    marker in line
                    for marker in ("[Merger]", "[VideoRemuxer]", "[ExtractAudio]", "[VideoConvertor]")
                ):
                    emit(
                        {
                            "phase": "merge",
                            "message": "Объединяем видео и звук…",
                            "progress": 0.93,
                        }
                    )
            code = process.wait(timeout=30)
            if code != 0:
                raise _failure(_clean_error(collected))
            if cancel is not None and cancel.is_set():
                raise CancelledDownload("Загрузка видео отменена")
            source = self._find_result(work, token, final_path_file)
            emit(
                {
                    "phase": "finalize",
                    "message": "Сохраняем видеофайл…",
                    "progress": 0.97,
                }
            )
            stem = safe_video_stem(info.title)
            suffix = source.suffix.lower() if source.suffix.lower() in VIDEO_SUFFIXES else ".mp4"
            target = unique_path(downloads_dir(), stem, suffix)
            shutil.move(str(source), str(target))
            if not target.is_file() or target.stat().st_size <= 0:
                raise LinkImportError(
                    "Не удалось сохранить скачанное видео.",
                    hint="Проверьте свободное место и права на папку данных.",
                )
            elapsed = max(0.1, time.monotonic() - started)
            log.info(
                "Downloaded %s via yt-dlp: %s bytes in %.1fs -> %s",
                info.webpage_url,
                target.stat().st_size,
                elapsed,
                target,
            )
            emit(
                {
                    "phase": "done",
                    "message": "Видео загружено",
                    "progress": 1.0,
                    "path": str(target),
                    "title": info.title,
                }
            )
            return {
                "path": str(target),
                "title": info.title,
                "url": info.webpage_url,
                "duration": info.duration,
                "uploader": info.uploader,
                "bytes": target.stat().st_size,
            }
        finally:
            shutil.rmtree(work, ignore_errors=True)
