"""Resumable downloads, hashing and safe archive extraction."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import time
import zipfile
from pathlib import Path
from threading import Event
from typing import Callable

import requests

log = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, float], None]
CHUNK = 1024 * 1024
USER_AGENT = "DrearCutAI/1.0 (Windows; local video editor)"


class CancelledDownload(Exception):
    pass


def content_length(url: str, timeout: int = 30) -> int:
    try:
        with requests.get(
            url,
            stream=True,
            timeout=timeout,
            headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
            allow_redirects=True,
        ) as response:
            response.raise_for_status()
            return int(response.headers.get("Content-Length") or 0)
    except Exception:
        return 0


def free_space_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(str(probe)).free)
    except OSError:
        return 0


def ensure_space(target: Path, required: int, reserve: int = 1_500_000_000) -> None:
    available = free_space_bytes(target)
    if available and available < required + reserve:
        from ..errors import ModelDownloadError

        raise ModelDownloadError(
            "Недостаточно свободного места на диске.",
            hint=(
                f"Нужно минимум {format_gib(required + reserve)}, "
                f"свободно {format_gib(available)}."
            ),
        )


def format_gib(value: int) -> str:
    return f"{value / (1024 ** 3):.1f} ГБ"


def sha256_file(path: Path, cancel: Event | None = None, progress: Callable[[float], None] | None = None) -> str:
    digest = hashlib.sha256()
    total = max(1, path.stat().st_size)
    read = 0
    with path.open("rb") as handle:
        while True:
            if cancel is not None and cancel.is_set():
                raise CancelledDownload("Проверка файла отменена")
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            read += len(chunk)
            if progress:
                progress(min(1.0, read / total))
    return digest.hexdigest()


def download_file(
    url: str,
    destination: Path,
    *,
    expected_size: int = 0,
    expected_sha256: str = "",
    progress: ProgressCallback | None = None,
    cancel: Event | None = None,
    retries: int = 3,
    timeout: tuple[int, int] = (30, 180),
) -> Path:
    """Download with HTTP Range resume, live progress and optional hash verification.

    The final file is only created after verification. A ``.part`` file survives
    cancellation/crash and is resumed on the next attempt when the server allows it.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    expected_size = int(expected_size or 0)
    ensure_space(destination.parent, max(expected_size, 1))
    last_error: Exception | None = None

    for attempt in range(1, retries + 1):
        if cancel is not None and cancel.is_set():
            raise CancelledDownload("Загрузка отменена")
        existing = part.stat().st_size if part.exists() else 0
        if expected_size and existing > expected_size:
            part.unlink(missing_ok=True)
            existing = 0
        if destination.is_file():
            if not expected_size or destination.stat().st_size == expected_size:
                if not expected_sha256 or sha256_file(destination, cancel=cancel) == expected_sha256.lower():
                    return destination
            destination.unlink(missing_ok=True)
        headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
        if existing:
            headers["Range"] = f"bytes={existing}-"
        try:
            with requests.get(
                url,
                stream=True,
                timeout=timeout,
                headers=headers,
                allow_redirects=True,
            ) as response:
                if response.status_code == 416 and expected_size and existing == expected_size:
                    pass
                else:
                    response.raise_for_status()
                    if existing and response.status_code != 206:
                        log.warning("Server ignored Range for %s; restarting download", url)
                        part.unlink(missing_ok=True)
                        existing = 0
                    total = expected_size
                    if not total:
                        length = int(response.headers.get("Content-Length") or 0)
                        total = existing + length if length else 0
                    downloaded = existing
                    started = time.monotonic()
                    last_emit = 0.0
                    mode = "ab" if existing and response.status_code == 206 else "wb"
                    with part.open(mode) as handle:
                        for chunk in response.iter_content(CHUNK):
                            if cancel is not None and cancel.is_set():
                                raise CancelledDownload("Загрузка отменена")
                            if not chunk:
                                continue
                            handle.write(chunk)
                            downloaded += len(chunk)
                            now = time.monotonic()
                            if progress and (now - last_emit > 0.15 or downloaded == total):
                                speed = downloaded / max(0.001, now - started)
                                progress(downloaded, total, speed)
                                last_emit = now
                    if total and downloaded < total:
                        raise IOError(
                            f"Загрузка прервана: {downloaded} из {total} байт"
                        )
            if expected_size and part.stat().st_size != expected_size:
                raise IOError(
                    f"Размер файла не совпадает: {part.stat().st_size} вместо {expected_size}"
                )
            if expected_sha256:
                if progress:
                    progress(part.stat().st_size, part.stat().st_size, 0.0)
                actual = sha256_file(part, cancel=cancel)
                if actual.lower() != expected_sha256.lower():
                    part.unlink(missing_ok=True)
                    raise IOError(
                        "SHA-256 не совпал. Файл повреждён или изменился на сервере."
                    )
            os.replace(part, destination)
            return destination
        except CancelledDownload:
            raise
        except Exception as exc:
            last_error = exc
            log.warning("Download attempt %s/%s failed for %s: %s", attempt, retries, url, exc)
            if attempt < retries:
                time.sleep(min(6, attempt * 2))
    raise IOError(f"Не удалось скачать файл: {last_error}")


def safe_extract_zip(archive: Path, target_dir: Path, cancel: Event | None = None) -> None:
    """Extract a ZIP while preventing path traversal and symlink escapes."""
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if cancel is not None and cancel.is_set():
                raise CancelledDownload("Установка отменена")
            name = member.filename
            if not name or name.endswith("/"):
                continue
            destination = (target_dir / name).resolve()
            if not str(destination).startswith(str(target_dir) + os.sep):
                raise IOError(f"Небезопасный путь в архиве: {name}")
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output, length=4 * 1024 * 1024)


def copy_tree_contents(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        destination = target / item.name
        if item.is_dir():
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(item, destination)
        else:
            shutil.copy2(item, destination)


def remove_tree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
