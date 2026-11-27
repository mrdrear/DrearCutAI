"""Background Qt workers: imports, exports, previews, downloads."""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from threading import Event
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

from ..core.components import ComponentManager
from ..core.database import Database
from ..core.download_utils import CancelledDownload, free_space_bytes
from ..core.exporter import ExportResult, ExportService
from ..core.link_import import LinkImportService, LinkVideoInfo
from ..core.media import MediaService
from ..core.model_manager import ModelManager
from ..core.models import (
    AnalysisBundle,
    ClipRecord,
    ExportOptions,
    MediaInfo,
    ProjectRecord,
    format_duration,
)
from ..errors import DrearCutError, friendly_error
from ..paths import cache_dir

log = logging.getLogger(__name__)


class FunctionTask(QThread):
    """Run a callable in a thread and translate failures into friendly text."""

    progress = Signal(object)
    succeeded = Signal(object)
    failed = Signal(str, str, str, str)

    def __init__(self, function: Callable[[Callable[[Any], None]], Any], parent=None):
        super().__init__(parent)
        self._function = function
        self._cancelled_message = ""

    def run(self) -> None:  # noqa: D401
        try:
            result = self._function(self.progress.emit)
            if not self.isInterruptionRequested():
                self.succeeded.emit(result)
        except CancelledDownload as exc:
            log.info("Background task cancelled: %s", exc)
        except InterruptedError:
            log.info("Background task interrupted")
        except DrearCutError as exc:
            log.warning("Background task failed: %s (%s)", exc.message, exc.details)
            self.failed.emit(exc.title, exc.message, exc.hint, exc.details)
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("Unhandled background task failure")
            title, message, hint = friendly_error(exc)
            details = "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            )
            self.failed.emit(title, message, hint, details[-6000:])


# ---------------------------------------------------------------------------
# Project import
# ---------------------------------------------------------------------------
def import_projects(
    db: Database,
    paths: list[str],
    *,
    preset_id: str,
    progress: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    media = MediaService()
    created: list[ProjectRecord] = []
    errors: list[tuple[str, str]] = []
    thumbnail_root = cache_dir("thumbnails")
    for index, raw in enumerate(paths):
        path = Path(raw)
        if progress:
            progress(
                {
                    "current": index + 1,
                    "total": len(paths),
                    "message": f"Проверка {path.name}",
                    "progress": index / max(1, len(paths)),
                }
            )
        if not path.is_file():
            errors.append((path.name, "Файл не найден."))
            continue
        try:
            info: MediaInfo = media.probe(path)
        except Exception as exc:
            log.warning("Could not import %s: %s", path, exc)
            errors.append((path.name, str(exc)))
            continue
        project = ProjectRecord(
            name=path.stem[:120],
            source_path=str(path),
            duration=info.duration,
            width=info.width,
            height=info.height,
            fps=info.fps,
            has_audio=info.has_audio,
            preset_id=preset_id,
            status="new",
        )
        try:
            db.create_project(project)
        except Exception as exc:
            log.exception("Could not create project for %s", path)
            errors.append((path.name, f"Не удалось сохранить проект: {exc}"))
            continue
        try:
            target = thumbnail_root / f"{project.id}.jpg"
            at = min(max(0.4, info.duration * 0.08), max(0.5, info.duration - 0.5))
            media.extract_frame(path, at, target, width=640)
            if target.is_file():
                project.thumbnail_path = str(target)
                db.update_project_fields(project.id, thumbnail_path=str(target))
        except Exception:
            log.debug("Thumbnail extraction failed for %s", path, exc_info=True)
        created.append(project)
        if progress:
            progress(
                {
                    "current": index + 1,
                    "total": len(paths),
                    "message": f"Добавлено: {project.display_name}",
                    "progress": (index + 1) / max(1, len(paths)),
                }
            )
    return {"projects": created, "errors": errors}


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
class ExportTask(FunctionTask):
    def __init__(
        self,
        db: Database,
        project: ProjectRecord,
        clips: list[ClipRecord],
        options: ExportOptions,
        *,
        parent=None,
    ):
        self.cancel_event = Event()
        self.pause_event = Event()
        self.db = db
        self.project = project
        self.clips = clips
        self.options = options

        def run(emit):
            service = ExportService(db)
            return service.export_clips(
                project,
                clips,
                options,
                progress=emit,
                cancel=self.cancel_event,
                pause=self.pause_event,
            )

        super().__init__(run, parent)

    def cancel(self) -> None:
        self.cancel_event.set()

    def pause(self, paused: bool) -> None:
        if paused:
            self.pause_event.set()
        else:
            self.pause_event.clear()


class PreviewTask(FunctionTask):
    def __init__(
        self,
        db: Database,
        project: ProjectRecord,
        clip: ClipRecord,
        options: ExportOptions,
        *,
        parent=None,
    ):
        self.cancel_event = Event()
        self.db = db
        self.project = project
        self.clip = clip
        self.options = options

        def run(emit):
            service = ExportService(db)
            return service.render_preview(
                project,
                clip,
                options,
                progress=emit,
                cancel=self.cancel_event,
            )

        super().__init__(run, parent)

    def cancel(self) -> None:
        self.cancel_event.set()


# ---------------------------------------------------------------------------
# Model / component downloads
# ---------------------------------------------------------------------------
class DownloadTask(FunctionTask):
    def __init__(
        self,
        kind: str,
        identifier: str = "",
        *,
        parent=None,
    ):
        self.kind = kind
        self.identifier = identifier
        self.cancel_event = Event()
        self.models = ModelManager()
        self.components = ComponentManager()

        def run(emit):
            if kind == "vlm":
                return self.models.install_vlm(identifier, progress=emit, cancel=self.cancel_event)
            if kind == "whisper":
                return self.models.install_whisper(identifier, progress=emit, cancel=self.cancel_event)
            if kind == "ffmpeg":
                return self.components.install_ffmpeg(progress=emit, cancel=self.cancel_event)
            if kind == "ytdlp":
                return self.components.install_ytdlp(progress=emit, cancel=self.cancel_event)
            if kind == "llama":
                return self.components.install_llama(
                    self.identifier or "auto",
                    progress=emit,
                    cancel=self.cancel_event,
                )
            raise ValueError(f"Неизвестный тип загрузки: {kind}")

        super().__init__(run, parent)

    def cancel(self) -> None:
        self.cancel_event.set()


# ---------------------------------------------------------------------------
# Video links (YouTube, VK, etc.)
# ---------------------------------------------------------------------------
class LinkProbeTask(FunctionTask):
    """Fetch title/duration for a link without downloading the video."""

    def __init__(self, url: str, *, parent=None):
        self.url = url
        self.service = LinkImportService()

        def run(emit):
            emit(
                {
                    "phase": "probe",
                    "progress": 0.05,
                    "message": "Проверяем ссылку и доступность видео…",
                }
            )
            return self.service.probe(self.url)

        super().__init__(run, parent)


class LinkDownloadTask(FunctionTask):
    """Download a public video with the managed yt-dlp component."""

    def __init__(
        self,
        url: str,
        *,
        max_height: int = 1080,
        info: LinkVideoInfo | None = None,
        parent=None,
    ):
        self.url = url
        self.max_height = max(0, int(max_height))
        self.info = info
        self.cancel_event = Event()
        self.service = LinkImportService()

        def run(emit):
            video = self.info
            if video is None or video.url != self.url:
                emit(
                    {
                        "phase": "probe",
                        "progress": 0.03,
                        "message": "Сервис проверяет ссылку…",
                    }
                )
                video = self.service.probe(self.url, cancel=self.cancel_event)
            return self.service.download(
                video,
                max_height=self.max_height,
                progress=emit,
                cancel=self.cancel_event,
            )

        super().__init__(run, parent)

    def cancel(self) -> None:
        self.cancel_event.set()


class VerifyModelTask(FunctionTask):
    def __init__(self, model_id: str, *, parent=None):
        self.model_id = model_id
        self.models = ModelManager()

        def run(emit):
            def progress(value: float):
                emit({"phase": "verify", "progress": value, "message": "Проверка контрольной суммы"})

            ok = self.models.verify_vlm(self.model_id, progress=progress)
            return {"ok": ok, "model_id": self.model_id}

        super().__init__(run, parent)


def disk_space_report(paths: list[Path]) -> dict[str, int]:
    result: dict[str, int] = {}
    for path in paths:
        try:
            result[str(path)] = free_space_bytes(path)
        except Exception:
            result[str(path)] = 0
    return result


def export_summary(result: ExportResult) -> str:
    if not result.files:
        return "Файлы не созданы."
    lines = [f"Экспортировано файлов: {len(result.files)}"]
    for path in result.files[:8]:
        lines.append(path.name)
    if len(result.files) > 8:
        lines.append(f"…и ещё {len(result.files) - 8}")
    return "\n".join(lines)
