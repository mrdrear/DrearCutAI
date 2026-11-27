"""Persistent sequential analysis queue used by the desktop application."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any

from PySide6.QtCore import QObject, Signal

from ..config import get_settings
from ..core.analyzer import AnalysisCancelled, AnalysisOptions, AnalysisPipeline
from ..core.database import Database
from ..core.models import JobRecord, ProjectRecord
from ..errors import DrearCutError, friendly_error

log = logging.getLogger(__name__)

ACTIVE_STATUSES = ("queued", "running", "pausing", "paused", "cancelling")
TERMINAL_STATUSES = ("done", "failed", "cancelled")


class AnalysisQueue(QObject):
    """Run analyses one-by-one in a background thread.

    Analyses are deliberately serialised: loading two Qwen3-VL models and two
    Whisper instances at once would exhaust the 4–8 GB GPUs this application
    targets. The queue persists every job in SQLite and the pipeline itself
    persists stage checkpoints, so a crash or a closed app can resume later.
    """

    jobChanged = Signal(object)  # JobRecord
    progress = Signal(str, object)  # project_id, payload
    projectChanged = Signal(str)  # project_id
    stateChanged = Signal()
    errorRaised = Signal(str, str, str, str)

    def __init__(self, db: Database, parent: QObject | None = None):
        super().__init__(parent)
        self.db = db
        self.settings = get_settings()
        self._condition = threading.Condition()
        self._pending: list[str] = []
        self._thread: threading.Thread | None = None
        self._shutdown = False
        self._queue_paused = False
        self._current_job_id: str | None = None
        self._current_project_id: str = ""
        self._cancel_current = threading.Event()
        self._pause_current = threading.Event()
        self._last_job_write = 0.0
        self._last_stage = ""

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self.db.recover_interrupted_jobs()
        queued = list(reversed(self.db.list_jobs(statuses=("queued",), limit=200)))
        with self._condition:
            self._pending = [job.id for job in queued]
            self._shutdown = False
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._loop, name="AnalysisQueue", daemon=True
                )
                self._thread.start()
        self.stateChanged.emit()

    def shutdown(self, timeout: float = 8.0) -> None:
        with self._condition:
            self._shutdown = True
            self._cancel_current.set()
            self._condition.notify_all()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None

    @property
    def busy(self) -> bool:
        return self._current_job_id is not None

    @property
    def current_project_id(self) -> str:
        return self._current_project_id

    @property
    def queue_paused(self) -> bool:
        return self._queue_paused

    def set_queue_paused(self, paused: bool) -> None:
        with self._condition:
            self._queue_paused = paused
            self._condition.notify_all()
        self.stateChanged.emit()

    def jobs(self, limit: int = 100) -> list[JobRecord]:
        return self.db.list_jobs(limit=limit)

    def active_count(self) -> int:
        return len(self.db.list_jobs(statuses=ACTIVE_STATUSES, limit=100))

    # ------------------------------------------------------------------
    # Job API (called from the UI thread)
    # ------------------------------------------------------------------
    def enqueue(self, project_id: str, options: dict[str, Any] | None = None) -> JobRecord | None:
        for job in self.db.list_jobs(statuses=ACTIVE_STATUSES, limit=100):
            if job.project_id == project_id:
                return job
        project = self.db.get_project(project_id)
        if not project:
            return None
        job = JobRecord(
            kind="analysis",
            project_id=project_id,
            payload=dict(options or {}),
            status="queued",
            stage="В очереди",
            message="Ожидает анализа",
        )
        self.db.create_job(job)
        self.db.update_project_fields(
            project_id, status="queued", progress=0.0, stage="В очереди", error=""
        )
        with self._condition:
            if job.id not in self._pending:
                self._pending.append(job.id)
            self._condition.notify_all()
        log.info("Queued analysis for project %s (job %s)", project_id, job.id)
        self._emit_job(job.id)
        self.projectChanged.emit(project_id)
        self.stateChanged.emit()
        return job

    def pause(self, job_id: str) -> None:
        job = next((j for j in self.db.list_jobs(limit=100) if j.id == job_id), None)
        if not job:
            return
        if job_id == self._current_job_id:
            self._pause_current.set()
            self.db.update_job(
                job_id,
                status="paused",
                stage="Пауза",
                message="Пауза после текущего шага",
            )
            self.db.update_project_fields(
                job.project_id,
                status="paused",
                stage="Пауза после текущего шага",
            )
        else:
            with self._condition:
                if job_id in self._pending:
                    self._pending.remove(job_id)
                self._condition.notify_all()
            self.db.update_job(
                job_id,
                status="paused",
                stage="Пауза",
                message="Задача на паузе",
            )
            self.db.update_project_fields(job.project_id, status="paused", stage="Пауза")
        self._emit_job(job_id)
        self.projectChanged.emit(job.project_id)
        self.stateChanged.emit()

    def resume(self, job_id: str) -> None:
        job = next((j for j in self.db.list_jobs(limit=100) if j.id == job_id), None)
        if not job:
            return
        if job_id == self._current_job_id:
            self._pause_current.clear()
            self.db.update_job(
                job_id,
                status="running",
                stage="Продолжение",
                message="Анализ продолжается",
            )
            self.db.update_project_fields(
                job.project_id, status="analyzing", stage="Продолжение"
            )
        elif job.status in ("paused", "interrupted", "failed", "cancelled"):
            self.db.update_job(
                job_id,
                status="queued",
                stage="В очереди",
                message="Возобновление анализа",
                error="",
            )
            self.db.update_project_fields(
                job.project_id, status="queued", stage="В очереди", error=""
            )
            with self._condition:
                if job_id not in self._pending:
                    self._pending.append(job_id)
                self._condition.notify_all()
        self._emit_job(job_id)
        self.projectChanged.emit(job.project_id)
        self.stateChanged.emit()

    def retry(self, job_id: str) -> None:
        self.resume(job_id)

    def cancel(self, job_id: str) -> None:
        job = next((j for j in self.db.list_jobs(limit=100) if j.id == job_id), None)
        if not job:
            return
        if job_id == self._current_job_id:
            self._cancel_current.set()
            self.db.update_job(
                job_id,
                status="cancelling",
                stage="Остановка",
                message="Останавливаем анализ…",
            )
        else:
            with self._condition:
                if job_id in self._pending:
                    self._pending.remove(job_id)
                self._condition.notify_all()
            self.db.update_job(
                job_id,
                status="cancelled",
                stage="Отменено",
                message="Анализ отменён",
            )
            self.db.update_project_fields(
                job.project_id,
                status="paused" if job.progress > 0 else "new",
                stage="Анализ отменён",
            )
        self._emit_job(job_id)
        self.projectChanged.emit(job.project_id)
        self.stateChanged.emit()

    def remove(self, job_id: str) -> None:
        self.cancel(job_id)

    # ------------------------------------------------------------------
    # Worker loop
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        log.info("Analysis queue started")
        while True:
            job_id = ""
            with self._condition:
                while True:
                    if self._shutdown:
                        log.info("Analysis queue stopped")
                        return
                    if not self._queue_paused and self._pending:
                        job_id = self._pending.pop(0)
                        break
                    self._condition.wait(timeout=0.6)
            if not job_id:
                continue
            self._run_job(job_id)

    def _run_job(self, job_id: str) -> None:
        jobs = [job for job in self.db.list_jobs(limit=200) if job.id == job_id]
        if not jobs:
            return
        job = jobs[0]
        project = self.db.get_project(job.project_id)
        if project is None:
            self.db.update_job(
                job_id, status="failed", stage="Ошибка", error="Проект не найден"
            )
            self._emit_job(job_id)
            return
        if job.status in ("paused", "cancelled"):
            return
        self._current_job_id = job_id
        self._current_project_id = project.id
        self._cancel_current = threading.Event()
        self._pause_current = threading.Event()
        self._last_job_write = 0.0
        self._last_stage = ""
        self.db.update_job(
            job_id,
            status="running",
            stage="Подготовка",
            message="Анализ запущен",
            progress=0.0,
            error="",
        )
        self.db.update_project_fields(
            project.id, status="analyzing", progress=0.0, stage="Подготовка", error=""
        )
        self._emit_job(job_id)
        self.projectChanged.emit(project.id)
        self.stateChanged.emit()
        options = self._options_from_payload(job.payload)
        pipeline = AnalysisPipeline(self.db, progress=self._on_progress)
        outcome = "done"
        error_text = ""
        try:
            pipeline.analyze(
                project.id,
                options=options,
                cancel=self._cancel_current,
                pause=self._pause_current,
            )
        except AnalysisCancelled:
            if self._shutdown:
                outcome = "paused"
                message = "Приложение закрыто. Анализ можно продолжить позже."
            elif self._cancel_current.is_set():
                outcome = "cancelled"
                message = "Анализ отменён. Промежуточные этапы сохранены."
            else:
                outcome = "paused"
                message = "Анализ приостановлен."
            self.db.update_job(
                job_id,
                status="paused" if outcome == "paused" else "cancelled",
                stage="Пауза" if outcome == "paused" else "Отменено",
                message=message,
            )
            if outcome == "paused":
                self.db.update_project_fields(
                    project.id, status="paused", stage=message
                )
        except DrearCutError as exc:
            outcome = "failed"
            error_text = exc.message
            self.db.update_job(
                job_id,
                status="failed",
                stage="Ошибка",
                message=exc.message,
                error=(exc.details or exc.message)[-2000:],
            )
            self.errorRaised.emit(exc.title, exc.message, exc.hint, exc.details)
        except Exception as exc:  # pragma: no cover - defensive
            outcome = "failed"
            title, message, hint = friendly_error(exc)
            error_text = message
            log.exception("Unexpected analysis failure for project %s", project.id)
            self.db.update_job(
                job_id,
                status="failed",
                stage="Ошибка",
                message=message,
                error=str(exc)[-2000:],
            )
            self.errorRaised.emit(title, message, hint, str(exc))
        finally:
            if outcome == "done":
                self.db.update_job(
                    job_id,
                    status="done",
                    stage="Готово",
                    message="Анализ завершён",
                    progress=1.0,
                    error="",
                )
                self.db.update_project_fields(
                    project.id, status="ready", progress=1.0, stage="Готово", error=""
                )
            self._current_job_id = None
            self._current_project_id = ""
            self._pause_current.clear()
            self._emit_job(job_id)
            self.projectChanged.emit(project.id)
            self.stateChanged.emit()
            log.info("Analysis job %s finished: %s %s", job_id, outcome, error_text)

    def _on_progress(self, payload: dict[str, Any]) -> None:
        project_id = self._current_project_id
        if not project_id:
            return
        self.progress.emit(project_id, dict(payload))
        job_id = self._current_job_id
        if not job_id:
            return
        stage = str(payload.get("message") or payload.get("stage") or "")
        now = time.monotonic()
        changed_stage = stage != self._last_stage
        if now - self._last_job_write >= 1.0 or changed_stage or payload.get("progress", 0) >= 1.0:
            self._last_job_write = now
            self._last_stage = stage
            try:
                self.db.update_job(
                    job_id,
                    progress=float(payload.get("progress", 0.0) or 0.0),
                    stage=stage,
                    message=stage,
                )
            except Exception:
                log.debug("Could not update job progress", exc_info=True)

    def _options_from_payload(self, payload: dict[str, Any]) -> AnalysisOptions:
        defaults = AnalysisOptions(
            use_vlm=bool(self.settings.get("analysis.analyze_with_vlm", True)),
            allow_signal_fallback=bool(
                self.settings.get("analysis.allow_signal_fallback", False)
            ),
            model_id=str(self.settings.get("analysis.vlm_model_id", "qwen3-vl-2b-q4")),
            whisper_model=str(self.settings.get("analysis.whisper_model", "small")),
            language=str(self.settings.get("analysis.language", "auto")),
            max_windows=int(self.settings.get("analysis.max_candidates", 10)),
            min_clip_seconds=float(self.settings.get("analysis.min_clip_seconds", 12)),
            max_clip_seconds=float(self.settings.get("analysis.max_clip_seconds", 75)),
            preferred_seconds=float(
                self.settings.get("analysis.preferred_clip_seconds", 38)
            ),
        )
        if not isinstance(payload, dict):
            return defaults
        for key in (
            "use_vlm",
            "allow_signal_fallback",
            "model_id",
            "whisper_model",
            "language",
            "max_windows",
            "min_clip_seconds",
            "max_clip_seconds",
            "preferred_seconds",
            "force",
        ):
            if key in payload and payload[key] is not None:
                try:
                    setattr(defaults, key, payload[key])
                except Exception:
                    pass
        return defaults

    def _emit_job(self, job_id: str) -> None:
        try:
            job = next(
                (j for j in self.db.list_jobs(limit=300) if j.id == job_id), None
            )
            if job is not None:
                self.jobChanged.emit(job)
        except Exception:
            log.debug("Could not emit job update", exc_info=True)


def queue_status_text(job: JobRecord) -> tuple[str, str]:
    mapping = {
        "queued": ("В очереди", "info"),
        "running": ("Выполняется", "accent"),
        "pausing": ("Пауза", "warning"),
        "paused": ("Пауза", "warning"),
        "cancelling": ("Остановка", "warning"),
        "done": ("Готово", "success"),
        "failed": ("Ошибка", "danger"),
        "cancelled": ("Отменено", ""),
        "interrupted": ("Прервано", "warning"),
    }
    return mapping.get(job.status, (job.status.title(), ""))
