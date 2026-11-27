"""Analysis queue: live jobs, pause/resume/cancel and recovery."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...core.database import Database
from ...core.models import JobRecord, format_duration
from .. import theme
from ..queue_service import AnalysisQueue, queue_status_text
from ..widgets import Badge, Card, EmptyState, PageHeader, time_ago


class JobRow(QFrame):
    openProject = Signal(str)
    pauseRequested = Signal(str)
    resumeRequested = Signal(str)
    cancelRequested = Signal(str)
    removeRequested = Signal(str)

    def __init__(self, job: JobRecord, project_name: str, parent=None):
        super().__init__(parent)
        self.job = job
        self.setObjectName("rowCard")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(14)

        info = QVBoxLayout()
        info.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        title = QLabel(project_name or "Проект")
        title.setStyleSheet("font-weight: 600; color: #F5F1FF;")
        title.setWordWrap(True)
        top.addWidget(title, 1)
        label, role = queue_status_text(job)
        self.badge = Badge(label, role)
        top.addWidget(self.badge)
        info.addLayout(top)
        self.stage = QLabel(job.stage or job.message or "Ожидание")
        self.stage.setObjectName("tinyMuted")
        self.stage.setWordWrap(True)
        info.addWidget(self.stage)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setObjectName("thin")
        self.bar.setValue(int(max(0.0, min(1.0, float(job.progress or 0.0))) * 1000))
        info.addWidget(self.bar)
        self.detail = QLabel(
            f"{float(job.progress or 0) * 100:.0f}% · создано {time_ago(job.created_at)}"
        )
        self.detail.setObjectName("tinyMuted")
        info.addWidget(self.detail)
        layout.addLayout(info, 1)

        buttons = QHBoxLayout()
        buttons.setSpacing(5)
        self.open_button = QPushButton("Открыть")
        self.open_button.setCursor(Qt.PointingHandCursor)
        self.open_button.clicked.connect(lambda: self.openProject.emit(job.project_id))
        buttons.addWidget(self.open_button)
        self.pause_button = QPushButton("Пауза")
        self.pause_button.setFixedWidth(92)
        self.pause_button.setCursor(Qt.PointingHandCursor)
        self.pause_button.clicked.connect(self._pause_clicked)
        buttons.addWidget(self.pause_button)
        self.cancel_button = QPushButton("Отменить")
        self.cancel_button.setProperty("variant", "danger")
        self.cancel_button.setCursor(Qt.PointingHandCursor)
        self.cancel_button.clicked.connect(lambda: self.cancelRequested.emit(job.id))
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)
        self.update_from(job)

    def _pause_clicked(self) -> None:
        if self.job.status == "paused":
            self.resumeRequested.emit(self.job.id)
        else:
            self.pauseRequested.emit(self.job.id)

    def update_from(self, job: JobRecord) -> None:
        self.job = job
        self.bar.setValue(int(max(0.0, min(1.0, float(job.progress or 0.0))) * 1000))
        label, role = queue_status_text(job)
        self.badge.set_state(label, role)
        self.stage.setText(job.stage or job.message or "Ожидание")
        self.detail.setText(
            f"{float(job.progress or 0) * 100:.0f}% · создано {time_ago(job.created_at)}"
        )
        paused = job.status == "paused"
        self.pause_button.setText("Продолжить" if paused else "Пауза")
        self.pause_button.setVisible(job.status not in ("done", "failed", "cancelled"))
        self.cancel_button.setVisible(job.status not in ("done", "failed", "cancelled"))
        self.cancel_button.setText("Убрать" if job.status in ("cancelled",) else "Отменить")
        if job.status in ("failed",) and job.error:
            self.stage.setText(job.error[-300:])


class QueuePage(QWidget):
    openProject = Signal(str)
    notify = Signal(str, str, str)
    errorRaised = Signal(str, str, str, str)

    def __init__(self, db: Database, queue: AnalysisQueue, parent=None):
        super().__init__(parent)
        self.db = db
        self.queue = queue
        self._rows: dict[str, JobRow] = {}
        self._names: dict[str, str] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        inner = QVBoxLayout(content)
        inner.setContentsMargins(30, 26, 30, 34)
        inner.setSpacing(16)
        scroll.setWidget(content)
        layout.addWidget(scroll)

        self.queue_toggle = QPushButton("Приостановить очередь")
        self.queue_toggle.setCursor(Qt.PointingHandCursor)
        self.queue_toggle.clicked.connect(self._toggle_queue)
        self.header = PageHeader(
            "Очередь анализа",
            "Анализ идёт последовательно, чтобы не перегружать видеокарту. "
            "Задачи сохраняются и продолжаются после перезапуска.",
            self.queue_toggle,
        )
        inner.addWidget(self.header)

        stats = Card(soft=True)
        stats_layout = QHBoxLayout(stats)
        stats_layout.setContentsMargins(18, 13, 18, 13)
        stats_layout.setSpacing(30)
        from ..widgets import StatTile

        self.active_stat = StatTile("0", "в работе", theme.ACCENT_LIGHT)
        self.queued_stat = StatTile("0", "в очереди")
        self.done_stat = StatTile("0", "готово", theme.SUCCESS)
        self.failed_stat = StatTile("0", "с ошибкой", theme.DANGER)
        for tile in (self.active_stat, self.queued_stat, self.done_stat, self.failed_stat):
            stats_layout.addWidget(tile)
        stats_layout.addStretch(1)
        self.recover_button = QPushButton("Восстановить прерванные")
        self.recover_button.setCursor(Qt.PointingHandCursor)
        self.recover_button.clicked.connect(self._recover)
        stats_layout.addWidget(self.recover_button)
        inner.addWidget(stats)

        self.rows_host = QWidget()
        self.rows_layout = QVBoxLayout(self.rows_host)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(9)
        inner.addWidget(self.rows_host)

        self.empty = EmptyState(
            "🗂",
            "Очередь пуста",
            "Добавьте видео на главной странице или запустите анализ проекта — "
            "задача появится здесь.",
            None,
        )
        inner.addWidget(self.empty)
        inner.addStretch(1)

        self.queue.stateChanged.connect(self.refresh)
        self.queue.jobChanged.connect(self._job_changed)
        self.queue.progress.connect(self._progress)
        self.refresh()

    def refresh(self) -> None:
        jobs = self.queue.jobs(limit=150)
        projects = {p.id: p for p in self.db.list_projects(limit=400)}
        self._names = {pid: p.display_name for pid, p in projects.items()}
        seen: set[str] = set()
        for job in jobs:
            seen.add(job.id)
            row = self._rows.get(job.id)
            if row is None:
                row = JobRow(job, self._names.get(job.project_id, "Проект"))
                row.openProject.connect(self.openProject.emit)
                row.pauseRequested.connect(self.queue.pause)
                row.resumeRequested.connect(self.queue.resume)
                row.cancelRequested.connect(self._cancel)
                self._rows[job.id] = row
                self.rows_layout.addWidget(row)
            else:
                row.update_from(job)
        for job_id, row in list(self._rows.items()):
            if job_id not in seen:
                row.setParent(None)
                row.deleteLater()
                del self._rows[job_id]
        self.empty.setVisible(not jobs)
        self.rows_host.setVisible(bool(jobs))
        active = sum(1 for j in jobs if j.status == "running")
        queued = sum(1 for j in jobs if j.status in ("queued", "paused"))
        done = sum(1 for j in jobs if j.status == "done")
        failed = sum(1 for j in jobs if j.status == "failed")
        self.active_stat.set_value(str(active))
        self.queued_stat.set_value(str(queued))
        self.done_stat.set_value(str(done))
        self.failed_stat.set_value(str(failed))
        self.queue_toggle.setText(
            "Возобновить очередь" if self.queue.queue_paused else "Приостановить очередь"
        )

    def _job_changed(self, job: JobRecord) -> None:
        row = self._rows.get(job.id)
        if row is not None:
            if not self._names.get(job.project_id):
                project = self.db.get_project(job.project_id)
                if project:
                    self._names[job.project_id] = project.display_name
            row.update_from(job)
        else:
            self.refresh()

    def _progress(self, project_id: str, payload: dict) -> None:
        for row in self._rows.values():
            if row.job.project_id == project_id and row.job.status == "running":
                value = float(payload.get("progress", 0.0) or 0.0)
                row.bar.setValue(int(max(0.0, min(1.0, value)) * 1000))
                row.stage.setText(
                    str(payload.get("stage") or payload.get("message") or "Анализ")
                )
                row.detail.setText(
                    f"{value * 100:.0f}% · {str(payload.get('message') or '')[:90]}"
                )
                break

    def _toggle_queue(self) -> None:
        paused = not self.queue.queue_paused
        self.queue.set_queue_paused(paused)
        self.queue_toggle.setText(
            "Возобновить очередь" if paused else "Приостановить очередь"
        )
        self.notify.emit(
            "Очередь на паузе" if paused else "Очередь возобновлена",
            "Текущий шаг завершится, новые задачи не начнутся."
            if paused
            else "Следующая задача запустится автоматически.",
            "warning" if paused else "success",
        )

    def _cancel(self, job_id: str) -> None:
        self.queue.cancel(job_id)
        self.notify.emit("Задача остановлена", "Промежуточные этапы сохранены.", "info")

    def _recover(self) -> None:
        count = self.db.recover_interrupted_jobs()
        self.refresh()
        self.notify.emit(
            "Проверка завершена",
            f"Восстановлено задач: {count}. Прерванные анализы можно продолжить."
            if count
            else "Прерванных задач не найдено.",
            "success" if count else "info",
        )
