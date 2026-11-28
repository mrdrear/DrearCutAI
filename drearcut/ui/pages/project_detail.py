"""Project detail: analysis state and the ranked clip list."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...config import get_settings
from ...core.database import Database
from ...core.models import (
    ClipRecord,
    ProjectRecord,
    clip_hashtags,
    format_duration,
    plural_ru,
)
from ...i18n import is_english
from .. import theme
from ..dialogs import ConfirmDialog, show_error
from ..queue_service import AnalysisQueue, queue_status_text
from ..widgets import (
    Badge,
    Card,
    ChipGroup,
    ClipRow,
    EmptyState,
    PageHeader,
    StatTile,
    status_badge,
    time_ago,
)


class ProjectDetailPage(QWidget):
    backRequested = Signal()
    analyzeRequested = Signal(str)
    editClipRequested = Signal(str, str)  # project_id, clip_id
    exportClipRequested = Signal(str, str)
    previewClipRequested = Signal(str, str)
    openExportRequested = Signal(str)
    notify = Signal(str, str, str)
    projectUpdated = Signal()

    def __init__(self, db: Database, queue: AnalysisQueue, parent=None):
        super().__init__(parent)
        self.db = db
        self.queue = queue
        self.settings = get_settings()
        self.project_id = ""
        self.project: ProjectRecord | None = None
        self._rows: list[ClipRow] = []
        self._clips: list[ClipRecord] = []
        self._sort = "score"
        self._last_progress = 0.0

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(30, 24, 30, 34)
        layout.setSpacing(16)
        scroll.setWidget(content)
        root.addWidget(scroll)

        nav = QHBoxLayout()
        back = QPushButton("←  Все проекты")
        back.setProperty("variant", "ghost")
        back.setCursor(Qt.PointingHandCursor)
        back.clicked.connect(self.backRequested.emit)
        nav.addWidget(back)
        nav.addStretch(1)
        self.updated_label = QLabel("")
        self.updated_label.setObjectName("tinyMuted")
        nav.addWidget(self.updated_label)
        layout.addLayout(nav)

        self.title_label = QLabel("Проект")
        self.title_label.setObjectName("pageTitle")
        self.title_label.setWordWrap(True)
        layout.addWidget(self.title_label)
        self.path_label = QLabel("")
        self.path_label.setObjectName("muted")
        self.path_label.setWordWrap(True)
        layout.addWidget(self.path_label)

        self.status_strip = QHBoxLayout()
        self.status_strip.setSpacing(8)
        self.status_badge = Badge("", "")
        self.status_strip.addWidget(self.status_badge)
        self.duration_badge = Badge("", "")
        self.status_strip.addWidget(self.duration_badge)
        self.format_badge = Badge("", "")
        self.status_strip.addWidget(self.format_badge)
        self.model_badge = Badge("", "")
        self.status_strip.addWidget(self.model_badge)
        self.status_strip.addStretch(1)
        self.analyze_button = QPushButton("Запустить анализ")
        self.analyze_button.setProperty("variant", "primary")
        self.analyze_button.setCursor(Qt.PointingHandCursor)
        self.analyze_button.clicked.connect(self._analyze)
        self.status_strip.addWidget(self.analyze_button)
        self.export_all_button = QPushButton("Экспортировать все клипы")
        self.export_all_button.setCursor(Qt.PointingHandCursor)
        self.export_all_button.clicked.connect(self._export_all)
        self.status_strip.addWidget(self.export_all_button)
        layout.addLayout(self.status_strip)

        # Analysis progress ------------------------------------------------
        self.progress_card = QFrame()
        self.progress_card.setObjectName("infoBanner")
        progress_layout = QVBoxLayout(self.progress_card)
        progress_layout.setContentsMargins(16, 12, 16, 12)
        progress_layout.setSpacing(7)
        top = QHBoxLayout()
        self.progress_title = QLabel("Анализ")
        self.progress_title.setStyleSheet("font-weight: 600; color: #FFFFFF;")
        top.addWidget(self.progress_title)
        top.addStretch(1)
        self.progress_percent = QLabel("")
        self.progress_percent.setObjectName("tinyMuted")
        top.addWidget(self.progress_percent)
        progress_layout.addLayout(top)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(False)
        progress_layout.addWidget(self.progress_bar)
        self.progress_detail = QLabel("")
        self.progress_detail.setObjectName("tinyMuted")
        self.progress_detail.setWordWrap(True)
        progress_layout.addWidget(self.progress_detail)
        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.pause_button = QPushButton("Пауза")
        self.pause_button.setCursor(Qt.PointingHandCursor)
        self.pause_button.clicked.connect(self._toggle_pause)
        controls.addWidget(self.pause_button)
        self.cancel_button = QPushButton("Остановить")
        self.cancel_button.setProperty("variant", "danger")
        self.cancel_button.setCursor(Qt.PointingHandCursor)
        self.cancel_button.clicked.connect(self._cancel_analysis)
        controls.addWidget(self.cancel_button)
        controls.addStretch(1)
        progress_layout.addLayout(controls)
        self.progress_card.hide()
        layout.addWidget(self.progress_card)

        # Stats ------------------------------------------------------------
        stats_card = Card(soft=True)
        stats_layout = QHBoxLayout(stats_card)
        stats_layout.setContentsMargins(20, 14, 20, 14)
        stats_layout.setSpacing(34)
        self.clips_stat = StatTile("0", "клипов найдено", theme.TEXT)
        self.duration_stat = StatTile("—", "исходное видео", theme.TEXT)
        self.avg_stat = StatTile("—", "средняя длина", theme.TEXT)
        self.best_stat = StatTile("—", "лучший балл", theme.ACCENT_LIGHT)
        for tile in (self.clips_stat, self.duration_stat, self.avg_stat, self.best_stat):
            stats_layout.addWidget(tile)
        stats_layout.addStretch(1)
        self.exports_button = QPushButton("История экспортов")
        self.exports_button.setProperty("variant", "ghost")
        self.exports_button.setCursor(Qt.PointingHandCursor)
        self.exports_button.clicked.connect(
            lambda: self.openExportRequested.emit(self.project_id)
        )
        stats_layout.addWidget(self.exports_button, 0, Qt.AlignVCenter)
        layout.addWidget(stats_card)

        # Error banner ------------------------------------------------------
        self.error_banner = QFrame()
        self.error_banner.setObjectName("dangerBanner")
        error_layout = QHBoxLayout(self.error_banner)
        error_layout.setContentsMargins(14, 11, 14, 11)
        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #FFB7C2; background: transparent;")
        error_layout.addWidget(self.error_label, 1)
        self.error_retry = QPushButton("Повторить")
        self.error_retry.setCursor(Qt.PointingHandCursor)
        self.error_retry.clicked.connect(self._analyze)
        error_layout.addWidget(self.error_retry)
        self.error_banner.hide()
        layout.addWidget(self.error_banner)

        # Clips --------------------------------------------------------------
        header = QHBoxLayout()
        header.setSpacing(10)
        self.clips_title = QLabel("Клипы")
        self.clips_title.setObjectName("sectionTitle")
        header.addWidget(self.clips_title)
        header.addStretch(1)
        self.sort_chips = ChipGroup(
            [
                ("score", "По оценке"),
                ("time", "По времени"),
                ("duration", "По длине"),
                ("category", "По категории"),
            ],
            "score",
        )
        self.sort_chips.changed.connect(self._sort_changed)
        header.addWidget(self.sort_chips)
        layout.addLayout(header)

        self.clip_host = QWidget()
        self.clip_layout = QVBoxLayout(self.clip_host)
        self.clip_layout.setContentsMargins(0, 0, 0, 0)
        self.clip_layout.setSpacing(9)
        layout.addWidget(self.clip_host)

        analyze_empty = QPushButton("Настроить и запустить анализ")
        analyze_empty.setProperty("variant", "primary")
        analyze_empty.setCursor(Qt.PointingHandCursor)
        analyze_empty.clicked.connect(self._analyze)
        self.empty = EmptyState(
            "✨",
            "Клипов ещё нет",
            "Запустите анализ: приложение распознает речь, просмотрит видео и отберёт "
            "моменты, которые стоит превратить в вертикальные клипы.",
            analyze_empty,
        )
        layout.addWidget(self.empty)

        self.empty_ready = EmptyState(
            "🔎",
            "Анализ не нашёл подходящих клипов",
            "Попробуйте увеличить количество клипов, изменить длину или ослабить "
            "требования к отбору в настройках анализа.",
            None,
        )
        layout.addWidget(self.empty_ready)
        self.empty_ready.hide()
        layout.addStretch(1)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load(self, project_id: str) -> None:
        self.project_id = project_id
        self.refresh(force=True)

    def refresh(self, force: bool = False) -> None:
        if not self.project_id:
            return
        project = self.db.get_project(self.project_id)
        if project is None:
            if force:
                self.backRequested.emit()
            return
        self.project = project
        self.title_label.setText(project.display_name)
        self.path_label.setText(project.source_path)
        badge_text, badge_role = status_badge(project)
        self.status_badge.set_state(badge_text, badge_role)
        self.duration_badge.set_state(format_duration(project.duration), "")
        self.format_badge.set_state(
            f"{project.width}×{project.height} · {project.fps:.0f} FPS", ""
        )
        engine = ""
        try:
            import json

            payload = json.loads(project.analysis_json or "{}")
            engine = str(payload.get("engine_mode") or "")
        except Exception:
            engine = ""
        if engine in ("vlm", "qwen3-vl"):
            self.model_badge.set_state("Qwen3-VL", "accent")
        elif engine == "signal":
            self.model_badge.set_state("Быстрый режим", "warning")
        elif engine:
            self.model_badge.set_state(engine, "")
        else:
            self.model_badge.set_state("Анализ не выполнялся", "")
        self.updated_label.setText(
            f"Обновлён {time_ago(project.updated_at)}" if project.updated_at else ""
        )
        self.analyze_button.setText(
            "Повторить анализ"
            if project.status in ("ready", "error")
            else "Запустить анализ"
        )
        self.analyze_button.setEnabled(project.status not in ("analyzing", "queued"))
        self.error_banner.setVisible(bool(project.error))
        self.error_label.setText(project.error or "")
        self._refresh_progress()
        self._load_clips()

    def _load_clips(self) -> None:
        clips = self.db.list_clips(self.project_id, order=self._sort)
        self._clips = clips
        for row in self._rows:
            row.setParent(None)
            row.deleteLater()
        self._rows.clear()
        if clips:
            for clip in clips:
                row = ClipRow(clip)
                row.editRequested.connect(self._edit_clip)
                row.exportRequested.connect(self._export_clip)
                row.previewRequested.connect(self._preview_clip)
                row.feedbackChanged.connect(self._feedback)
                row.deleteRequested.connect(self._delete_clip)
                row.duplicateRequested.connect(self._duplicate_clip)
                row.copyRequested.connect(self._copy_clip)
                self.clip_layout.addWidget(row)
                self._rows.append(row)
        has_analysis = bool(self.project and self.project.status in ("ready", "error"))
        self.empty.setVisible(not clips and not has_analysis)
        self.empty_ready.setVisible(not clips and has_analysis)
        self.clips_title.setText(
            f"Клипы · {len(clips)}" if clips else "Клипы"
        )
        self.export_all_button.setEnabled(bool(clips))
        self.clips_stat.set_value(str(len(clips)))
        if is_english():
            self.clips_stat.label.setText(
                "clip found" if len(clips) == 1 else "clips found"
            )
        else:
            self.clips_stat.label.setText(
                plural_ru(len(clips), "клип найден", "клипа найдено", "клипов найдено")
            )
        if clips:
            avg = sum(c.duration for c in clips) / len(clips)
            best = max(c.total_score for c in clips)
            self.avg_stat.set_value(f"{avg:.0f} с")
            self.best_stat.set_value(f"{best:.1f}", theme.ACCENT_LIGHT)
        else:
            self.avg_stat.set_value("—")
            self.best_stat.set_value("—")
        self.duration_stat.set_value(format_duration(self.project.duration) if self.project else "—")

    def _sort_changed(self, value: str) -> None:
        self._sort = value
        self._load_clips()

    # ------------------------------------------------------------------
    # Progress
    # ------------------------------------------------------------------
    def _job_for_project(self):
        for job in self.queue.jobs(limit=200):
            if job.project_id == self.project_id:
                return job
        return None

    def _refresh_progress(self) -> None:
        job = self._job_for_project()
        if job is None or job.status in ("done", "cancelled"):
            self.progress_card.hide()
            return
        active = self.queue.current_project_id == self.project_id
        self.progress_card.show()
        label, role = queue_status_text(job)
        self.progress_title.setText(f"{label}: {job.stage or job.message or 'анализ'}")
        value = job.progress if job.progress is not None else 0.0
        self.progress_bar.setValue(int(max(0.0, min(1.0, float(value))) * 1000))
        self.progress_percent.setText(f"{float(value) * 100:.0f}%")
        self.progress_detail.setText(job.message or "")
        self.pause_button.setText("Продолжить" if job.status == "paused" else "Пауза")
        self.pause_button.setEnabled(active or job.status in ("queued", "paused"))
        self.cancel_button.setEnabled(True)
        if job.error:
            self.progress_detail.setText(job.error[-400:])

    def on_progress(self, project_id: str, payload: dict) -> None:
        if project_id != self.project_id:
            return
        value = float(payload.get("progress", 0.0) or 0.0)
        self._last_progress = value
        self.progress_card.show()
        self.progress_bar.setValue(int(max(0.0, min(1.0, value)) * 1000))
        self.progress_percent.setText(f"{value * 100:.0f}%")
        self.progress_title.setText(str(payload.get("stage") or "Анализ"))
        self.progress_detail.setText(str(payload.get("message") or ""))

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _analyze(self) -> None:
        self.analyzeRequested.emit(self.project_id)

    def _toggle_pause(self) -> None:
        job = self._job_for_project()
        if not job:
            return
        if job.status == "paused":
            self.queue.resume(job.id)
        else:
            self.queue.pause(job.id)
        QTimer.singleShot(150, self.refresh)

    def _cancel_analysis(self) -> None:
        job = self._job_for_project()
        if not job:
            return
        dialog = ConfirmDialog(
            "Остановить анализ?",
            "Промежуточные этапы сохранятся. Анализ можно будет продолжить позже "
            "без повторной обработки готовых стадий.",
            "Остановить",
            danger=True,
            parent=self,
        )
        if dialog.exec() == ConfirmDialog.Accepted:
            self.queue.cancel(job.id)
            QTimer.singleShot(200, self.refresh)

    def _edit_clip(self, clip_id: str) -> None:
        self.editClipRequested.emit(self.project_id, clip_id)

    def _export_clip(self, clip_id: str) -> None:
        self.exportClipRequested.emit(self.project_id, clip_id)

    def _preview_clip(self, clip_id: str) -> None:
        self.previewClipRequested.emit(self.project_id, clip_id)

    def _delete_clip(self, clip_id: str) -> None:
        clip = self.db.get_clip(clip_id)
        if clip is None:
            self.refresh()
            return
        dialog = ConfirmDialog(
            "Удалить клип?",
            f"«{clip.title or 'Без названия'}» будет удалён из проекта. "
            "Это действие нельзя отменить.",
            "Удалить",
            danger=True,
            parent=self,
        )
        if dialog.exec() != ConfirmDialog.Accepted:
            return
        try:
            self.db.delete_clip(clip_id)
        except Exception as exc:
            show_error(self, exc, title="Не удалось удалить клип")
            return
        self.refresh()
        self.projectUpdated.emit()
        self.notify.emit("Клип удалён", clip.title or "Без названия", "success")

    def _duplicate_clip(self, clip_id: str) -> None:
        try:
            new_clip = self.db.duplicate_clip(clip_id)
        except Exception as exc:
            show_error(self, exc, title="Не удалось дублировать клип")
            return
        if new_clip is None:
            self.notify.emit("Клип не найден", "Обновите список клипов.", "warning")
            return
        self.refresh()
        self.projectUpdated.emit()
        self.notify.emit("Клип дублирован", new_clip.title, "success")

    def _copy_clip(self, clip_id: str) -> None:
        clip = self.db.get_clip(clip_id)
        if clip is None:
            return
        lines = [clip.title.strip() or "Без названия"]
        if clip.summary.strip():
            lines += ["", clip.summary.strip()]
        tags = clip_hashtags(clip)
        if tags:
            lines += ["", " ".join(tags)]
        QApplication.clipboard().setText("\n".join(lines))
        self.notify.emit(
            "Скопировано",
            "Заголовок, описание и хештеги в буфере обмена.",
            "success",
        )

    def _export_all(self) -> None:
        if not self._clips:
            return
        self.exportClipRequested.emit(self.project_id, "")

    def _feedback(self, clip_id: str, value: int) -> None:
        clip = next((c for c in self._clips if c.id == clip_id), None)
        if clip is None:
            return
        clip.feedback = value
        try:
            self.db.update_clip(clip)
            from ...core.models import FeedbackEntry

            entry = FeedbackEntry(
                clip_id=clip.id,
                project_id=clip.project_id,
                rating=value,
                category=clip.category,
                tags=list(clip.tags),
                duration=clip.duration,
                start=clip.start,
                end=clip.end,
                note="Быстрая оценка в списке клипов",
            )
            self.db.save_feedback(entry)
            self.db.touch_project(self.project_id)
        except Exception:
            show_error(self, title="Не удалось сохранить оценку")
            return
        for row in self._rows:
            if row.clip.id == clip_id:
                row.set_feedback(value)
        self.notify.emit(
            "Оценка сохранена",
            "Персонализация учтёт её в следующих анализах."
            if value
            else "Оценка снята.",
            "success",
        )

    def on_project_changed(self, project_id: str) -> None:
        if project_id == self.project_id:
            self.refresh()

    def open_exported(self, result_folder: str) -> None:
        if result_folder:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            QDesktopServices.openUrl(QUrl.fromLocalFile(result_folder))
