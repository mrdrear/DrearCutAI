"""Dialogs: errors, analysis setup, clip editor, export and video preview."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QKeySequence, QPixmap, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..config import get_settings
from ..core.cleanup import (
    cleanup_config_from_json,
    cleanup_config_to_json,
    plan_clip_cleanup,
)
from ..core.database import Database
from ..core.download_utils import free_space_bytes
from ..core.link_import import LinkVideoInfo, normalize_url, provider_label
from ..core.model_manager import ModelManager, VLM_CATALOG, WHISPER_CATALOG
from ..core.encoders import ENCODER_CHOICES
from ..core.models import (
    AnalysisBundle,
    ClipRecord,
    ExportOptions,
    ProjectRecord,
    clamp,
    clip_count_text,
    format_duration,
)
from ..core.presets import PRESET_MAP, get_preset, list_presets
from ..core.subtitle_track import (
    delete_clip_cues,
    load_clip_cues,
    save_clip_cues,
    shift_cues,
)
from ..core.subtitles import SubtitleCue, SubtitleRenderOptions, build_cues
from ..errors import friendly_error
from ..links import DONATION_URL, GITHUB_URL
from ..paths import data_root, logs_dir
from . import theme
from .cleanup_dialog import CleanupDialog
from .subtitle_editor import SubtitleEditorDialog
from .timeline import TimelineWidget, format_clock
from .widgets import Badge, Card, ChipGroup, Divider, Thumbnail, format_bytes, section_header

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Error / confirmation
# ---------------------------------------------------------------------------
class ErrorDialog(QDialog):
    def __init__(
        self,
        title: str,
        message: str,
        hint: str = "",
        details: str = "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(560)
        self.setMaximumWidth(760)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(12)

        header = QHBoxLayout()
        icon = QLabel("!")
        icon.setFixedSize(42, 42)
        icon.setAlignment(Qt.AlignCenter)
        icon.setStyleSheet(
            f"background: #2A1220; color: {theme.DANGER}; border-radius: 21px;"
            "font-size: 19pt; font-weight: 700;"
        )
        header.addWidget(icon, 0, Qt.AlignTop)
        text_layout = QVBoxLayout()
        text_layout.setSpacing(4)
        title_label = QLabel(title)
        title_label.setStyleSheet("font-size: 15pt; font-weight: 700; color: #FFFFFF;")
        title_label.setWordWrap(True)
        message_label = QLabel(message)
        message_label.setWordWrap(True)
        message_label.setObjectName("muted")
        text_layout.addWidget(title_label)
        text_layout.addWidget(message_label)
        header.addLayout(text_layout, 1)
        layout.addLayout(header)

        if hint:
            banner = QFrame()
            banner.setObjectName("infoBanner")
            banner_layout = QHBoxLayout(banner)
            banner_layout.setContentsMargins(12, 10, 12, 10)
            hint_label = QLabel(hint)
            hint_label.setWordWrap(True)
            hint_label.setStyleSheet("color: #BFD4F5; background: transparent;")
            banner_layout.addWidget(hint_label)
            layout.addWidget(banner)

        self.details_edit = QTextEdit()
        self.details_edit.setReadOnly(True)
        self.details_edit.setPlainText((details or "Технические детали не записаны.")[-12000:])
        self.details_edit.setFixedHeight(190)
        self.details_edit.setObjectName("mono")
        self.details_edit.hide()
        layout.addWidget(self.details_edit)

        footer = QHBoxLayout()
        self.details_button = QPushButton("Технические детали")
        self.details_button.setProperty("variant", "ghost")
        self.details_button.setCursor(Qt.PointingHandCursor)
        self.details_button.clicked.connect(self._toggle_details)
        footer.addWidget(self.details_button)
        self.copy_button = QPushButton("Копировать")
        self.copy_button.setProperty("variant", "ghost")
        self.copy_button.setCursor(Qt.PointingHandCursor)
        self.copy_button.clicked.connect(self._copy_details)
        self.copy_button.hide()
        footer.addWidget(self.copy_button)
        footer.addStretch(1)
        open_logs = QPushButton("Открыть журнал")
        open_logs.setCursor(Qt.PointingHandCursor)
        open_logs.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(logs_dir())))
        )
        footer.addWidget(open_logs)
        close = QPushButton("Закрыть")
        close.setProperty("variant", "primary")
        close.setCursor(Qt.PointingHandCursor)
        close.setDefault(True)
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        layout.addLayout(footer)

    def _toggle_details(self) -> None:
        visible = not self.details_edit.isVisible()
        self.details_edit.setVisible(visible)
        self.copy_button.setVisible(visible)
        self.details_button.setText(
            "Скрыть детали" if visible else "Технические детали"
        )
        self.adjustSize()

    def _copy_details(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(self.details_edit.toPlainText())


def show_error(
    parent: QWidget | None,
    exc: BaseException | None = None,
    *,
    title: str = "",
    message: str = "",
    hint: str = "",
    details: str = "",
) -> None:
    if exc is not None:
        title, message, hint = friendly_error(exc)
        details = details or str(exc)
    dialog = ErrorDialog(title or "Ошибка", message or "Операция не завершена.", hint, details, parent)
    dialog.exec()


class ConfirmDialog(QDialog):
    def __init__(
        self,
        title: str,
        message: str,
        confirm_text: str = "Продолжить",
        cancel_text: str = "Отмена",
        *,
        danger: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(14)
        title_label = QLabel(title)
        title_label.setStyleSheet("font-size: 15pt; font-weight: 700; color: #FFFFFF;")
        title_label.setWordWrap(True)
        layout.addWidget(title_label)
        message_label = QLabel(message)
        message_label.setWordWrap(True)
        message_label.setObjectName("muted")
        layout.addWidget(message_label)
        footer = QHBoxLayout()
        footer.addStretch(1)
        cancel = QPushButton(cancel_text)
        cancel.setCursor(Qt.PointingHandCursor)
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        confirm = QPushButton(confirm_text)
        confirm.setProperty("variant", "danger" if danger else "primary")
        confirm.setCursor(Qt.PointingHandCursor)
        confirm.clicked.connect(self.accept)
        confirm.setDefault(True)
        footer.addWidget(confirm)
        layout.addLayout(footer)


class TaskProgressDialog(QDialog):
    cancelRequested = Signal()

    def __init__(
        self,
        title: str,
        message: str = "Подготовка…",
        *,
        cancelable: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(520)
        self.setWindowFlag(Qt.WindowCloseButtonHint, cancelable)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(14)
        title_label = QLabel(title)
        title_label.setStyleSheet("font-size: 15pt; font-weight: 700; color: #FFFFFF;")
        layout.addWidget(title_label)
        self.message = QLabel(message)
        self.message.setObjectName("muted")
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        from PySide6.QtWidgets import QProgressBar

        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setTextVisible(False)
        layout.addWidget(self.bar)
        self.detail = QLabel("")
        self.detail.setObjectName("tinyMuted")
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        footer = QHBoxLayout()
        footer.addStretch(1)
        self.cancel_button = QPushButton("Отмена")
        self.cancel_button.setCursor(Qt.PointingHandCursor)
        self.cancel_button.setVisible(cancelable)
        self.cancel_button.clicked.connect(self._cancel)
        footer.addWidget(self.cancel_button)
        layout.addLayout(footer)
        self._finished = False

    def _cancel(self) -> None:
        self.cancel_button.setEnabled(False)
        self.cancel_button.setText("Останавливаем…")
        self.cancelRequested.emit()

    def update_progress(self, payload: dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        fraction = payload.get("progress")
        if isinstance(fraction, (int, float)):
            self.bar.setValue(int(max(0.0, min(1.0, float(fraction))) * 1000))
        message = str(payload.get("message") or payload.get("stage") or "")
        if message:
            self.message.setText(message)
        detail = str(payload.get("detail") or "")
        if payload.get("clip_count"):
            detail = f"Клип {int(payload.get('clip_index', 0)) + 1} из {int(payload['clip_count'])}"
        speed = payload.get("speed")
        if isinstance(speed, (int, float)) and speed > 0:
            detail = (detail + " · " if detail else "") + f"{format_bytes(speed)}/с"
        self.detail.setText(detail)

    def finish(self) -> None:
        self._finished = True
        self.accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        if not self._finished and self.cancel_button.isVisible():
            self._cancel()
            event.ignore()
        else:
            super().closeEvent(event)


# ---------------------------------------------------------------------------
# Video by link
# ---------------------------------------------------------------------------
class LinkImportDialog(QDialog):
    """Collect a public video URL and quality, then download it locally."""

    probeRequested = Signal(str)
    openModelsRequested = Signal()

    def __init__(self, settings, components, parent: QWidget | None = None):
        super().__init__(parent)
        self.settings = settings
        self.components = components
        self._info: LinkVideoInfo | None = None
        self._probe_pending = False
        self._valid_url = False
        self._component_ready = False
        self.setWindowTitle("Добавить видео по ссылке")
        self.setModal(True)
        self.setMinimumWidth(620)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(13)

        title = QLabel("Видео по ссылке")
        title.setStyleSheet("font-size: 15pt; font-weight: 700; color: #FFFFFF;")
        layout.addWidget(title)
        subtitle = QLabel(
            "Вставьте ссылку на ролик — DrearCut AI скачает его на этот компьютер "
            "и откроет как обычный проект. Дальше всё работает локально."
        )
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        url_card = Card(soft=True)
        url_layout = QVBoxLayout(url_card)
        url_layout.setContentsMargins(14, 12, 14, 12)
        url_layout.setSpacing(8)
        url_row = QHBoxLayout()
        url_row.setSpacing(8)
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("https://www.youtube.com/watch?v=…")
        self.url_edit.setClearButtonEnabled(True)
        self.url_edit.textChanged.connect(self._on_url_changed)
        self.url_edit.returnPressed.connect(self._probe)
        url_row.addWidget(self.url_edit, 1)
        self.paste_button = QPushButton("Вставить")
        self.paste_button.setCursor(Qt.PointingHandCursor)
        self.paste_button.clicked.connect(self._paste)
        url_row.addWidget(self.paste_button)
        self.probe_button = QPushButton("Проверить")
        self.probe_button.setCursor(Qt.PointingHandCursor)
        self.probe_button.clicked.connect(self._probe)
        url_row.addWidget(self.probe_button)
        url_layout.addLayout(url_row)

        self.hint = QLabel(
            "YouTube, VK Видео, Rutube, Дзен, TikTok, Instagram, X, Vimeo, Twitch, "
            "Одноклассники и другие сервисы."
        )
        self.hint.setObjectName("tinyMuted")
        self.hint.setWordWrap(True)
        url_layout.addWidget(self.hint)
        layout.addWidget(url_card)

        self.info_card = QFrame()
        self.info_card.setObjectName("rowCard")
        info_layout = QVBoxLayout(self.info_card)
        info_layout.setContentsMargins(14, 11, 14, 11)
        info_layout.setSpacing(4)
        self.info_title = QLabel("")
        self.info_title.setStyleSheet("font-weight: 600; color: #F5F1FF;")
        self.info_title.setWordWrap(True)
        info_layout.addWidget(self.info_title)
        self.info_meta = QLabel("")
        self.info_meta.setObjectName("tinyMuted")
        info_layout.addWidget(self.info_meta)
        self.info_card.hide()
        layout.addWidget(self.info_card)

        quality_row = QHBoxLayout()
        quality_row.setSpacing(10)
        quality_label = QLabel("Качество загрузки")
        quality_label.setObjectName("muted")
        quality_row.addWidget(quality_label)
        self.quality_combo = QComboBox()
        for label, height in (
            ("До 1080p — Full HD (рекомендуется)", 1080),
            ("До 720p — быстрее и меньше файл", 720),
            ("До 480p — для слабого интернета", 480),
            ("До 360p — минимальный размер", 360),
            ("Максимальное доступное", 0),
        ):
            self.quality_combo.addItem(label, height)
        saved_height = int(self.settings.get("link_import.max_height", 1080) or 0)
        index = self.quality_combo.findData(saved_height)
        self.quality_combo.setCurrentIndex(index if index >= 0 else 0)
        quality_row.addWidget(self.quality_combo, 1)
        layout.addLayout(quality_row)

        component_row = QHBoxLayout()
        component_row.setSpacing(10)
        self.component_badge = Badge("Проверка", "")
        component_row.addWidget(self.component_badge)
        self.component_label = QLabel("")
        self.component_label.setObjectName("tinyMuted")
        self.component_label.setWordWrap(True)
        component_row.addWidget(self.component_label, 1)
        self.models_button = QPushButton("Открыть AI и модели")
        self.models_button.setCursor(Qt.PointingHandCursor)
        self.models_button.clicked.connect(self._open_models)
        component_row.addWidget(self.models_button)
        layout.addLayout(component_row)

        self.status = QLabel("")
        self.status.setObjectName("tinyMuted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        legal = QLabel(
            "Скачивайте только те видео, на которые у вас есть права. "
            "Сервис может ограничивать автоматическую загрузку."
        )
        legal.setObjectName("tinyMuted")
        legal.setWordWrap(True)
        layout.addWidget(legal)

        footer = QHBoxLayout()
        footer.addStretch(1)
        cancel = QPushButton("Отмена")
        cancel.setCursor(Qt.PointingHandCursor)
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        self.download_button = QPushButton("Скачать и добавить")
        self.download_button.setProperty("variant", "primary")
        self.download_button.setCursor(Qt.PointingHandCursor)
        self.download_button.setDefault(True)
        self.download_button.clicked.connect(self._submit)
        footer.addWidget(self.download_button)
        layout.addLayout(footer)

        self._refresh_component()
        self._on_url_changed("")

    # ------------------------------------------------------------------
    def _refresh_component(self) -> None:
        path = self.components.ytdlp_path()
        ready = bool(path) and self.components.ytdlp_ready()
        version = self.components.ytdlp_version() if ready else ""
        self._component_ready = ready
        if ready:
            self.component_badge.set_state("Готов", "success")
            self.component_label.setText(
                f"Загрузчик установлен · yt-dlp {version}".strip()
            )
            self.models_button.hide()
        else:
            self.component_badge.set_state("Не установлен", "warning")
            self.component_label.setText(
                "Для скачивания нужен компонент «Загрузчик по ссылке»."
            )
            self.models_button.show()
        self.download_button.setEnabled(ready and self._valid_url)
        self.probe_button.setEnabled(ready and bool(self.url_edit.text().strip()))

    def _paste(self) -> None:
        from PySide6.QtWidgets import QApplication

        text = QApplication.clipboard().text().strip()
        if not text:
            self.status.setText("Буфер обмена пуст.")
            return
        self.url_edit.setText(text)
        self.url_edit.setFocus()
        self._on_url_changed(text)

    def _on_url_changed(self, text: str) -> None:
        self._info = None
        self.info_card.hide()
        self.status.setText("")
        self._valid_url = False
        raw = (text or "").strip()
        if not raw:
            self.hint.setText(
                "YouTube, VK Видео, Rutube, Дзен, TikTok, Instagram, X, Vimeo, Twitch, "
                "Одноклассники и другие сервисы."
            )
        else:
            try:
                normalize_url(raw)
            except ValueError as exc:
                self.hint.setText(str(exc))
            else:
                self._valid_url = True
                self.hint.setText(f"Ссылка распознана: {provider_label(raw)}")
        self.download_button.setEnabled(self._component_ready and self._valid_url)
        self.probe_button.setEnabled(
            self._component_ready and self._valid_url and not self._probe_pending
        )

    def _probe(self) -> None:
        if self._probe_pending:
            return
        try:
            url = normalize_url(self.url_edit.text())
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        if not self._component_ready:
            self.status.setText(
                "Сначала установите компонент «Загрузчик по ссылке»."
            )
            return
        self._probe_pending = True
        self._info = None
        self.info_card.hide()
        self.probe_button.setEnabled(False)
        self.download_button.setEnabled(False)
        self.status.setText("Проверяем ссылку и доступность видео…")
        self.probeRequested.emit(url)

    def set_probe_result(self, info: LinkVideoInfo) -> None:
        self._probe_pending = False
        try:
            current = normalize_url(self.url_edit.text())
        except ValueError:
            current = ""
        if info.url != current:
            self.probe_button.setEnabled(self._component_ready and self._valid_url)
            self.download_button.setEnabled(self._component_ready and self._valid_url)
            return
        self._info = info
        self.info_title.setText(info.title)
        parts = []
        if info.duration > 0:
            parts.append(format_duration(info.duration))
        if info.uploader:
            parts.append(info.uploader)
        parts.append(provider_label(info.url))
        self.info_meta.setText(" · ".join(parts))
        self.info_card.show()
        self.status.setText("Ссылка проверена. Можно скачивать.")
        self.probe_button.setEnabled(True)
        self.download_button.setEnabled(self._component_ready)

    def set_probe_error(self, title: str, message: str) -> None:
        self._probe_pending = False
        self.status.setText(" ".join(part for part in (title, message) if part))
        self.probe_button.setEnabled(self._component_ready and self._valid_url)
        self.download_button.setEnabled(self._component_ready and self._valid_url)

    def _open_models(self) -> None:
        self.openModelsRequested.emit()
        self.reject()

    def _submit(self) -> None:
        try:
            url = normalize_url(self.url_edit.text())
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        if not self._component_ready:
            self.status.setText(
                "Сначала установите компонент «Загрузчик по ссылке»."
            )
            return
        self.settings.set("link_import.last_url", url)
        self.settings.set("link_import.max_height", int(self.quality_combo.currentData()))
        self.accept()

    def payload(self) -> dict:
        info = self._info
        try:
            url = normalize_url(self.url_edit.text())
        except ValueError:
            url = self.url_edit.text().strip()
        if info is not None and info.url != url:
            info = None
        return {
            "url": url,
            "max_height": int(self.quality_combo.currentData()),
            "info": info,
        }


# ---------------------------------------------------------------------------
# Analysis setup
# ---------------------------------------------------------------------------
class AnalysisDialog(QDialog):
    def __init__(
        self,
        settings,
        models: ModelManager,
        project: ProjectRecord,
        *,
        batch_count: int = 1,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.settings = settings
        self.models = models
        self.project = project
        self.batch_count = max(1, int(batch_count))
        self.setWindowTitle("Настройка анализа")
        self.setModal(True)
        self.resize(660, 700)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(16)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        title = QLabel("Настройка анализа")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        subtitle = QLabel(
            (
                f"Настройки будут применены к {self.batch_count} добавленным видео. "
                f"Первое: {project.display_name} · {format_duration(project.duration)} · "
                f"{project.width}×{project.height}"
            )
            if self.batch_count > 1
            else (
                f"{project.display_name} · {format_duration(project.duration)} · "
                f"{project.width}×{project.height}"
            )
        )
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        # Models -----------------------------------------------------------
        model_card = Card()
        model_layout = QVBoxLayout(model_card)
        model_layout.setContentsMargins(16, 14, 16, 14)
        model_layout.setSpacing(10)
        model_layout.addWidget(section_header("AI-модели", "Локально, без отправки видео в интернет"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        grid.addWidget(QLabel("Понимание видео (Qwen3-VL)"), 0, 0)
        self.vlm_combo = QComboBox()
        installed_vlm = [m for m in models.list_vlm() if models.is_installed(m.id)]
        for model in models.list_vlm():
            suffix = "" if models.is_installed(model.id) else " · не установлена"
            self.vlm_combo.addItem(model.name + suffix, model.id)
        preferred = str(settings.get("analysis.vlm_model_id", "qwen3-vl-2b-q4"))
        index = self.vlm_combo.findData(preferred)
        if index >= 0:
            self.vlm_combo.setCurrentIndex(index)
        grid.addWidget(self.vlm_combo, 0, 1)
        grid.addWidget(QLabel("Распознавание речи (Whisper)"), 1, 0)
        self.whisper_combo = QComboBox()
        for key, info in WHISPER_CATALOG.items():
            suffix = "" if models.whisper_installed(key) else " · не установлена"
            self.whisper_combo.addItem(info["name"] + suffix, key)
        whisper_preferred = str(settings.get("analysis.whisper_model", "small"))
        index = self.whisper_combo.findData(whisper_preferred)
        if index >= 0:
            self.whisper_combo.setCurrentIndex(index)
        grid.addWidget(self.whisper_combo, 1, 1)
        grid.addWidget(QLabel("Язык речи"), 2, 0)
        self.language_combo = QComboBox()
        for key, label in (
            ("auto", "Определять автоматически"),
            ("ru", "Русский"),
            ("en", "English"),
            ("uk", "Українська"),
            ("de", "Deutsch"),
            ("fr", "Français"),
            ("es", "Español"),
            ("it", "Italiano"),
            ("pt", "Português"),
            ("pl", "Polski"),
            ("tr", "Türkçe"),
            ("ja", "日本語"),
            ("ko", "한국어"),
            ("zh", "中文"),
        ):
            self.language_combo.addItem(label, key)
        index = self.language_combo.findData(str(settings.get("analysis.language", "auto")))
        if index >= 0:
            self.language_combo.setCurrentIndex(index)
        grid.addWidget(self.language_combo, 2, 1)
        grid.setColumnStretch(1, 1)
        model_layout.addLayout(grid)
        self.vlm_checkbox = QCheckBox("Семантический отбор через Qwen3-VL (рекомендуется)")
        self.vlm_checkbox.setChecked(bool(settings.get("analysis.analyze_with_vlm", True)))
        model_layout.addWidget(self.vlm_checkbox)
        self.fallback_checkbox = QCheckBox(
            "Разрешить быстрый режим по звуку и картинке, если Qwen3-VL недоступна"
        )
        self.fallback_checkbox.setChecked(
            bool(settings.get("analysis.allow_signal_fallback", False))
        )
        model_layout.addWidget(self.fallback_checkbox)
        self.requirements = QLabel("")
        self.requirements.setWordWrap(True)
        self.requirements.setObjectName("tinyMuted")
        model_layout.addWidget(self.requirements)
        layout.addWidget(model_card)

        # Clip preferences ------------------------------------------------
        clip_card = Card()
        clip_layout = QVBoxLayout(clip_card)
        clip_layout.setContentsMargins(16, 14, 16, 14)
        clip_layout.setSpacing(10)
        clip_layout.addWidget(section_header("Клипы", "Сколько и какой длины моменты искать"))
        clip_grid = QGridLayout()
        clip_grid.setHorizontalSpacing(12)
        clip_grid.setVerticalSpacing(10)
        clip_grid.addWidget(QLabel("Количество клипов"), 0, 0)
        self.count_spin = QSpinBox()
        self.count_spin.setRange(2, 30)
        self.count_spin.setValue(int(settings.get("analysis.max_candidates", 10)))
        clip_grid.addWidget(self.count_spin, 0, 1)
        self.min_spin = self._seconds_spin(
            int(settings.get("analysis.min_clip_seconds", 12)), 4, 120
        )
        self.max_spin = self._seconds_spin(
            int(settings.get("analysis.max_clip_seconds", 75)), 10, 180
        )
        clip_grid.addWidget(QLabel("Минимальная длина"), 1, 0)
        clip_grid.addWidget(self.min_spin, 1, 1)
        clip_grid.addWidget(QLabel("Максимальная длина"), 2, 0)
        clip_grid.addWidget(self.max_spin, 2, 1)
        clip_grid.setColumnStretch(1, 1)
        clip_layout.addLayout(clip_grid)
        self.force_checkbox = QCheckBox("Повторить с нуля, не использовать сохранённые этапы")
        clip_layout.addWidget(self.force_checkbox)
        layout.addWidget(clip_card)

        # Summary ----------------------------------------------------------
        self.summary = QFrame()
        self.summary.setObjectName("infoBanner")
        summary_layout = QHBoxLayout(self.summary)
        summary_layout.setContentsMargins(13, 11, 13, 11)
        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("color: #BFD4F5; background: transparent;")
        summary_layout.addWidget(self.summary_label)
        layout.addWidget(self.summary)

        footer = QHBoxLayout()
        footer.addStretch(1)
        cancel = QPushButton("Отмена")
        cancel.setCursor(Qt.PointingHandCursor)
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        self.start_button = QPushButton("Запустить анализ")
        self.start_button.setProperty("variant", "primary")
        self.start_button.setCursor(Qt.PointingHandCursor)
        self.start_button.clicked.connect(self._validate_and_accept)
        footer.addWidget(self.start_button)
        outer.addLayout(footer)

        self.vlm_combo.currentIndexChanged.connect(self._update_summary)
        self.whisper_combo.currentIndexChanged.connect(self._update_summary)
        self.vlm_checkbox.toggled.connect(self._update_summary)
        self._update_summary()

    @staticmethod
    def _seconds_spin(value: int, low: int, high: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(low, high)
        spin.setValue(max(low, min(high, value)))
        spin.setSuffix(" с")
        return spin

    def _update_summary(self) -> None:
        model_id = self.vlm_combo.currentData()
        whisper_id = self.whisper_combo.currentData()
        missing = []
        if self.vlm_checkbox.isChecked() and not self.models.is_installed(str(model_id)):
            missing.append("Qwen3-VL")
        if self.project.has_audio and not self.models.whisper_installed(str(whisper_id)):
            missing.append("Whisper")
        if missing:
            self.start_button.setEnabled(False)
            self.requirements.setText(
                "Не установлено: " + ", ".join(missing)
                + ". Скачайте модели в разделе «AI и модели»."
            )
            self.requirements.setStyleSheet(f"color: {theme.WARNING};")
            self.summary_label.setText(
                "Для запуска не хватает локальных моделей. Уже установленные этапы анализа не пострадают."
            )
        else:
            self.start_button.setEnabled(True)
            self.requirements.setText("Все необходимые модели установлены.")
            self.requirements.setStyleSheet(f"color: {theme.SUCCESS};")
            mode = "Qwen3-VL + Whisper" if self.vlm_checkbox.isChecked() else "сигнальный режим"
            self.summary_label.setText(
                f"Режим: {mode} · до {self.count_spin.value()} клипов · "
                f"длина {self.min_spin.value()}–{self.max_spin.value()} с. "
                "Анализ выполняется локально и может занять время."
            )

    def _validate_and_accept(self) -> None:
        if self.min_spin.value() >= self.max_spin.value():
            QMessageBox.warning(
                self,
                "Проверьте длину",
                "Минимальная длина клипа должна быть меньше максимальной.",
            )
            return
        self.accept()

    def payload(self) -> dict[str, Any]:
        return {
            "use_vlm": self.vlm_checkbox.isChecked(),
            "allow_signal_fallback": self.fallback_checkbox.isChecked(),
            "model_id": str(self.vlm_combo.currentData()),
            "whisper_model": str(self.whisper_combo.currentData()),
            "language": str(self.language_combo.currentData()),
            "max_windows": int(self.count_spin.value()),
            "min_clip_seconds": float(self.min_spin.value()),
            "max_clip_seconds": float(self.max_spin.value()),
            "preferred_seconds": float(
                max(self.min_spin.value(), min(self.max_spin.value(), 38))
            ),
            "force": self.force_checkbox.isChecked(),
        }


# ---------------------------------------------------------------------------
# Clip editor
# ---------------------------------------------------------------------------
class ClipEditorDialog(QDialog):
    saved = Signal(object)
    previewRequested = Signal(object)
    exportRequested = Signal(object)

    def __init__(self, db: Database, project: ProjectRecord, clip: ClipRecord, parent=None):
        super().__init__(parent)
        self.db = db
        self.project = project
        self.original = clip
        self.clip = ClipRecord.from_dict(clip.to_dict())
        self._subtitle_cues: list[SubtitleCue] | None = None
        self._subtitle_origin = self.clip.start
        self._cleanup_config = cleanup_config_from_json(self.clip.cleanup_json)
        self.setWindowTitle("Редактирование клипа")
        self.setModal(True)
        self.resize(820, 860)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(14)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        title = QLabel("Редактирование клипа")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        subtitle = QLabel(
            f"{project.display_name} · исходное видео {format_duration(project.duration)}"
        )
        subtitle.setObjectName("muted")
        layout.addWidget(subtitle)

        top = QHBoxLayout()
        top.setSpacing(16)
        thumb_frame = QFrame()
        thumb_frame.setObjectName("thumbFrame")
        thumb_layout = QVBoxLayout(thumb_frame)
        thumb_layout.setContentsMargins(1, 1, 1, 1)
        self.thumbnail = Thumbnail(360, 202, 9)
        self.video = QVideoWidget()
        self.video.setMinimumSize(360, 202)
        self.video.setStyleSheet("background: #050309; border-radius: 8px;")
        self.preview_stack = QStackedWidget()
        self.preview_stack.addWidget(self.video)
        self.preview_stack.addWidget(self.thumbnail)
        thumb_layout.addWidget(self.preview_stack)
        top.addWidget(thumb_frame, 0, Qt.AlignTop)
        score_box = QVBoxLayout()
        score_label = QLabel("Оценка")
        score_label.setObjectName("tinyMuted")
        score_box.addWidget(score_label)
        self.score_label = QLabel(f"{self.clip.total_score:.1f} / 10")
        self.score_label.setStyleSheet(
            f"font-size: 22pt; font-weight: 700; color: {theme.ACCENT_LIGHT};"
        )
        score_box.addWidget(self.score_label)
        self.category_badge = Badge(self.clip.category or "highlight", "accent")
        score_box.addWidget(self.category_badge)
        self.speakers_label = QLabel("")
        self.speakers_label.setObjectName("tinyMuted")
        try:
            from ..core.diarization import speaker_count
            from ..core.models import AnalysisBundle

            if project.analysis_json:
                bundle = AnalysisBundle.from_dict(json.loads(project.analysis_json))
                count = speaker_count(
                    bundle.transcription.segments, self.clip.start, self.clip.end
                )
                if count >= 2:
                    self.speakers_label.setText(f"Спикеров: {count}")
        except Exception:
            log.debug("Could not count speakers for clip", exc_info=True)
        if self.speakers_label.text():
            score_box.addWidget(self.speakers_label)
        score_box.addSpacing(8)
        self.duration_label = QLabel("")
        self.duration_label.setObjectName("muted")
        score_box.addWidget(self.duration_label)
        score_box.addStretch(1)
        top.addLayout(score_box, 1)
        layout.addLayout(top)

        self.preview_available = bool(project.source_path) and Path(
            project.source_path
        ).is_file()
        self.preview_stack.setCurrentWidget(
            self.video if self.preview_available else self.thumbnail
        )
        self._syncing_bounds = False
        self._initial_seek_done = False
        timeline_duration = max(project.duration, self.clip.end, 1.0)

        preview_card = Card()
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(14, 12, 14, 12)
        preview_layout.setSpacing(8)
        transport = QHBoxLayout()
        transport.setSpacing(8)
        self.play_button = QPushButton("▶")
        self.play_button.setFixedSize(36, 34)
        self.play_button.setStyleSheet(
            "QPushButton { padding: 0px; font-size: 12pt; }"
        )
        self.play_button.setCursor(Qt.PointingHandCursor)
        self.play_button.setToolTip("Играть / пауза (пробел)")
        self.play_button.clicked.connect(self._toggle_play)
        transport.addWidget(self.play_button)
        self.time_label = QLabel("0:00 / 0:00")
        self.time_label.setObjectName("tinyMuted")
        self.time_label.setMinimumWidth(92)
        transport.addWidget(self.time_label)
        transport.addStretch(1)
        self.seek_start_button = QPushButton("⇤")
        self.seek_start_button.setObjectName("iconButton")
        self.seek_start_button.setFixedSize(30, 30)
        self.seek_start_button.setCursor(Qt.PointingHandCursor)
        self.seek_start_button.setToolTip("Перейти к началу клипа")
        self.seek_start_button.clicked.connect(self._seek_clip_start)
        transport.addWidget(self.seek_start_button)
        self.seek_end_button = QPushButton("⇥")
        self.seek_end_button.setObjectName("iconButton")
        self.seek_end_button.setFixedSize(30, 30)
        self.seek_end_button.setCursor(Qt.PointingHandCursor)
        self.seek_end_button.setToolTip("Перейти к концу клипа")
        self.seek_end_button.clicked.connect(self._seek_clip_end)
        transport.addWidget(self.seek_end_button)
        self.start_here_button = QPushButton("Начало здесь")
        self.start_here_button.setCursor(Qt.PointingHandCursor)
        self.start_here_button.setToolTip("Поставить начало клипа на позицию плеера (I)")
        self.start_here_button.clicked.connect(self._set_start_here)
        transport.addWidget(self.start_here_button)
        self.end_here_button = QPushButton("Конец здесь")
        self.end_here_button.setCursor(Qt.PointingHandCursor)
        self.end_here_button.setToolTip("Поставить конец клипа на позицию плеера (O)")
        self.end_here_button.clicked.connect(self._set_end_here)
        transport.addWidget(self.end_here_button)
        self.mute_button = QPushButton("🔊")
        self.mute_button.setObjectName("iconButton")
        self.mute_button.setFixedSize(30, 30)
        self.mute_button.setCursor(Qt.PointingHandCursor)
        self.mute_button.setToolTip("Выключить звук")
        self.mute_button.clicked.connect(self._toggle_mute)
        transport.addWidget(self.mute_button)
        preview_layout.addLayout(transport)
        self.timeline = TimelineWidget()
        self.timeline.set_duration(timeline_duration)
        self.timeline.set_range(self.clip.start, self.clip.end)
        self.timeline.set_position(self.clip.start)
        preview_layout.addWidget(self.timeline)
        self.preview_hint = QLabel(
            "Клик по шкале, затем пробел — играть или пауза · "
            "I / O — начало и конец клипа"
        )
        self.preview_hint.setObjectName("tinyMuted")
        self.preview_hint.setWordWrap(True)
        preview_layout.addWidget(self.preview_hint)
        subtitle_row = QHBoxLayout()
        subtitle_row.setSpacing(9)
        self.subtitle_button = QPushButton("Субтитры…")
        self.subtitle_button.setCursor(Qt.PointingHandCursor)
        self.subtitle_button.setToolTip(
            "Отредактировать текст и время реплик этого клипа. "
            "Изменения сохранятся вместе с клипом."
        )
        self.subtitle_button.clicked.connect(self._open_subtitles)
        subtitle_row.addWidget(self.subtitle_button)
        self.subtitle_state = QLabel("")
        self.subtitle_state.setObjectName("tinyMuted")
        self.subtitle_state.setWordWrap(True)
        subtitle_row.addWidget(self.subtitle_state, 1)
        preview_layout.addLayout(subtitle_row)
        cleanup_row = QHBoxLayout()
        cleanup_row.setSpacing(9)
        self.cleanup_button = QPushButton("Чистка…")
        self.cleanup_button.setCursor(Qt.PointingHandCursor)
        self.cleanup_button.setToolTip(
            "Убрать долгие паузы и слова-паразиты при экспорте клипа"
        )
        self.cleanup_button.clicked.connect(self._open_cleanup)
        cleanup_row.addWidget(self.cleanup_button)
        self.cleanup_state = QLabel("")
        self.cleanup_state.setObjectName("tinyMuted")
        self.cleanup_state.setWordWrap(True)
        cleanup_row.addWidget(self.cleanup_state, 1)
        preview_layout.addLayout(cleanup_row)
        self.preview_error = QLabel("")
        self.preview_error.setObjectName("dangerText")
        self.preview_error.setWordWrap(True)
        self.preview_error.hide()
        preview_layout.addWidget(self.preview_error)
        layout.addWidget(preview_card)

        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.video)
        self.audio.setVolume(0.85)
        if not self.preview_available:
            self.play_button.setEnabled(False)
            self.mute_button.setEnabled(False)
            self.preview_hint.setText(
                "Исходный файл недоступен: границы и экспорт работают, "
                "но встроенный плеер отключён."
            )

        form_card = Card()
        form = QGridLayout(form_card)
        form.setContentsMargins(16, 14, 16, 14)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)
        form.addWidget(QLabel("Название"), 0, 0)
        self.title_edit = QLineEdit(self.clip.title)
        self.title_edit.setMaxLength(90)
        form.addWidget(self.title_edit, 0, 1, 1, 3)
        form.addWidget(QLabel("Начало"), 1, 0)
        self.start_spin = self._time_spin(
            self.clip.start, 0.0, max(0.0, timeline_duration - 0.5)
        )
        form.addWidget(self.start_spin, 1, 1)
        form.addWidget(QLabel("Конец"), 1, 2)
        self.end_spin = self._time_spin(
            self.clip.end, 0.5, timeline_duration
        )
        form.addWidget(self.end_spin, 1, 3)
        form.addWidget(QLabel("Категория"), 2, 0)
        self.category_combo = QComboBox()
        for key, label in (
            ("funny", "Смешное"),
            ("surprise", "Удивление"),
            ("reaction", "Реакция"),
            ("dialogue", "Диалог"),
            ("gameplay", "Геймплей"),
            ("emotional", "Эмоции"),
            ("highlight", "Яркий момент"),
            ("other", "Другое"),
        ):
            self.category_combo.addItem(label, key)
        index = self.category_combo.findData(self.clip.category)
        if index >= 0:
            self.category_combo.setCurrentIndex(index)
        form.addWidget(self.category_combo, 2, 1)
        form.addWidget(QLabel("Теги"), 2, 2)
        self.tags_edit = QLineEdit(", ".join(self.clip.tags))
        self.tags_edit.setPlaceholderText("например: смех, финал, неожиданно")
        form.addWidget(self.tags_edit, 2, 3)
        form.addWidget(QLabel("Кадрирование"), 3, 0)
        self.crop_combo = QComboBox()
        self.crop_combo.addItem("Умное отслеживание лица", "auto")
        self.crop_combo.addItem("Фиксированный центр", "center")
        self.crop_combo.addItem("Весь кадр с размытым фоном", "fit_blur")
        index = self.crop_combo.findData("fit_blur" if self.clip.crop_mode in ("fit_blur", "blur") else self.clip.crop_mode)
        if index >= 0:
            self.crop_combo.setCurrentIndex(index)
        form.addWidget(self.crop_combo, 3, 1)
        form.addWidget(QLabel("Приближение"), 3, 2)
        zoom_row = QHBoxLayout()
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(100, 200)
        self.zoom_slider.setValue(int(max(1.0, min(2.0, self.clip.crop_zoom)) * 100))
        self.zoom_label = QLabel(f"{self.zoom_slider.value() / 100:.2f}×")
        self.zoom_label.setFixedWidth(48)
        self.zoom_slider.valueChanged.connect(
            lambda value: self.zoom_label.setText(f"{value / 100:.2f}×")
        )
        zoom_row.addWidget(self.zoom_slider, 1)
        zoom_row.addWidget(self.zoom_label)
        form.addLayout(zoom_row, 3, 3)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        layout.addWidget(form_card)

        summary_label = QLabel("Описание и объяснение")
        summary_label.setObjectName("sectionTitle")
        layout.addWidget(summary_label)
        self.summary_edit = QTextEdit()
        self.summary_edit.setPlainText(self.clip.summary)
        self.summary_edit.setPlaceholderText("Коротко, что происходит в клипе")
        self.summary_edit.setFixedHeight(70)
        layout.addWidget(self.summary_edit)
        self.explanation_edit = QTextEdit()
        self.explanation_edit.setPlainText(self.clip.explanation)
        self.explanation_edit.setPlaceholderText("Почему этот момент выбран")
        self.explanation_edit.setFixedHeight(90)
        layout.addWidget(self.explanation_edit)

        feedback_card = Card(soft=True)
        feedback_layout = QHBoxLayout(feedback_card)
        feedback_layout.setContentsMargins(14, 12, 14, 12)
        feedback_layout.setSpacing(8)
        feedback_text = QLabel("Оценка для персонализации")
        feedback_text.setObjectName("muted")
        feedback_layout.addWidget(feedback_text)
        feedback_layout.addStretch(1)
        self.like_button = QPushButton("👍 Нравится")
        self.like_button.setCheckable(True)
        self.dislike_button = QPushButton("👎 Не то")
        self.dislike_button.setCheckable(True)
        self.like_button.setChecked(self.clip.feedback > 0)
        self.dislike_button.setChecked(self.clip.feedback < 0)
        self.like_button.clicked.connect(lambda: self._set_feedback(1))
        self.dislike_button.clicked.connect(lambda: self._set_feedback(-1))
        feedback_layout.addWidget(self.like_button)
        feedback_layout.addWidget(self.dislike_button)
        layout.addWidget(feedback_card)

        self.warning = QLabel("")
        self.warning.setObjectName("tinyMuted")
        self.warning.setWordWrap(True)
        layout.addWidget(self.warning)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        preview = QPushButton("▶ Предпросмотр")
        preview.setCursor(Qt.PointingHandCursor)
        preview.setToolTip("Отрендерить вертикальный клип 540×960 и открыть плеер")
        preview.clicked.connect(self._preview)
        footer.addWidget(preview)
        export = QPushButton("Экспорт клипа…")
        export.setCursor(Qt.PointingHandCursor)
        export.clicked.connect(self._export)
        footer.addWidget(export)
        footer.addStretch(1)
        cancel = QPushButton("Отмена")
        cancel.setCursor(Qt.PointingHandCursor)
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        save = QPushButton("Сохранить")
        save.setProperty("variant", "primary")
        save.setCursor(Qt.PointingHandCursor)
        save.clicked.connect(self._save_and_accept)
        footer.addWidget(save)
        outer.addLayout(footer)

        self.feedback_value = self.clip.feedback
        self.thumbnail.set_image(self.clip.thumbnail_path)
        self.start_spin.valueChanged.connect(self._on_bounds_changed)
        self.end_spin.valueChanged.connect(self._on_bounds_changed)
        self.timeline.seekRequested.connect(self._timeline_seek)
        self.timeline.rangeChanged.connect(self._timeline_range_changed)
        self.player.positionChanged.connect(self._player_position)
        self.player.durationChanged.connect(self._player_duration)
        self.player.playbackStateChanged.connect(self._player_state)
        self.player.mediaStatusChanged.connect(self._player_status)
        self.player.errorOccurred.connect(self._player_error)
        QShortcut(
            QKeySequence(Qt.Key_Space),
            self.timeline,
            activated=self._toggle_play,
            context=Qt.WidgetWithChildrenShortcut,
        )
        QShortcut(
            QKeySequence(Qt.Key_I),
            self.timeline,
            activated=self._set_start_here,
            context=Qt.WidgetWithChildrenShortcut,
        )
        QShortcut(
            QKeySequence(Qt.Key_O),
            self.timeline,
            activated=self._set_end_here,
            context=Qt.WidgetWithChildrenShortcut,
        )
        self._update_duration()
        self._refresh_subtitle_state()
        self._refresh_cleanup_state()
        if self.preview_available:
            self.player.setSource(
                QUrl.fromLocalFile(str(Path(project.source_path)))
            )

    @staticmethod
    def _time_spin(value: float, low: float, high: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(2)
        spin.setSingleStep(0.1)
        spin.setValue(max(low, min(high, value)))
        spin.setSuffix(" с")
        return spin

    def _update_duration(self) -> None:
        duration = max(0.0, self.end_spin.value() - self.start_spin.value())
        self.duration_label.setText(f"Длительность: {duration:.1f} с")
        if duration < 3:
            self.warning.setText("Клип короче 3 секунд — увеличьте длительность.")
            self.warning.setStyleSheet(f"color: {theme.WARNING};")
        elif duration > 90:
            self.warning.setText(
                "Клип длиннее 90 секунд. Для TikTok/Reels лучше сократить."
            )
            self.warning.setStyleSheet(f"color: {theme.WARNING};")
        else:
            self.warning.setText("")
        self._update_preview_time()

    # ------------------------------------------------------------------
    # Preview and timeline
    # ------------------------------------------------------------------
    def _update_preview_time(self) -> None:
        self.time_label.setText(
            f"{format_clock(self.timeline.position, precise=True)} / "
            f"{format_clock(self.end_spin.value(), precise=True)}"
        )

    def _toggle_play(self) -> None:
        if not self.preview_available:
            return
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
            return
        position = self.player.position() / 1000.0
        start = self.start_spin.value()
        end = self.end_spin.value()
        if position < start - 0.05 or position >= end - 0.05:
            self._seek_preview(start)
        self.player.play()

    def _toggle_mute(self) -> None:
        muted = self.audio.isMuted()
        self.audio.setMuted(not muted)
        self.mute_button.setText("🔇" if not muted else "🔊")
        self.mute_button.setToolTip(
            "Включить звук" if not muted else "Выключить звук"
        )

    def _seek_clip_start(self) -> None:
        self._seek_preview(self.start_spin.value())

    def _seek_clip_end(self) -> None:
        self._seek_preview(self.end_spin.value())

    def _seek_preview(self, seconds: float) -> None:
        seconds = clamp(seconds, 0.0, self.timeline.duration)
        self.timeline.set_position(seconds)
        if self.preview_available:
            self.player.setPosition(int(seconds * 1000))
        self._update_preview_time()

    def _timeline_seek(self, seconds: float) -> None:
        self._seek_preview(seconds)

    def _timeline_range_changed(self, start: float, end: float) -> None:
        start = clamp(start, 0.0, self.timeline.duration)
        end = clamp(end, start + 0.5, self.timeline.duration)
        self._syncing_bounds = True
        try:
            self.start_spin.setValue(start)
            self.end_spin.setValue(end)
        finally:
            self._syncing_bounds = False
        self._update_duration()
        if (
            self.preview_available
            and self.player.position() / 1000.0 > end + 0.05
        ):
            self._seek_preview(end)

    def _on_bounds_changed(self) -> None:
        if self._syncing_bounds:
            return
        start = self.start_spin.value()
        end = self.end_spin.value()
        if end - start < 0.5:
            if self.sender() is self.start_spin:
                end = min(self.end_spin.maximum(), start + 0.5)
                if end - start < 0.5:
                    start = max(0.0, end - 0.5)
                    self._syncing_bounds = True
                    try:
                        self.start_spin.setValue(start)
                    finally:
                        self._syncing_bounds = False
                self._syncing_bounds = True
                try:
                    self.end_spin.setValue(end)
                finally:
                    self._syncing_bounds = False
            else:
                start = max(0.0, end - 0.5)
                self._syncing_bounds = True
                try:
                    self.start_spin.setValue(start)
                finally:
                    self._syncing_bounds = False
        self.timeline.set_range(start, end)
        self._update_duration()
        if (
            self.preview_available
            and self.player.position() / 1000.0 > end + 0.05
        ):
            self._seek_preview(end)

    def _set_start_here(self) -> None:
        position = self.timeline.position
        start = clamp(position, 0.0, self.end_spin.value() - 0.5)
        self.start_spin.setValue(start)

    def _set_end_here(self) -> None:
        position = self.timeline.position
        end = clamp(
            position, self.start_spin.value() + 0.5, self.timeline.duration
        )
        self.end_spin.setValue(end)

    def _player_position(self, position_ms: int) -> None:
        position = position_ms / 1000.0
        if self._initial_seek_done:
            self.timeline.set_position(position)
            self._update_preview_time()
        if (
            self.player.playbackState() == QMediaPlayer.PlayingState
            and position >= self.end_spin.value() - 0.04
        ):
            self.player.pause()
            self._seek_preview(self.end_spin.value())

    def _player_duration(self, duration_ms: int) -> None:
        seconds = duration_ms / 1000.0
        if seconds <= 0:
            return
        bound = max(self.project.duration, seconds, self.clip.end, 1.0)
        if bound > self.timeline.duration + 0.05:
            self.timeline.set_duration(bound)
            self.start_spin.setMaximum(max(0.0, bound - 0.5))
            self.end_spin.setMaximum(bound)
        if not self._initial_seek_done:
            self._initial_seek_done = True
            QTimer.singleShot(
                0, lambda: self._seek_preview(self.start_spin.value())
            )

    def _player_state(self, state) -> None:
        playing = state == QMediaPlayer.PlayingState
        self.play_button.setText("❚❚" if playing else "▶")
        self.play_button.setToolTip(
            "Пауза (пробел)" if playing else "Играть (пробел)"
        )

    def _player_status(self, status) -> None:
        if status == QMediaPlayer.LoadedMedia:
            if not self._initial_seek_done:
                self._initial_seek_done = True
                self._seek_preview(self.start_spin.value())
        elif status == QMediaPlayer.InvalidMedia:
            self.preview_error.setText(
                "Встроенный плеер не открыл видео. Таймлайн и экспорт работают."
            )
            self.preview_error.show()
        elif status == QMediaPlayer.EndOfMedia:
            self._seek_preview(self.end_spin.value())

    def _player_error(self, error, message: str) -> None:
        if error == QMediaPlayer.NoError:
            return
        log.warning("Clip editor media error: %s", message)
        self.preview_error.setText(
            "Не удалось открыть видео во встроенном плеере. "
            "Используйте предпросмотр после сохранения."
        )
        self.preview_error.show()

    def done(self, result: int) -> None:
        try:
            self.player.stop()
            self.player.setSource(QUrl())
        except Exception:
            log.debug("Could not release clip editor player", exc_info=True)
        super().done(result)

    def _set_feedback(self, value: int) -> None:
        if value == self.feedback_value:
            value = 0
        self.feedback_value = value
        self.like_button.setChecked(value > 0)
        self.dislike_button.setChecked(value < 0)

    # ------------------------------------------------------------------
    # Subtitles
    # ------------------------------------------------------------------
    def _project_bundle(self):
        if not self.project.analysis_json:
            return None
        try:
            return AnalysisBundle.from_dict(
                json.loads(self.project.analysis_json)
            )
        except Exception:
            log.debug("Could not read project analysis", exc_info=True)
            return None

    def _project_transcription(self):
        bundle = self._project_bundle()
        return bundle.transcription if bundle is not None else None

    def _auto_cues(self, start: float, end: float) -> list[SubtitleCue] | None:
        transcription = self._project_transcription()
        if transcription is None or not transcription.segments:
            return None
        settings = get_settings()
        options = SubtitleRenderOptions(
            width=max(360, int(settings.get("export.width", 1080))),
            height=max(640, int(settings.get("export.height", 1920))),
            style=str(settings.get("export.subtitle_style", "neon")),
            position=str(settings.get("export.subtitle_position", "auto")),
            karaoke=False,
        )
        try:
            return build_cues(transcription, start, end, options)
        except Exception:
            log.warning("Could not build subtitle cues", exc_info=True)
            return []

    def _open_subtitles(self) -> None:
        start = self.start_spin.value()
        end = self.end_spin.value()
        duration = max(0.5, end - start)
        auto_cues = self._auto_cues(start, end)
        if self._subtitle_cues is not None:
            cues = shift_cues(
                self._subtitle_cues,
                self._subtitle_origin - start,
                duration,
            )
        else:
            stored = load_clip_cues(self.clip.subtitle_path)
            if stored:
                cues = shift_cues(
                    stored, self._subtitle_origin - start, duration
                )
            else:
                cues = shift_cues(auto_cues or [], 0.0, duration)
        dialog = SubtitleEditorDialog(
            cues,
            duration,
            auto_cues=auto_cues,
            parent=self,
        )
        if dialog.exec() == QDialog.Accepted:
            self._subtitle_cues = dialog.cues()
            self._subtitle_origin = start
            self._refresh_subtitle_state()

    def _apply_subtitles(self, clip: ClipRecord) -> None:
        duration = clip.duration_from_bounds
        delta = self._subtitle_origin - clip.start
        if self._subtitle_cues is not None:
            cues = shift_cues(self._subtitle_cues, delta, duration)
            self._write_subtitle_track(clip, cues)
            self._subtitle_cues = cues
            self._subtitle_origin = clip.start
            return
        if not clip.subtitle_path or abs(delta) < 0.001:
            return
        cues = shift_cues(load_clip_cues(clip.subtitle_path), delta, duration)
        self._write_subtitle_track(clip, cues)
        self._subtitle_origin = clip.start

    def _write_subtitle_track(
        self, clip: ClipRecord, cues: list[SubtitleCue]
    ) -> None:
        if cues:
            try:
                path = save_clip_cues(self.project.id, clip.id, cues)
                clip.subtitle_path = str(path)
            except Exception:
                log.warning("Could not save edited subtitles", exc_info=True)
                return
        else:
            delete_clip_cues(self.project.id, clip.id)
            clip.subtitle_path = ""

    def _refresh_subtitle_state(self) -> None:
        count = 0
        custom = False
        if self._subtitle_cues is not None:
            custom = True
            count = len(self._subtitle_cues)
        elif self.clip.subtitle_path:
            custom = True
            count = len(load_clip_cues(self.clip.subtitle_path))
        if not custom:
            self.subtitle_state.setText(
                "Субтитры: автоматически из анализа проекта"
            )
        elif count:
            self.subtitle_state.setText(
                f"Свои субтитры · {count} реплик · сохранятся с клипом"
            )
        else:
            self.subtitle_state.setText("Субтитры отключены для этого клипа")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def _cleanup_plan(self, start: float | None = None, end: float | None = None):
        if self._cleanup_config is None or not self._cleanup_config.enabled:
            return None
        bundle = self._project_bundle()
        if bundle is None:
            return None
        clip_start = self.start_spin.value() if start is None else start
        clip_end = self.end_spin.value() if end is None else end
        try:
            return plan_clip_cleanup(
                bundle.transcription,
                bundle.audio.events,
                clip_start,
                clip_end,
                self._cleanup_config,
            )
        except Exception:
            log.debug("Could not plan clip cleanup", exc_info=True)
            return None

    def _open_cleanup(self) -> None:
        bundle = self._project_bundle()
        if bundle is None:
            QMessageBox.information(
                self,
                "Нет анализа",
                "Чистка станет доступна после анализа проекта.",
            )
            return
        if not bundle.transcription.segments and not bundle.audio.events:
            QMessageBox.information(
                self,
                "Нет данных для чистки",
                "В анализе проекта нет речи и аудиособытий.",
            )
            return
        dialog = CleanupDialog(
            bundle.transcription,
            bundle.audio.events,
            self.start_spin.value(),
            self.end_spin.value(),
            self._cleanup_config,
            parent=self,
        )
        if dialog.exec() == QDialog.Accepted:
            self._cleanup_config = dialog.result_config
            self._refresh_cleanup_state()

    def _refresh_cleanup_state(self) -> None:
        if self._cleanup_config is None or not self._cleanup_config.enabled:
            self.cleanup_state.setText("Без чистки: паузы и слова остаются")
            return
        plan = self._cleanup_plan()
        if plan is None:
            self.cleanup_state.setText("Чистка включена · анализ недоступен")
        elif plan.has_cuts:
            self.cleanup_state.setText(
                f"Чистка: −{plan.removed_seconds:.1f} с · "
                f"пауз {plan.pause_count} · слов {plan.filler_count}"
            )
        else:
            self.cleanup_state.setText(
                "Чистка включена · пауз и слов-паразитов не найдено"
            )

    def _collect(self) -> ClipRecord:
        clip = self.clip
        clip.title = self.title_edit.text().strip() or "Без названия"
        clip.start = round(self.start_spin.value(), 3)
        clip.end = round(max(clip.start + 0.5, self.end_spin.value()), 3)
        clip.category = str(self.category_combo.currentData())
        clip.tags = [
            tag.strip()
            for tag in self.tags_edit.text().replace(";", ",").split(",")
            if tag.strip()
        ][:12]
        clip.crop_mode = str(self.crop_combo.currentData())
        clip.crop_zoom = self.zoom_slider.value() / 100.0
        clip.summary = self.summary_edit.toPlainText().strip()
        clip.explanation = self.explanation_edit.toPlainText().strip()
        clip.feedback = self.feedback_value
        clip.cleanup_json = cleanup_config_to_json(self._cleanup_config)
        clip.edited = (
            clip.edited
            or abs(clip.start - clip.ai_start) > 0.002
            or abs(clip.end - clip.ai_end) > 0.002
        )
        return clip

    def _persist(self) -> ClipRecord | None:
        clip = self._collect()
        self._update_duration()
        if clip.end - clip.start < 1.0:
            QMessageBox.warning(self, "Проверьте границы", "Клип слишком короткий.")
            return None
        self._apply_subtitles(clip)
        try:
            self.db.update_clip(clip)
        except Exception as exc:
            log.exception("Could not save clip")
            show_error(self, exc, title="Не удалось сохранить клип")
            return None
        feedback = self.feedback_value
        if feedback != self.original.feedback:
            from ..core.models import FeedbackEntry

            entry = FeedbackEntry(
                clip_id=clip.id,
                project_id=self.project.id,
                rating=feedback,
                reasons=[],
                note="",
                category=clip.category,
                tags=clip.tags,
                duration=clip.duration,
                start=clip.start,
                end=clip.end,
            )
            try:
                self.db.save_feedback(entry)
            except Exception:
                log.warning("Could not save feedback", exc_info=True)
        self.clip = clip
        self._refresh_subtitle_state()
        self._refresh_cleanup_state()
        return clip

    def _preview(self) -> None:
        clip = self._persist()
        if clip is not None:
            self.previewRequested.emit(clip)

    def _export(self) -> None:
        clip = self._persist()
        if clip is not None:
            self.exportRequested.emit(clip)

    def _save_and_accept(self) -> None:
        clip = self._persist()
        if clip is not None:
            self.saved.emit(clip)
            self.accept()


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
class ExportDialog(QDialog):
    def __init__(
        self,
        settings,
        project: ProjectRecord,
        clips: list[ClipRecord],
        *,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.settings = settings
        self.project = project
        self.clips = clips
        self.setWindowTitle("Экспорт клипов")
        self.setModal(True)
        self.resize(680, 780)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 22, 24, 18)
        layout.setSpacing(15)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

        title = QLabel("Экспорт клипов")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        total_duration = sum(clip.duration for clip in clips)
        subtitle = QLabel(
            f"{clip_count_text(len(clips))} · общая длительность {format_duration(total_duration)} · "
            "вертикальный формат по умолчанию 1080×1920"
        )
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        preset_card = Card()
        preset_layout = QVBoxLayout(preset_card)
        preset_layout.setContentsMargins(16, 14, 16, 14)
        preset_layout.setSpacing(10)
        preset_layout.addWidget(section_header("Платформа", "Готовые безопасные зоны и битрейты"))
        self.preset_chips = ChipGroup(
            [(preset.id, preset.name) for preset in list_presets()],
            str(settings.get("export.preset_id", "tiktok")),
        )
        self.preset_chips.changed.connect(self._apply_preset)
        preset_layout.addWidget(self.preset_chips)
        layout.addWidget(preset_card)

        format_card = Card()
        format_layout = QVBoxLayout(format_card)
        format_layout.setContentsMargins(16, 14, 16, 14)
        format_layout.setSpacing(10)
        format_layout.addWidget(section_header("Формат", "Можно изменить под свою площадку"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)
        grid.addWidget(QLabel("Ширина"), 0, 0)
        self.width_spin = QSpinBox()
        self.width_spin.setRange(360, 2160)
        self.width_spin.setSingleStep(2)
        grid.addWidget(self.width_spin, 0, 1)
        grid.addWidget(QLabel("Высота"), 0, 2)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(640, 3840)
        self.height_spin.setSingleStep(2)
        grid.addWidget(self.height_spin, 0, 3)
        grid.addWidget(QLabel("FPS"), 1, 0)
        self.fps_combo = QComboBox()
        for fps in (24, 25, 30, 50, 60):
            self.fps_combo.addItem(f"{fps} кадр/с", fps)
        grid.addWidget(self.fps_combo, 1, 1)
        grid.addWidget(QLabel("Видео"), 1, 2)
        self.bitrate_combo = QComboBox()
        for bitrate in ("6M", "8M", "10M", "12M", "16M", "20M"):
            self.bitrate_combo.addItem(bitrate, bitrate)
        grid.addWidget(self.bitrate_combo, 1, 3)
        grid.addWidget(QLabel("Кадрирование"), 2, 0)
        self.crop_combo = QComboBox()
        self.crop_combo.addItem("Умное отслеживание лиц", "auto")
        self.crop_combo.addItem("Фиксированный центр", "center")
        self.crop_combo.addItem("Весь кадр с размытым фоном", "fit_blur")
        grid.addWidget(self.crop_combo, 2, 1, 1, 3)
        grid.addWidget(QLabel("Кодировщик"), 3, 0)
        self.encoder_combo = QComboBox()
        for codec, label in ENCODER_CHOICES:
            self.encoder_combo.addItem(label, codec)
        self.encoder_combo.setToolTip(
            "Аппаратный кодировщик ускоряет экспорт. Если он недоступен, "
            "приложение автоматически переключится на процессор и покажет "
            "предупреждение."
        )
        grid.addWidget(self.encoder_combo, 3, 1, 1, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        format_layout.addLayout(grid)
        layout.addWidget(format_card)

        subtitle_card = Card()
        subtitle_layout = QVBoxLayout(subtitle_card)
        subtitle_layout.setContentsMargins(16, 14, 16, 14)
        subtitle_layout.setSpacing(10)
        subtitle_layout.addWidget(section_header("Субтитры и звук", "ASS-субтитры вжигаются в видео"))
        self.subtitles_checkbox = QCheckBox("Добавить субтитры")
        self.subtitles_checkbox.setChecked(bool(settings.get("export.subtitles", True)))
        subtitle_layout.addWidget(self.subtitles_checkbox)
        self.speakers_checkbox = QCheckBox("Подписывать спикеров (S1, S2)")
        self.speakers_checkbox.setChecked(
            bool(settings.get("export.speaker_labels", True))
        )
        self.speakers_checkbox.setToolTip(
            "Если в анализе была диаризация, перед репликой появится метка спикера."
        )
        subtitle_layout.addWidget(self.speakers_checkbox)
        self.srt_checkbox = QCheckBox("Сохранить SRT рядом с видео")
        self.srt_checkbox.setToolTip(
            "Отдельный файл субтитров пригодится для загрузки на платформы "
            "или правки в другом редакторе."
        )
        self.srt_checkbox.setChecked(bool(settings.get("export.save_srt", True)))
        subtitle_layout.addWidget(self.srt_checkbox)
        self.metadata_checkbox = QCheckBox("Сохранить описание и хештеги (.txt)")
        self.metadata_checkbox.setToolTip(
            "Текстовый файл рядом с видео: заголовок, описание и хештеги — "
            "удобно копировать при публикации."
        )
        self.metadata_checkbox.setChecked(
            bool(settings.get("export.save_metadata", True))
        )
        subtitle_layout.addWidget(self.metadata_checkbox)
        subtitle_grid = QGridLayout()
        subtitle_grid.setHorizontalSpacing(12)
        subtitle_grid.setVerticalSpacing(10)
        subtitle_grid.addWidget(QLabel("Стиль"), 0, 0)
        self.style_combo = QComboBox()
        for key, label in (
            ("neon", "Neon Purple"),
            ("clean", "Чистый"),
            ("bold", "Жирный"),
            ("minimal", "Минимальный"),
        ):
            self.style_combo.addItem(label, key)
        subtitle_grid.addWidget(self.style_combo, 0, 1)
        subtitle_grid.addWidget(QLabel("Позиция"), 0, 2)
        self.position_combo = QComboBox()
        for key, label in (("auto", "Авто (без лиц)"), ("bottom", "Снизу"), ("top", "Сверху")):
            self.position_combo.addItem(label, key)
        subtitle_grid.addWidget(self.position_combo, 0, 3)
        subtitle_grid.setColumnStretch(1, 1)
        subtitle_grid.setColumnStretch(3, 1)
        subtitle_layout.addLayout(subtitle_grid)
        self.normalize_checkbox = QCheckBox("Нормализовать громкость до −14 LUFS")
        self.normalize_checkbox.setChecked(bool(settings.get("export.normalize_audio", True)))
        subtitle_layout.addWidget(self.normalize_checkbox)
        layout.addWidget(subtitle_card)

        content_card = Card()
        content_layout = QVBoxLayout(content_card)
        content_layout.setContentsMargins(16, 14, 16, 14)
        content_layout.setSpacing(10)
        content_layout.addWidget(
            section_header(
                "Контент и бренд",
                "Музыка, хук, призыв, обложка и фирменный стиль",
            )
        )
        music_row = QHBoxLayout()
        music_row.setSpacing(8)
        self.music_edit = QLineEdit(str(settings.get("export.music_path", "") or ""))
        self.music_edit.setPlaceholderText("Фоновая музыка: MP3, WAV, M4A")
        music_row.addWidget(self.music_edit, 1)
        music_browse = QPushButton("Выбрать…")
        music_browse.setCursor(Qt.PointingHandCursor)
        music_browse.clicked.connect(self._browse_music)
        music_row.addWidget(music_browse)
        music_clear = QPushButton("Убрать")
        music_clear.setCursor(Qt.PointingHandCursor)
        music_clear.clicked.connect(lambda: self.music_edit.clear())
        music_row.addWidget(music_clear)
        content_layout.addLayout(music_row)
        music_grid = QGridLayout()
        music_grid.setHorizontalSpacing(12)
        music_grid.setVerticalSpacing(10)
        music_grid.addWidget(QLabel("Громкость музыки"), 0, 0)
        self.music_volume_spin = QDoubleSpinBox()
        self.music_volume_spin.setRange(0, 100)
        self.music_volume_spin.setDecimals(0)
        self.music_volume_spin.setSuffix(" %")
        self.music_volume_spin.setValue(
            float(settings.get("export.music_volume", 0.18) or 0.18) * 100
        )
        music_grid.addWidget(self.music_volume_spin, 0, 1)
        self.ducking_checkbox = QCheckBox("Приглушать под речь")
        self.ducking_checkbox.setChecked(
            bool(settings.get("export.music_ducking", True))
        )
        music_grid.addWidget(self.ducking_checkbox, 0, 2, 1, 2)
        content_layout.addLayout(music_grid)

        self.hook_checkbox = QCheckBox("Хук в начале клипа")
        self.hook_checkbox.setChecked(bool(settings.get("export.hook_enabled", False)))
        content_layout.addWidget(self.hook_checkbox)
        hook_row = QHBoxLayout()
        hook_row.setSpacing(8)
        self.hook_edit = QLineEdit()
        self.hook_edit.setText(str(settings.get("export.hook_text", "") or ""))
        self.hook_edit.setPlaceholderText(
            "Текст хука; если пусто — используется название клипа"
        )
        hook_row.addWidget(self.hook_edit, 1)
        self.hook_duration_spin = QDoubleSpinBox()
        self.hook_duration_spin.setRange(0.5, 10.0)
        self.hook_duration_spin.setSingleStep(0.5)
        self.hook_duration_spin.setSuffix(" с")
        self.hook_duration_spin.setValue(
            float(settings.get("export.hook_duration", 3.0) or 3.0)
        )
        hook_row.addWidget(self.hook_duration_spin)
        content_layout.addLayout(hook_row)

        self.cta_checkbox = QCheckBox("Призыв в конце клипа")
        self.cta_checkbox.setChecked(bool(settings.get("export.cta_enabled", False)))
        content_layout.addWidget(self.cta_checkbox)
        cta_row = QHBoxLayout()
        cta_row.setSpacing(8)
        self.cta_edit = QLineEdit(str(settings.get("export.cta_text", "") or ""))
        self.cta_edit.setPlaceholderText("Например: подпишись, чтобы не пропустить")
        cta_row.addWidget(self.cta_edit, 1)
        self.cta_duration_spin = QDoubleSpinBox()
        self.cta_duration_spin.setRange(0.5, 10.0)
        self.cta_duration_spin.setSingleStep(0.5)
        self.cta_duration_spin.setSuffix(" с")
        self.cta_duration_spin.setValue(
            float(settings.get("export.cta_duration", 3.0) or 3.0)
        )
        cta_row.addWidget(self.cta_duration_spin)
        content_layout.addLayout(cta_row)

        extras = QGridLayout()
        extras.setHorizontalSpacing(12)
        extras.setVerticalSpacing(10)
        self.logo_checkbox = QCheckBox("Логотип бренда")
        self.logo_checkbox.setChecked(bool(settings.get("brand.logo_enabled", False)))
        logo_path = str(settings.get("brand.logo_path", "") or "")
        self.logo_checkbox.setToolTip(
            logo_path or "Добавьте логотип в «Настройки» → «Фирменный стиль»"
        )
        self.logo_checkbox.setEnabled(bool(logo_path))
        extras.addWidget(self.logo_checkbox, 0, 0, 1, 2)
        self.cover_checkbox = QCheckBox("Сохранять обложку")
        self.cover_checkbox.setChecked(bool(settings.get("export.make_cover", False)))
        extras.addWidget(self.cover_checkbox, 0, 2)
        extras.addWidget(QLabel("Вариантов на клип"), 1, 0)
        self.variants_spin = QSpinBox()
        self.variants_spin.setRange(1, 3)
        self.variants_spin.setValue(int(settings.get("export.variant_count", 1) or 1))
        self.variants_spin.setToolTip(
            "Разные хуки для A/B-тестирования: каждый вариант получает свой файл."
        )
        extras.addWidget(self.variants_spin, 1, 1)
        extras.setColumnStretch(1, 1)
        content_layout.addLayout(extras)
        self.streamer_checkbox = QCheckBox("Стример-раскладка: игра сверху, лицо снизу")
        self.streamer_checkbox.setChecked(
            bool(settings.get("export.streamer_layout", False))
        )
        self.streamer_checkbox.setToolTip(
            "Ищет постоянное лицо в углу кадра и собирает вертикальный клип "
            "из игрового поля и камеры."
        )
        content_layout.addWidget(self.streamer_checkbox)
        layout.addWidget(content_card)

        output_card = Card()
        output_layout = QVBoxLayout(output_card)
        output_layout.setContentsMargins(16, 14, 16, 14)
        output_layout.setSpacing(10)
        output_layout.addWidget(section_header("Куда сохранить", "Папка создаётся автоматически"))
        row = QHBoxLayout()
        self.output_edit = QLineEdit(str(settings.get("export.output_dir", "") or ""))
        self.output_edit.setPlaceholderText("По умолчанию: данные приложения / exports")
        row.addWidget(self.output_edit, 1)
        browse = QPushButton("Выбрать…")
        browse.setCursor(Qt.PointingHandCursor)
        browse.clicked.connect(self._browse_output)
        row.addWidget(browse)
        output_layout.addLayout(row)
        self.size_label = QLabel("")
        self.size_label.setObjectName("tinyMuted")
        output_layout.addWidget(self.size_label)
        layout.addWidget(output_card)

        self.summary = QLabel("")
        self.summary.setObjectName("muted")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)

        footer = QHBoxLayout()
        footer.addStretch(1)
        cancel = QPushButton("Отмена")
        cancel.setCursor(Qt.PointingHandCursor)
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        export = QPushButton("Начать экспорт")
        export.setProperty("variant", "primary")
        export.setCursor(Qt.PointingHandCursor)
        export.clicked.connect(self._validate)
        footer.addWidget(export)
        outer.addLayout(footer)

        self._apply_preset(str(settings.get("export.preset_id", "tiktok")))
        index = self.crop_combo.findData(str(settings.get("export.crop_mode", "auto")))
        if index >= 0:
            self.crop_combo.setCurrentIndex(index)
        index = self.encoder_combo.findData(
            str(settings.get("export.video_encoder", "auto"))
        )
        if index >= 0:
            self.encoder_combo.setCurrentIndex(index)
        index = self.style_combo.findData(str(settings.get("export.subtitle_style", "neon")))
        if index >= 0:
            self.style_combo.setCurrentIndex(index)
        index = self.position_combo.findData(
            str(settings.get("export.subtitle_position", "auto"))
        )
        if index >= 0:
            self.position_combo.setCurrentIndex(index)
        self._update_size()

    def _apply_preset(self, preset_id: str) -> None:
        preset = get_preset(preset_id)
        with QSignalBlocker(self.width_spin), QSignalBlocker(self.height_spin):
            self.width_spin.setValue(preset.width)
            self.height_spin.setValue(preset.height)
        index = self.fps_combo.findData(preset.fps)
        if index >= 0:
            self.fps_combo.setCurrentIndex(index)
        index = self.bitrate_combo.findData(preset.video_bitrate)
        if index >= 0:
            self.bitrate_combo.setCurrentIndex(index)
        index = self.style_combo.findData(preset.subtitle_style)
        if index >= 0:
            self.style_combo.setCurrentIndex(index)
        self._update_size()

    def _update_size(self) -> None:
        try:
            bitrate = self.bitrate_combo.currentData()
            number = float(str(bitrate).rstrip("M"))
            seconds = sum(clip.duration for clip in self.clips)
            megabytes = number * 1_000_000 / 8 * seconds / (1024 * 1024)
            self.size_label.setText(
                f"Примерный размер: ≈ {format_bytes(megabytes * 1024 * 1024)} на все клипы. "
                f"Разрешение: {self.width_spin.value()}×{self.height_spin.value()}."
            )
        except Exception:
            self.size_label.setText("")
        self.summary.setText(
            "Будет создан MP4 (H.264/AAC) с ключевыми кадрами для быстрой загрузки. "
            "Аппаратный кодировщик ускоряет рендеринг, а при недоступности "
            "автоматически используется x264. Экспорт выполняется локально."
        )

    def _browse_music(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Фоновая музыка",
            self.music_edit.text().strip() or str(Path.home()),
            "Аудио (*.mp3 *.wav *.m4a *.aac *.ogg *.flac)",
        )
        if path:
            self.music_edit.setText(path)

    def _persist_content_defaults(self) -> None:
        music_path = self.music_edit.text().strip()
        try:
            self.settings.update(
                {
                    "export": {
                        "music_path": music_path,
                        "music_volume": round(self.music_volume_spin.value() / 100.0, 3),
                        "music_ducking": self.ducking_checkbox.isChecked(),
                        "hook_enabled": self.hook_checkbox.isChecked(),
                        "hook_text": self.hook_edit.text().strip(),
                        "hook_duration": round(self.hook_duration_spin.value(), 2),
                        "cta_enabled": self.cta_checkbox.isChecked(),
                        "cta_text": self.cta_edit.text().strip(),
                        "cta_duration": round(self.cta_duration_spin.value(), 2),
                        "make_cover": self.cover_checkbox.isChecked(),
                        "variant_count": int(self.variants_spin.value()),
                        "speaker_labels": self.speakers_checkbox.isChecked(),
                        "streamer_layout": self.streamer_checkbox.isChecked(),
                    }
                }
            )
        except Exception:
            log.debug("Could not persist content defaults", exc_info=True)

    def _browse_output(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self,
            "Папка для готовых клипов",
            self.output_edit.text() or str(Path.home()),
        )
        if directory:
            self.output_edit.setText(directory)

    def _validate(self) -> None:
        width = self.width_spin.value()
        height = self.height_spin.value()
        music = self.music_edit.text().strip()
        if music and not Path(music).is_file():
            QMessageBox.warning(
                self,
                "Музыка не найдена",
                "Выбранный файл музыки не существует. Укажите другой файл "
                "или очистите поле.",
            )
            return
        if width % 2:
            width += 1
        if height % 2:
            height += 1
        self.width_spin.setValue(width)
        self.height_spin.setValue(height)
        if height <= width:
            QMessageBox.warning(
                self,
                "Неверный формат",
                "Для TikTok, Shorts и Reels высота должна быть больше ширины. "
                "Сейчас выбран горизонтальный или квадратный кадр — это допустимо, "
                "но проверьте результат.",
            )
        self._persist_content_defaults()
        self.accept()

    def export_options(self) -> ExportOptions:
        return ExportOptions(
            preset_id=self.preset_chips.value,
            width=self.width_spin.value() + (self.width_spin.value() % 2),
            height=self.height_spin.value() + (self.height_spin.value() % 2),
            fps=int(self.fps_combo.currentData()),
            video_bitrate=str(self.bitrate_combo.currentData()),
            video_encoder=str(self.encoder_combo.currentData()),
            audio_bitrate="192k",
            crop_mode=str(self.crop_combo.currentData()),
            subtitles=self.subtitles_checkbox.isChecked(),
            save_srt=self.srt_checkbox.isChecked(),
            save_metadata=self.metadata_checkbox.isChecked(),
            subtitle_style=str(self.style_combo.currentData()),
            subtitle_position=str(self.position_combo.currentData()),
            normalize_audio=self.normalize_checkbox.isChecked(),
            output_dir=self.output_edit.text().strip(),
            filename_template="{index:02d}_{title}",
            make_thumbnail=True,
            music_path=self.music_edit.text().strip(),
            music_volume=round(self.music_volume_spin.value() / 100.0, 3),
            music_ducking=self.ducking_checkbox.isChecked(),
            hook_enabled=self.hook_checkbox.isChecked(),
            hook_text=self.hook_edit.text().strip(),
            hook_duration=round(self.hook_duration_spin.value(), 2),
            cta_enabled=self.cta_checkbox.isChecked(),
            cta_text=self.cta_edit.text().strip(),
            cta_duration=round(self.cta_duration_spin.value(), 2),
            logo_enabled=self.logo_checkbox.isChecked(),
            logo_path=str(self.settings.get("brand.logo_path", "") or ""),
            logo_position=str(
                self.settings.get("brand.logo_position", "top_right") or "top_right"
            ),
            logo_opacity=float(
                self.settings.get("brand.logo_opacity", 0.85) or 0.85
            ),
            brand_handle=str(self.settings.get("brand.handle", "") or ""),
            accent_color=str(self.settings.get("brand.accent", "#8B5CF6") or "#8B5CF6"),
            make_cover=self.cover_checkbox.isChecked(),
            variant_count=int(self.variants_spin.value()),
            speaker_labels=self.speakers_checkbox.isChecked(),
            streamer_layout=self.streamer_checkbox.isChecked(),
        )


# ---------------------------------------------------------------------------
# Video player
# ---------------------------------------------------------------------------
class VideoPlayerDialog(QDialog):
    def __init__(self, path: str | Path, title: str = "Предпросмотр", parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.setWindowTitle(title)
        self.setModal(False)
        self.resize(720, 900)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 12)
        layout.setSpacing(8)
        self.video = QVideoWidget()
        self.video.setStyleSheet("background: #050309; border-radius: 10px;")
        self.video.setMinimumSize(360, 640)
        layout.addWidget(self.video, 1)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.player.setAudioOutput(self.audio)
        self.player.setVideoOutput(self.video)
        self.audio.setVolume(0.9)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.play_button = QPushButton("▶")
        self.play_button.setFixedSize(34, 34)
        self.play_button.setCursor(Qt.PointingHandCursor)
        self.play_button.clicked.connect(self._toggle_play)
        controls.addWidget(self.play_button)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderMoved.connect(self.player.setPosition)
        controls.addWidget(self.slider, 1)
        self.time_label = QLabel("0:00 / 0:00")
        self.time_label.setObjectName("tinyMuted")
        controls.addWidget(self.time_label)
        self.mute_button = QPushButton("🔊")
        self.mute_button.setFixedSize(32, 32)
        self.mute_button.setCursor(Qt.PointingHandCursor)
        self.mute_button.clicked.connect(self._toggle_mute)
        controls.addWidget(self.mute_button)
        layout.addLayout(controls)
        footer = QHBoxLayout()
        self.error_label = QLabel("")
        self.error_label.setObjectName("dangerText")
        footer.addWidget(self.error_label, 1)
        open_external = QPushButton("Открыть в плеере")
        open_external.setProperty("variant", "ghost")
        open_external.setCursor(Qt.PointingHandCursor)
        open_external.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path)))
        )
        footer.addWidget(open_external)
        close = QPushButton("Закрыть")
        close.setCursor(Qt.PointingHandCursor)
        close.clicked.connect(self.close)
        footer.addWidget(close)
        layout.addLayout(footer)

        self.player.positionChanged.connect(self._position_changed)
        self.player.durationChanged.connect(self._duration_changed)
        self.player.playbackStateChanged.connect(self._state_changed)
        self.player.errorOccurred.connect(self._error)
        self.player.mediaStatusChanged.connect(self._status)
        self.player.setSource(QUrl.fromLocalFile(str(self.path)))
        QTimer.singleShot(250, self.player.play)
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self._toggle_play)

    def _toggle_play(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
        else:
            if self.player.mediaStatus() == QMediaPlayer.EndOfMedia:
                self.player.setPosition(0)
            self.player.play()

    def _toggle_mute(self) -> None:
        muted = self.audio.isMuted()
        self.audio.setMuted(not muted)
        self.mute_button.setText("🔇" if not muted else "🔊")

    def _position_changed(self, position: int) -> None:
        if not self.slider.isSliderDown():
            self.slider.setValue(position)
        self.time_label.setText(
            f"{format_duration(position / 1000)} / "
            f"{format_duration(self.player.duration() / 1000)}"
        )

    def _duration_changed(self, duration: int) -> None:
        self.slider.setRange(0, max(0, duration))

    def _state_changed(self, state) -> None:
        self.play_button.setText(
            "❚❚" if state == QMediaPlayer.PlayingState else "▶"
        )

    def _status(self, status) -> None:
        if status == QMediaPlayer.EndOfMedia:
            self.play_button.setText("↻")
        elif status == QMediaPlayer.InvalidMedia:
            self.error_label.setText("Не удалось открыть видео. Попробуйте открыть его во внешнем плеере.")

    def _error(self, error, error_string: str) -> None:
        if error != QMediaPlayer.NoError:
            log.warning("Media player error: %s", error_string)
            self.error_label.setText(
                "Встроенный плеер не открыл файл. Используйте «Открыть в плеере»."
            )

    def closeEvent(self, event) -> None:  # noqa: N802
        self.player.stop()
        self.player.setSource(QUrl())
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Export history
# ---------------------------------------------------------------------------
class ExportHistoryDialog(QDialog):
    def __init__(self, db: Database, project: ProjectRecord, parent=None):
        super().__init__(parent)
        self.db = db
        self.project = project
        self.setWindowTitle("История экспортов")
        self.setModal(True)
        self.resize(720, 560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 16)
        layout.setSpacing(12)
        title = QLabel("История экспортов")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        subtitle = QLabel(project.display_name)
        subtitle.setObjectName("muted")
        layout.addWidget(subtitle)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        self.entries = QVBoxLayout(content)
        self.entries.setContentsMargins(0, 0, 0, 0)
        self.entries.setSpacing(8)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        export_records = self.db.list_exports(project_id=project.id, limit=50)
        if not export_records:
            empty = QLabel(
                "Экспортов ещё не было. Готовые клипы появятся здесь с кнопкой "
                "открытия папки."
            )
            empty.setObjectName("muted")
            empty.setWordWrap(True)
            self.entries.addWidget(empty)
        for record in export_records:
            frame = QFrame()
            frame.setObjectName("rowCard")
            row = QHBoxLayout(frame)
            row.setContentsMargins(13, 10, 13, 10)
            row.setSpacing(10)
            info = QVBoxLayout()
            info.setSpacing(2)
            name = QLabel(
                f"{record.resolution or 'экспорт'} · {len(record.files)} файл(ов)"
            )
            name.setStyleSheet("font-weight: 600; color: #F5F1FF;")
            info.addWidget(name)
            when = QLabel(
                f"{record.created_at[:16].replace('T', ' ')} · "
                f"{'готово' if record.status == 'done' else record.status}"
            )
            when.setObjectName("tinyMuted")
            info.addWidget(when)
            if record.error:
                error = QLabel(record.error[-180:])
                error.setObjectName("dangerText")
                error.setWordWrap(True)
                info.addWidget(error)
            row.addLayout(info, 1)
            if record.files:
                open_button = QPushButton("Открыть папку")
                open_button.setCursor(Qt.PointingHandCursor)
                folder = Path(record.files[0]).parent
                open_button.clicked.connect(
                    lambda checked=False, f=folder: QDesktopServices.openUrl(
                        QUrl.fromLocalFile(str(f))
                    )
                )
                row.addWidget(open_button)
            self.entries.addWidget(frame)
        self.entries.addStretch(1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        close = QPushButton("Закрыть")
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        layout.addLayout(footer)


# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------
def show_about(
    parent: QWidget | None, version: str = __version__
) -> None:
    dialog = QDialog(parent)
    dialog.setWindowTitle("О DrearCut AI")
    dialog.setModal(True)
    dialog.setFixedWidth(560)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(26, 24, 26, 18)
    layout.setSpacing(12)
    logo = QLabel()
    icon = theme.app_icon().pixmap(64, 64)
    logo.setPixmap(icon)
    layout.addWidget(logo, 0, Qt.AlignHCenter)
    title = QLabel("DrearCut AI")
    title.setAlignment(Qt.AlignCenter)
    title.setStyleSheet("font-size: 20pt; font-weight: 700; color: #FFFFFF;")
    layout.addWidget(title)
    subtitle = QLabel("by Mr Drear")
    subtitle.setAlignment(Qt.AlignCenter)
    subtitle.setObjectName("accentText")
    layout.addWidget(subtitle)
    text = QLabel(
        f"Версия {version}\n\n"
        "Локальный AI-монтажёр для длинных видео. Анализ, распознавание речи, "
        "поиск моментов, кадрирование и экспорт выполняются на этом компьютере. "
        "Видео и транскрипты не отправляются в интернет.\n\n"
        "Модели: Qwen3-VL (Apache-2.0), Whisper (MIT) · Движок llama.cpp · FFmpeg.\n"
        "Данные приложения: " + str(data_root()) + "\n\n"
        "Проект бесплатный и открытый. Если он экономит вам время, поддержите "
        "разработку — это помогает выпускать новые функции."
    )
    text.setWordWrap(True)
    text.setObjectName("muted")
    text.setAlignment(Qt.AlignCenter)
    layout.addWidget(text)
    buttons = QHBoxLayout()
    buttons.setSpacing(8)
    github = QPushButton("GitHub")
    github.setCursor(Qt.PointingHandCursor)
    github.clicked.connect(
        lambda: QDesktopServices.openUrl(QUrl(GITHUB_URL))
    )
    buttons.addWidget(github)
    support = QPushButton("♥ Поддержать проект")
    support.setProperty("variant", "primary")
    support.setCursor(Qt.PointingHandCursor)
    support.clicked.connect(
        lambda: QDesktopServices.openUrl(QUrl(DONATION_URL))
    )
    buttons.addWidget(support)
    close = QPushButton("Закрыть")
    close.setCursor(Qt.PointingHandCursor)
    close.clicked.connect(dialog.accept)
    buttons.addWidget(close)
    layout.addLayout(buttons)
    dialog.exec()
