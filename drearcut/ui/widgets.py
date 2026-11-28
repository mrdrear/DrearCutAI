"""Reusable, hand-painted widgets for the DrearCut AI interface."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from PySide6.QtCore import QPoint, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..core.models import (
    ClipRecord,
    ProjectRecord,
    clip_count_text,
    format_bytes as _format_bytes,
    format_duration,
)
from . import theme


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def format_bytes(size: float) -> str:
    return _format_bytes(size)


def time_ago(iso_timestamp: str) -> str:
    if not iso_timestamp:
        return ""
    try:
        moment = datetime.fromisoformat(iso_timestamp)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        seconds = max(0, int((datetime.now(timezone.utc) - moment).total_seconds()))
    except Exception:
        return ""
    from ..i18n import is_english

    if is_english():
        if seconds < 60:
            return "just now"
        if seconds < 3600:
            return f"{seconds // 60} min ago"
        if seconds < 86400:
            return f"{seconds // 3600} h ago"
        if seconds < 86400 * 7:
            return f"{seconds // 86400} d ago"
        return moment.astimezone().strftime("%b %d, %Y")
    if seconds < 60:
        return "только что"
    if seconds < 3600:
        return f"{seconds // 60} мин назад"
    if seconds < 86400:
        return f"{seconds // 3600} ч назад"
    if seconds < 86400 * 7:
        return f"{seconds // 86400} дн назад"
    return moment.astimezone().strftime("%d.%m.%Y")


def score_colour(score: float) -> str:
    if score >= 8.2:
        return theme.SUCCESS
    if score >= 6.4:
        return theme.ACCENT_LIGHT
    if score >= 4.5:
        return theme.WARNING
    return theme.MUTED


def status_badge(project: ProjectRecord) -> tuple[str, str]:
    status = (project.status or "new").lower()
    mapping = {
        "new": ("Новый", ""),
        "queued": ("В очереди", "info"),
        "analyzing": ("Анализ…", "accent"),
        "paused": ("Пауза", "warning"),
        "ready": ("Готово", "success"),
        "error": ("Ошибка", "danger"),
    }
    return mapping.get(status, (status.title(), ""))


def rounded_pixmap(path: str | Path, width: int, height: int, radius: int = 10) -> QPixmap:
    """Load and centre-crop a thumbnail into a rounded rectangle."""
    target = QPixmap(width, height)
    target.fill(Qt.transparent)
    painter = QPainter(target)
    painter.setRenderHint(QPainter.Antialiasing)
    clip = QPainterPath()
    clip.addRoundedRect(QRectF(0, 0, width, height), radius, radius)
    painter.setClipPath(clip)
    pixmap = QPixmap(str(path)) if path else QPixmap()
    if pixmap.isNull():
        gradient = QLinearGradient(0, 0, width, height)
        gradient.setColorAt(0, QColor("#2A1B4A"))
        gradient.setColorAt(1, QColor("#170F28"))
        painter.fillRect(0, 0, width, height, QBrush(gradient))
        painter.setPen(QPen(QColor("#6D5A93"), 1))
        side = min(width, height) * 0.26
        cx, cy = width / 2, height / 2
        painter.setBrush(QColor("#8B5CF6"))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(QPoint(int(cx), int(cy)), int(side), int(side))
        painter.setBrush(QColor("#FFFFFF"))
        triangle = QPainterPath()
        triangle.moveTo(cx - side * 0.24, cy - side * 0.42)
        triangle.lineTo(cx + side * 0.5, cy)
        triangle.lineTo(cx - side * 0.24, cy + side * 0.42)
        triangle.closeSubpath()
        painter.drawPath(triangle)
    else:
        scaled = pixmap.scaled(
            width, height, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
        )
        source_x = max(0, (scaled.width() - width) // 2)
        source_y = max(0, (scaled.height() - height) // 2)
        painter.drawPixmap(
            0, 0, width, height, scaled, source_x, source_y, width, height
        )
    painter.setClipping(False)
    painter.setPen(QPen(QColor(255, 255, 255, 22), 1))
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(QRectF(0.5, 0.5, width - 1, height - 1), radius, radius)
    painter.end()
    return target


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class Card(QFrame):
    def __init__(self, parent: QWidget | None = None, *, soft: bool = False):
        super().__init__(parent)
        self.setObjectName("cardSoft" if soft else "card")


class Divider(QFrame):
    def __init__(self, vertical: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("vdivider" if vertical else "divider")


class Badge(QLabel):
    def __init__(self, text: str = "", role: str = "", parent: QWidget | None = None):
        super().__init__(text, parent)
        self.setObjectName("badge")
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.set_role(role)

    def set_role(self, role: str) -> None:
        self.setProperty("role", role)
        self.style().unpolish(self)
        self.style().polish(self)

    def set_state(self, text: str, role: str = "") -> None:
        self.setText(text)
        self.set_role(role)
        self.setVisible(bool(text))


class ScoreRing(QWidget):
    """Compact arc score indicator."""

    def __init__(self, score: float = 0.0, size: int = 52, parent: QWidget | None = None):
        super().__init__(parent)
        self._score = 0.0
        self._size = size
        self.setFixedSize(size, size)
        self.set_score(score)

    def set_score(self, score: float) -> None:
        self._score = max(0.0, min(10.0, float(score or 0.0)))
        self.setToolTip(f"Относительная оценка: {self._score:.1f} из 10")
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(4, 4, self._size - 8, self._size - 8)
        pen = QPen(QColor("#2A2040"), 4.5)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawArc(rect, 0, 360 * 16)
        colour = QColor(score_colour(self._score))
        pen.setColor(colour)
        painter.setPen(pen)
        painter.drawArc(rect, 90 * 16, int(-360 * 16 * (self._score / 10.0)))
        font = QFont("Segoe UI", max(7, int(self._size * 0.20)))
        font.setWeight(QFont.Bold)
        painter.setFont(font)
        painter.setPen(QColor("#F5F1FF"))
        painter.drawText(
            QRectF(0, 0, self._size, self._size),
            Qt.AlignCenter,
            f"{self._score:.1f}",
        )
        painter.end()


class StatTile(QWidget):
    def __init__(
        self,
        value: str,
        label: str,
        accent: str = theme.TEXT,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.value = QLabel(value)
        self.value.setStyleSheet(
            f"font-size: 16pt; font-weight: 700; color: {accent}; background: transparent;"
        )
        self.label = QLabel(label)
        self.label.setObjectName("tinyMuted")
        layout.addWidget(self.value)
        layout.addWidget(self.label)

    def set_value(self, value: str, accent: str | None = None) -> None:
        self.value.setText(value)
        if accent:
            self.value.setStyleSheet(
                f"font-size: 16pt; font-weight: 700; color: {accent}; background: transparent;"
            )


class Thumbnail(QLabel):
    def __init__(
        self,
        width: int = 320,
        height: int = 180,
        radius: int = 10,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._width = width
        self._height = height
        self._radius = radius
        self.setFixedSize(width, height)
        self.setPixmap(rounded_pixmap("", width, height, radius))

    def set_image(self, path: str | Path | None) -> None:
        self.setPixmap(rounded_pixmap(path or "", self._width, self._height, self._radius))


class PageHeader(QWidget):
    def __init__(
        self,
        title: str,
        subtitle: str = "",
        right: QWidget | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        text_layout = QVBoxLayout()
        text_layout.setSpacing(4)
        self.title = QLabel(title)
        self.title.setObjectName("pageTitle")
        text_layout.addWidget(self.title)
        self.subtitle = QLabel(subtitle)
        self.subtitle.setObjectName("pageSubtitle")
        self.subtitle.setWordWrap(True)
        self.subtitle.setVisible(bool(subtitle))
        text_layout.addWidget(self.subtitle)
        layout.addLayout(text_layout, 1)
        if right is not None:
            layout.addWidget(right, 0, Qt.AlignTop)

    def set_subtitle(self, text: str) -> None:
        self.subtitle.setText(text)
        self.subtitle.setVisible(bool(text))


def section_header(title: str, subtitle: str = "", right: QWidget | None = None) -> QWidget:
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(12)
    text = QVBoxLayout()
    text.setSpacing(2)
    label = QLabel(title)
    label.setObjectName("sectionTitle")
    text.addWidget(label)
    if subtitle:
        caption = QLabel(subtitle)
        caption.setObjectName("muted")
        caption.setWordWrap(True)
        text.addWidget(caption)
    layout.addLayout(text, 1)
    if right is not None:
        layout.addWidget(right, 0, Qt.AlignTop)
    return widget


class EmptyState(QWidget):
    def __init__(
        self,
        glyph: str,
        title: str,
        description: str,
        button: QWidget | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 42, 28, 42)
        layout.setSpacing(10)
        layout.setAlignment(Qt.AlignCenter)
        icon = QLabel(glyph)
        icon.setAlignment(Qt.AlignCenter)
        icon.setStyleSheet(
            "font-size: 34pt; color: #8B5CF6; background: transparent;"
        )
        layout.addWidget(icon)
        title_label = QLabel(title)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet(
            "font-size: 14pt; font-weight: 600; color: #F5F1FF; background: transparent;"
        )
        layout.addWidget(title_label)
        desc = QLabel(description)
        desc.setAlignment(Qt.AlignCenter)
        desc.setWordWrap(True)
        desc.setObjectName("muted")
        desc.setMaximumWidth(520)
        layout.addWidget(desc, 0, Qt.AlignHCenter)
        if button is not None:
            layout.addSpacing(6)
            layout.addWidget(button, 0, Qt.AlignHCenter)


# ---------------------------------------------------------------------------
# Project card
# ---------------------------------------------------------------------------
class ProjectCard(Card):
    openRequested = Signal(str)
    analyzeRequested = Signal(str)

    def __init__(self, project: ProjectRecord, parent: QWidget | None = None):
        super().__init__(parent)
        self.project = project
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumWidth(280)
        self.setMaximumHeight(330)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.thumbnail = Thumbnail(330, 168, 9)
        self.thumbnail.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.thumbnail.setMinimumWidth(240)
        layout.addWidget(self.thumbnail)

        title = QLabel(project.display_name)
        title.setObjectName("cardTitle")
        title.setWordWrap(True)
        title.setMaximumHeight(46)
        layout.addWidget(title)

        meta = QLabel(
            f"{format_duration(project.duration)} · {project.width}×{project.height}"
            + (f" · {clip_count_text(project.clip_count)}" if project.clip_count else "")
        )
        meta.setObjectName("tinyMuted")
        layout.addWidget(meta)

        footer = QHBoxLayout()
        footer.setSpacing(6)
        label, role = status_badge(project)
        self.badge = Badge(label, role)
        footer.addWidget(self.badge)
        footer.addStretch(1)
        self.open_button = QPushButton("Открыть")
        self.open_button.setCursor(Qt.PointingHandCursor)
        self.open_button.clicked.connect(lambda: self.openRequested.emit(project.id))
        footer.addWidget(self.open_button)
        layout.addLayout(footer)

        self.setToolTip(project.source_path)
        self.update_from(project)

    def update_from(self, project: ProjectRecord) -> None:
        self.project = project
        self.thumbnail.set_image(project.thumbnail_path)
        label, role = status_badge(project)
        self.badge.set_state(label, role)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.openRequested.emit(self.project.id)
        super().mouseReleaseEvent(event)


# ---------------------------------------------------------------------------
# Clip row
# ---------------------------------------------------------------------------
class ClipRow(QFrame):
    editRequested = Signal(str)
    exportRequested = Signal(str)
    previewRequested = Signal(str)
    feedbackChanged = Signal(str, int)
    deleteRequested = Signal(str)
    duplicateRequested = Signal(str)
    copyRequested = Signal(str)

    def __init__(self, clip: ClipRecord, parent: QWidget | None = None):
        super().__init__(parent)
        self.clip = clip
        self.setObjectName("rowCard")
        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 10, 12, 10)
        outer.setSpacing(13)

        self.thumbnail = Thumbnail(148, 84, 8)
        thumb_holder = QFrame()
        thumb_holder.setObjectName("thumbFrame")
        thumb_layout = QVBoxLayout(thumb_holder)
        thumb_layout.setContentsMargins(1, 1, 1, 1)
        thumb_layout.addWidget(self.thumbnail)
        outer.addWidget(thumb_holder, 0, Qt.AlignTop)

        body = QVBoxLayout()
        body.setSpacing(4)
        title = QLabel(clip.title or "Без названия")
        title.setObjectName("strong")
        title.setWordWrap(True)
        title.setMaximumHeight(40)
        body.addWidget(title)

        summary = QLabel((clip.summary or clip.transcript or "").strip())
        summary.setObjectName("muted")
        summary.setWordWrap(False)
        summary.setMaximumHeight(20)
        if summary.text():
            metrics = QFontMetrics(summary.font())
            summary.setText(
                metrics.elidedText(summary.text(), Qt.ElideRight, 580)
            )
        body.addWidget(summary)

        meta_row = QHBoxLayout()
        meta_row.setSpacing(8)
        time_label = QLabel(
            f"{format_duration(clip.start)} – {format_duration(clip.end)} · {clip.duration:.0f} с"
        )
        time_label.setObjectName("tinyMuted")
        meta_row.addWidget(time_label)
        if clip.category:
            meta_row.addWidget(Badge(clip.category, "accent"))
        if clip.crop_mode == "fit_blur":
            meta_row.addWidget(Badge("весь кадр", "info"))
        elif clip.crop_mode == "auto":
            meta_row.addWidget(Badge("авто-кадр", ""))
        meta_row.addStretch(1)
        body.addLayout(meta_row)

        self.feedback_note = QLabel("")
        self.feedback_note.setObjectName("successText")
        self.feedback_note.setVisible(bool(clip.feedback))
        if clip.feedback:
            self._update_feedback_note(clip.feedback)
        body.addWidget(self.feedback_note)
        outer.addLayout(body, 1)

        side = QVBoxLayout()
        side.setSpacing(6)
        side.setAlignment(Qt.AlignTop | Qt.AlignRight)
        self.score = ScoreRing(clip.total_score, 48)
        side.addWidget(self.score, 0, Qt.AlignRight)

        buttons = QHBoxLayout()
        buttons.setSpacing(4)
        preview = QPushButton("▶")
        preview.setObjectName("iconButton")
        preview.setToolTip("Предпросмотр клипа")
        preview.setFixedSize(30, 30)
        preview.clicked.connect(lambda: self.previewRequested.emit(clip.id))
        buttons.addWidget(preview)

        self.like_button = QPushButton("👍")
        self.like_button.setObjectName("iconButton")
        self.like_button.setToolTip("Нравится — персонализация учтёт это")
        self.like_button.setFixedSize(30, 30)
        self.like_button.setProperty("selected", clip.feedback > 0)
        self.like_button.clicked.connect(self._like_clicked)
        buttons.addWidget(self.like_button)

        self.dislike_button = QPushButton("👎")
        self.dislike_button.setObjectName("iconButton")
        self.dislike_button.setToolTip("Не нравится")
        self.dislike_button.setFixedSize(30, 30)
        self.dislike_button.setProperty("selected", clip.feedback < 0)
        self.dislike_button.clicked.connect(self._dislike_clicked)
        buttons.addWidget(self.dislike_button)
        side.addLayout(buttons)

        action_row = QHBoxLayout()
        action_row.setSpacing(5)
        edit = QPushButton("Изменить")
        edit.setCursor(Qt.PointingHandCursor)
        edit.clicked.connect(lambda: self.editRequested.emit(clip.id))
        action_row.addWidget(edit)
        export = QPushButton("Экспорт")
        export.setProperty("variant", "primary")
        export.setCursor(Qt.PointingHandCursor)
        export.clicked.connect(lambda: self.exportRequested.emit(clip.id))
        action_row.addWidget(export)
        more = QPushButton("⋯")
        more.setObjectName("iconButton")
        more.setToolTip("Ещё действия")
        more.setFixedSize(30, 30)
        more.clicked.connect(self._show_menu)
        action_row.addWidget(more)
        side.addLayout(action_row)
        outer.addLayout(side, 0)

    def _show_menu(self) -> None:
        menu = QMenu(self)
        copy_action = menu.addAction("Копировать заголовок и хештеги")
        copy_action.triggered.connect(lambda: self.copyRequested.emit(self.clip.id))
        duplicate_action = menu.addAction("Дублировать клип")
        duplicate_action.triggered.connect(
            lambda: self.duplicateRequested.emit(self.clip.id)
        )
        menu.addSeparator()
        delete_action = menu.addAction("Удалить клип…")
        delete_action.triggered.connect(lambda: self.deleteRequested.emit(self.clip.id))
        button = self.sender()
        if isinstance(button, QPushButton):
            menu.exec(button.mapToGlobal(QPoint(0, button.height())))
        else:
            menu.exec(self.mapToGlobal(QPoint(0, self.height())))

    def _like_clicked(self) -> None:
        self.feedbackChanged.emit(self.clip.id, 0 if self.clip.feedback > 0 else 1)

    def _dislike_clicked(self) -> None:
        self.feedbackChanged.emit(self.clip.id, 0 if self.clip.feedback < 0 else -1)

    def _update_feedback_note(self, value: int) -> None:
        self.feedback_note.setText(
            "Вам понравился этот клип" if value > 0 else "Отмечен как неудачный"
        )
        self.feedback_note.setObjectName(
            "successText" if value > 0 else "dangerText"
        )
        self.feedback_note.style().unpolish(self.feedback_note)
        self.feedback_note.style().polish(self.feedback_note)

    def set_feedback(self, value: int) -> None:
        self.clip.feedback = value
        for widget, selected in (
            (self.like_button, value > 0),
            (self.dislike_button, value < 0),
        ):
            widget.setProperty("selected", selected)
            widget.style().unpolish(widget)
            widget.style().polish(widget)
        self.feedback_note.setVisible(bool(value))
        if value:
            self._update_feedback_note(value)
        if value > 0:
            self.score.set_score(min(10.0, self.clip.total_score + 0.5))
        elif value < 0:
            self.score.set_score(max(0.0, self.clip.total_score - 2.5))
        else:
            self.score.set_score(self.clip.total_score)


# ---------------------------------------------------------------------------
# Drop zone
# ---------------------------------------------------------------------------
SUPPORTED_VIDEO_SUFFIXES = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
    ".wmv",
    ".mpg",
    ".mpeg",
    ".ts",
    ".mts",
    ".flv",
}


class FileDropArea(QFrame):
    filesDropped = Signal(list)
    browseRequested = Signal()
    linkRequested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("dropZone")
        self.setAcceptDrops(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(190)
        self.setProperty("dragActive", False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 26, 24, 26)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignCenter)

        glyph = QLabel("＋")
        glyph.setAlignment(Qt.AlignCenter)
        glyph.setStyleSheet(
            "font-size: 30pt; color: #A78BFA; background: transparent;"
        )
        layout.addWidget(glyph)
        title = QLabel("Перетащите видео сюда")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size: 14pt; font-weight: 600; color: #F5F1FF; background: transparent;"
        )
        layout.addWidget(title)
        subtitle = QLabel("MP4, MOV, MKV, AVI, WEBM · можно выбрать несколько файлов")
        subtitle.setObjectName("muted")
        subtitle.setAlignment(Qt.AlignCenter)
        layout.addWidget(subtitle)
        self.button = QPushButton("Выбрать видео")
        self.button.setProperty("variant", "primary")
        self.button.setCursor(Qt.PointingHandCursor)
        self.button.clicked.connect(self.browseRequested.emit)
        layout.addWidget(self.button, 0, Qt.AlignHCenter)
        self.link_button = QPushButton("Или добавьте по ссылке")
        self.link_button.setProperty("variant", "ghost")
        self.link_button.setCursor(Qt.PointingHandCursor)
        self.link_button.clicked.connect(self.linkRequested.emit)
        layout.addWidget(self.link_button, 0, Qt.AlignHCenter)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_drag(True)
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._set_drag(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        self._set_drag(False)
        paths = [
            url.toLocalFile()
            for url in event.mimeData().urls()
            if url.isLocalFile() and Path(url.toLocalFile()).is_file()
        ]
        if paths:
            event.acceptProposedAction()
            self.filesDropped.emit(paths)
        else:
            event.ignore()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.browseRequested.emit()
        super().mouseReleaseEvent(event)

    def _set_drag(self, active: bool) -> None:
        self.setProperty("dragActive", active)
        self.style().unpolish(self)
        self.style().polish(self)


# ---------------------------------------------------------------------------
# Toast
# ---------------------------------------------------------------------------
class Toast(QFrame):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("toast")
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setFixedWidth(380)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 12, 16, 12)
        layout.setSpacing(10)
        self.accent = QFrame()
        self.accent.setFixedWidth(3)
        self.accent.setStyleSheet(
            f"background: {theme.ACCENT}; border-radius: 1px;"
        )
        layout.addWidget(self.accent)
        text_layout = QVBoxLayout()
        text_layout.setSpacing(2)
        self.title = QLabel("")
        self.title.setStyleSheet("font-weight: 600; color: #FFFFFF;")
        self.message = QLabel("")
        self.message.setObjectName("muted")
        self.message.setWordWrap(True)
        text_layout.addWidget(self.title)
        text_layout.addWidget(self.message)
        layout.addLayout(text_layout, 1)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def show_message(self, title: str, message: str = "", kind: str = "info", duration: int = 4200) -> None:
        colours = {
            "success": theme.SUCCESS,
            "warning": theme.WARNING,
            "danger": theme.DANGER,
            "info": theme.ACCENT,
        }
        self.accent.setStyleSheet(
            f"background: {colours.get(kind, theme.ACCENT)}; border-radius: 1px;"
        )
        self.title.setText(title)
        self.message.setText(message)
        self.message.setVisible(bool(message))
        self.adjustSize()
        self.setFixedWidth(380)
        self.reposition()
        self.show()
        self.raise_()
        self._timer.start(duration)

    def reposition(self) -> None:
        parent = self.parentWidget()
        if not parent:
            return
        self.move(
            max(12, parent.width() - self.width() - 26),
            max(12, parent.height() - self.height() - 26),
        )


# ---------------------------------------------------------------------------
# Selectable chip row
# ---------------------------------------------------------------------------
class ChipGroup(QWidget):
    changed = Signal(str)

    def __init__(self, options: Iterable[tuple[str, str]], value: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._buttons: dict[str, QPushButton] = {}
        for key, label in options:
            button = QPushButton(label)
            button.setProperty("variant", "chip")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(lambda checked=False, k=key: self.set_value(k, emit=True))
            layout.addWidget(button)
            self._buttons[key] = button
        layout.addStretch(1)
        self._value = value
        self.set_value(value or (next(iter(self._buttons), "")))

    @property
    def value(self) -> str:
        return self._value

    def set_value(self, value: str, emit: bool = False) -> None:
        if value not in self._buttons:
            return
        changed = value != self._value
        self._value = value
        for key, button in self._buttons.items():
            button.setChecked(key == value)
        if emit and changed:
            self.changed.emit(value)


class ClickableFrame(QFrame):
    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)
