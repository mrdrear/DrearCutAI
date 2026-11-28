"""Interactive clip range timeline used by the clip editor."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..i18n import is_english
from . import theme

_HANDLE_GRAB = 10.0
_SIDE_PADDING = 14.0
_BAR_TOP = 24.0
_BAR_HEIGHT = 38.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def format_clock(seconds: float, precise: bool = False) -> str:
    """Format a timeline position as ``M:SS`` or ``M:SS.t``."""
    tenths_total = int(round(max(0.0, float(seconds or 0.0)) * 10))
    hours, rem = divmod(tenths_total, 36_000)
    minutes, rem = divmod(rem, 600)
    secs, tenths = divmod(rem, 10)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    if precise:
        return f"{minutes}:{secs:02d}.{tenths}"
    return f"{minutes}:{secs:02d}"


class TimelineWidget(QWidget):
    """A compact timeline with draggable in/out handles and a playhead.

    The widget owns no media state: it only converts mouse input into
    ``seekRequested`` / ``rangeChanged`` signals. The parent stays responsible
    for the player and the spin boxes.
    """

    seekRequested = Signal(float)
    rangeChanged = Signal(float, float)
    rangeEditFinished = Signal(float, float)

    MIN_DURATION = 0.5

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._duration = 0.0
        self._start = 0.0
        self._end = 0.0
        self._position = 0.0
        self._drag_mode: str | None = None
        self._drag_origin = 0.0
        self._drag_start = 0.0
        self._drag_end = 0.0
        self._drag_moved = False
        self.setMinimumHeight(92)
        self.setMaximumHeight(104)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setAccessibleName("Таймлайн клипа")
        self.setToolTip(
            "Перетащите края, чтобы изменить границы клипа. "
            "Клик по шкале перемещает предпросмотр."
        )

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    @property
    def duration(self) -> float:
        return self._duration

    @property
    def start(self) -> float:
        return self._start

    @property
    def end(self) -> float:
        return self._end

    @property
    def position(self) -> float:
        return self._position

    def set_duration(self, seconds: float) -> None:
        seconds = max(0.0, float(seconds or 0.0))
        self._duration = seconds
        self._start = _clamp(self._start, 0.0, max(0.0, seconds - self.MIN_DURATION))
        self._end = _clamp(
            self._end, min(seconds, self._start + self.MIN_DURATION), seconds
        )
        self._position = _clamp(self._position, 0.0, seconds)
        self.update()

    def set_range(self, start: float, end: float) -> None:
        if self._duration <= 0:
            self._start = max(0.0, float(start or 0.0))
            self._end = max(self._start + self.MIN_DURATION, float(end or 0.0))
            self.update()
            return
        start = _clamp(float(start or 0.0), 0.0, self._duration)
        end = _clamp(float(end or 0.0), 0.0, self._duration)
        if end - start < self.MIN_DURATION:
            end = min(self._duration, start + self.MIN_DURATION)
            start = max(0.0, end - self.MIN_DURATION)
        self._start = start
        self._end = end
        self.update()

    def set_position(self, seconds: float) -> None:
        self._position = _clamp(float(seconds or 0.0), 0.0, self._duration)
        self.update()

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------
    def _bar_width(self) -> float:
        return max(1.0, self.width() - 2 * _SIDE_PADDING)

    def _x_for(self, seconds: float) -> float:
        if self._duration <= 0:
            return _SIDE_PADDING
        return _SIDE_PADDING + (seconds / self._duration) * self._bar_width()

    def _time_at(self, x: float) -> float:
        if self._duration <= 0:
            return 0.0
        ratio = (x - _SIDE_PADDING) / self._bar_width()
        return _clamp(ratio, 0.0, 1.0) * self._duration

    def _hit_test(self, x: float) -> str:
        start_x = self._x_for(self._start)
        end_x = self._x_for(self._end)
        if abs(x - start_x) <= _HANDLE_GRAB:
            return "start"
        if abs(x - end_x) <= _HANDLE_GRAB:
            return "end"
        if start_x + 4 < x < end_x - 4:
            return "move"
        return "seek"

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        bar = QRectF(
            _SIDE_PADDING,
            _BAR_TOP,
            self._bar_width(),
            _BAR_HEIGHT,
        )
        if self._duration <= 0:
            painter.setPen(QColor(theme.MUTED))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                "Таймлайн появится после загрузки видео",
            )
            return

        painter.setPen(QPen(QColor(theme.BORDER), 1))
        painter.setBrush(QColor(theme.SURFACE_2))
        painter.drawRoundedRect(bar, 8, 8)

        start_x = self._x_for(self._start)
        end_x = self._x_for(self._end)

        # Selected region, clipped to the rounded bar.
        painter.save()
        clip_path = QPainterPath()
        clip_path.addRoundedRect(bar, 8, 8)
        painter.setClipPath(clip_path)
        gradient = QLinearGradient(0, bar.top(), 0, bar.bottom())
        gradient.setColorAt(0.0, QColor(theme.ACCENT).lighter(112))
        gradient.setColorAt(1.0, QColor(theme.ACCENT_DARK))
        painter.setPen(Qt.NoPen)
        painter.setBrush(gradient)
        painter.drawRect(
            QRectF(start_x, bar.top(), max(2.0, end_x - start_x), bar.height())
        )
        painter.restore()

        self._paint_ticks(painter, bar)

        # Handles.
        handle_pen = QPen(QColor(theme.TEXT), 2)
        handle_pen.setCapStyle(Qt.RoundCap)
        painter.setPen(handle_pen)
        painter.setBrush(QColor(theme.TEXT))
        for x in (start_x, end_x):
            painter.drawLine(
                QPointF(x, bar.top() - 2), QPointF(x, bar.bottom() + 2)
            )
            painter.drawRoundedRect(
                QRectF(x - 2.5, bar.center().y() - 11, 5, 22), 2.5, 2.5
            )

        # Duration inside the selection.
        selection_width = end_x - start_x
        if selection_width >= 64:
            font = QFont(self.font())
            font.setPointSizeF(max(8.0, self.font().pointSizeF()))
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(
                QRectF(start_x, bar.top(), selection_width, bar.height()),
                Qt.AlignCenter,
                f"{self._end - self._start:.1f} "
                f"{'s' if is_english() else 'с'}",
            )

        # Boundary labels.
        label_font = QFont(self.font())
        label_font.setPointSizeF(max(7.5, self.font().pointSizeF() - 1.0))
        painter.setFont(label_font)
        metrics = QFontMetrics(label_font)
        painter.setPen(QColor(theme.ACCENT_LIGHT))
        start_label = format_clock(self._start, precise=True)
        end_label = format_clock(self._end, precise=True)
        left = int(_clamp(start_x - 2, 0, max(0, self.width() - 60)))
        painter.drawText(left, 14, start_label)
        right = int(_clamp(end_x - metrics.horizontalAdvance(end_label) + 2, 0, self.width()))
        painter.drawText(right, 14, end_label)

        # Playhead.
        if 0 <= self._position <= self._duration:
            x = self._x_for(self._position)
            pen = QPen(QColor("#FFFFFF"), 2)
            pen.setCapStyle(Qt.RoundCap)
            painter.setPen(pen)
            painter.drawLine(
                QPointF(x, bar.top() - 6), QPointF(x, bar.bottom() + 4)
            )
            triangle = QPolygonF(
                [
                    QPointF(x - 5, bar.top() - 10),
                    QPointF(x + 5, bar.top() - 10),
                    QPointF(x, bar.top() - 3),
                ]
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor("#FFFFFF"))
            painter.drawPolygon(triangle)

    def _paint_ticks(self, painter: QPainter, bar: QRectF) -> None:
        step = self._tick_step()
        if step <= 0:
            return
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, self.font().pointSizeF() - 1.5))
        painter.setFont(font)
        painter.setPen(QPen(QColor(theme.BORDER), 1))
        metrics = QFontMetrics(font)
        tick = 0.0
        while tick <= self._duration + 1e-6:
            x = self._x_for(tick)
            painter.drawLine(
                QPointF(x, bar.bottom() + 5), QPointF(x, bar.bottom() + 10)
            )
            label = format_clock(tick)
            width = metrics.horizontalAdvance(label)
            painter.setPen(QColor(theme.MUTED_DARK))
            painter.drawText(
                QRectF(x - width / 2, bar.bottom() + 12, width + 4, 14),
                Qt.AlignCenter,
                label,
            )
            painter.setPen(QPen(QColor(theme.BORDER), 1))
            tick += step

    def _tick_step(self) -> float:
        if self._duration <= 0:
            return 0.0
        candidates = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600)
        minimum_pixels = 54.0
        for step in candidates:
            if step / self._duration * self._bar_width() >= minimum_pixels:
                return float(step)
        return float(candidates[-1])

    # ------------------------------------------------------------------
    # Mouse / keyboard
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.LeftButton or self._duration <= 0:
            return super().mousePressEvent(event)
        self.setFocus()
        x = event.position().x()
        mode = self._hit_test(x)
        self._drag_mode = mode
        self._drag_moved = False
        self._drag_origin = self._time_at(x)
        self._drag_start = self._start
        self._drag_end = self._end
        if mode == "seek":
            self._seek(self._drag_origin)
        elif mode == "start":
            self._seek(self._start)
        elif mode == "end":
            self._seek(self._end)
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        x = event.position().x()
        if self._drag_mode is None:
            mode = self._hit_test(x)
            if mode in ("start", "end"):
                self.setCursor(Qt.SizeHorCursor)
            elif mode == "move":
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.setCursor(Qt.PointingHandCursor)
            return super().mouseMoveEvent(event)

        seconds = self._time_at(x)
        if abs(seconds - self._drag_origin) > 0.01:
            self._drag_moved = True
        if self._drag_mode == "start":
            start = _clamp(
                seconds, 0.0, self._end - self.MIN_DURATION
            )
            self.set_range(start, self._end)
            self.rangeChanged.emit(self._start, self._end)
            self._seek(self._start)
        elif self._drag_mode == "end":
            end = _clamp(
                seconds, self._start + self.MIN_DURATION, self._duration
            )
            self.set_range(self._start, end)
            self.rangeChanged.emit(self._start, self._end)
            self._seek(self._end)
        elif self._drag_mode == "move":
            length = self._drag_end - self._drag_start
            delta = seconds - self._drag_origin
            start = _clamp(
                self._drag_start + delta, 0.0, max(0.0, self._duration - length)
            )
            self.set_range(start, start + length)
            self.rangeChanged.emit(self._start, self._end)
            if self._drag_moved:
                self.setCursor(Qt.ClosedHandCursor)
                self._seek(self._position)
        elif self._drag_mode == "seek":
            self._seek(seconds)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.LeftButton:
            return super().mouseReleaseEvent(event)
        if self._drag_mode == "move" and not self._drag_moved:
            self._seek(self._time_at(event.position().x()))
        if self._drag_mode is not None:
            self.rangeEditFinished.emit(self._start, self._end)
        self._drag_mode = None
        self.setCursor(Qt.PointingHandCursor)
        event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        step = 5.0 if event.modifiers() & Qt.ShiftModifier else 1.0
        if event.key() == Qt.Key_Left:
            self._seek(self._position - step)
            event.accept()
            return
        if event.key() == Qt.Key_Right:
            self._seek(self._position + step)
            event.accept()
            return
        if event.key() == Qt.Key_Home:
            self._seek(self._start)
            event.accept()
            return
        if event.key() == Qt.Key_End:
            self._seek(self._end)
            event.accept()
            return
        super().keyPressEvent(event)

    def _seek(self, seconds: float) -> None:
        self.set_position(seconds)
        self.seekRequested.emit(self._position)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(640, 92)
