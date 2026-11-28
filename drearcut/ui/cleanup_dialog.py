"""Dialog that previews and configures pause/filler cleanup for one clip."""

from __future__ import annotations

from typing import Any, Iterable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.cleanup import CleanupConfig, plan_clip_cleanup
from ..core.subtitle_track import format_time_text
from ..i18n import is_english


class CleanupDialog(QDialog):
    """Choose which pauses and filler words are cut during export."""

    def __init__(
        self,
        transcription: Any,
        audio_events: Iterable[Any],
        clip_start: float,
        clip_end: float,
        config: CleanupConfig | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.transcription = transcription
        self.audio_events = list(audio_events or [])
        self.clip_start = float(clip_start)
        self.clip_end = max(self.clip_start + 0.5, float(clip_end))
        self.result_config: CleanupConfig | None = None
        self._plan = None

        self.setWindowTitle("Чистка клипа")
        self.setModal(True)
        self.resize(640, 560)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(11)

        title = QLabel("Чистка от пауз и слов-паразитов")
        title.setObjectName("pageTitle")
        outer.addWidget(title)
        hint = QLabel(
            "При экспорте из клипа будут вырезаны долгие паузы и выбранные "
            "слова-паразиты. Исходное видео не изменяется, а субтитры и SRT "
            "пересчитываются под новую длительность."
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        outer.addWidget(hint)

        base = config or CleanupConfig()
        self.pauses_check = QCheckBox("Удалять паузы")
        self.pauses_check.setChecked(base.remove_silences)
        outer.addWidget(self.pauses_check)

        pause_row = QHBoxLayout()
        pause_row.setContentsMargins(24, 0, 0, 0)
        pause_row.setSpacing(8)
        pause_label = QLabel("Минимальная пауза")
        pause_label.setObjectName("muted")
        pause_row.addWidget(pause_label)
        self.min_silence_spin = QDoubleSpinBox()
        self.min_silence_spin.setRange(0.3, 5.0)
        self.min_silence_spin.setDecimals(1)
        self.min_silence_spin.setSingleStep(0.1)
        self.min_silence_spin.setSuffix(" с")
        self.min_silence_spin.setValue(float(base.min_silence))
        pause_row.addWidget(self.min_silence_spin)
        pause_row.addStretch(1)
        outer.addLayout(pause_row)

        self.fillers_check = QCheckBox("Удалять слова-паразиты")
        self.fillers_check.setChecked(base.remove_fillers)
        outer.addWidget(self.fillers_check)
        filler_hint = QLabel(
            "Пилотный словарь: ээ, эм, ну, вот, типа, короче, значит, как бы "
            "и похожие. Перед экспортом проверьте список ниже."
        )
        filler_hint.setObjectName("tinyMuted")
        filler_hint.setWordWrap(True)
        filler_hint.setContentsMargins(24, 0, 0, 0)
        outer.addWidget(filler_hint)

        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        outer.addWidget(self.summary_label)
        self.estimate_label = QLabel("")
        self.estimate_label.setObjectName("tinyMuted")
        self.estimate_label.setWordWrap(True)
        outer.addWidget(self.estimate_label)

        list_label = QLabel("Что будет удалено")
        list_label.setObjectName("muted")
        outer.addWidget(list_label)
        self.details = QListWidget()
        self.details.setSelectionMode(QAbstractItemView.NoSelection)
        self.details.setFocusPolicy(Qt.NoFocus)
        self.details.setStyleSheet(
            """
            QListWidget {
                background: #120D1E;
                border: 1px solid #2B2140;
                border-radius: 10px;
                padding: 4px;
            }
            QListWidget::item { padding: 4px 6px; }
            """
        )
        outer.addWidget(self.details, 1)

        footer = QHBoxLayout()
        self.disable_button = QPushButton("Отключить чистку")
        self.disable_button.setCursor(Qt.PointingHandCursor)
        self.disable_button.clicked.connect(self._disable)
        footer.addWidget(self.disable_button)
        footer.addStretch(1)
        cancel = QPushButton("Отмена")
        cancel.setCursor(Qt.PointingHandCursor)
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        self.apply_button = QPushButton("Применить чистку")
        self.apply_button.setProperty("variant", "primary")
        self.apply_button.setCursor(Qt.PointingHandCursor)
        self.apply_button.clicked.connect(self._apply)
        footer.addWidget(self.apply_button)
        outer.addLayout(footer)

        self.pauses_check.toggled.connect(self._update_preview)
        self.fillers_check.toggled.connect(self._update_preview)
        self.min_silence_spin.valueChanged.connect(self._update_preview)
        self._update_preview()

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def _current_config(self) -> CleanupConfig | None:
        remove_silences = self.pauses_check.isChecked()
        remove_fillers = self.fillers_check.isChecked()
        if not remove_silences and not remove_fillers:
            return None
        return CleanupConfig(
            remove_silences=remove_silences,
            remove_fillers=remove_fillers,
            min_silence=float(self.min_silence_spin.value()),
        )

    def _update_preview(self) -> None:
        config = self._current_config()
        self.min_silence_spin.setEnabled(self.pauses_check.isChecked())
        if config is None:
            self._plan = None
            self.details.clear()
            self.details.addItem("Чистка отключена: клип экспортируется целиком.")
            self.summary_label.setText("Изменений не будет.")
            self.estimate_label.setText("")
            self.apply_button.setEnabled(False)
            return

        try:
            plan = plan_clip_cleanup(
                self.transcription,
                self.audio_events,
                self.clip_start,
                self.clip_end,
                config,
            )
        except Exception:
            plan = None
        self._plan = plan
        self.details.clear()
        if plan is None:
            self.summary_label.setText("Нет данных анализа для чистки.")
            self.estimate_label.setText("")
            self.apply_button.setEnabled(False)
            return

        if not plan.has_cuts:
            self.details.addItem(
                "Паузы и слова-паразиты не найдены — клип останется без изменений."
            )
            self.summary_label.setText(
                "Нечего удалять. Уменьшите минимальную паузу или отключите чистку."
            )
            self.estimate_label.setText("")
            self.apply_button.setEnabled(False)
            return

        if is_english():
            self.summary_label.setText(
                f"{plan.removed_seconds:.1f} s will be removed · "
                f"{plan.effective_duration:.1f} s will remain out of "
                f"{plan.duration:.1f} s"
            )
        else:
            self.summary_label.setText(
                f"Будет удалено {plan.removed_seconds:.1f} с · останется "
                f"{plan.effective_duration:.1f} с из {plan.duration:.1f} с"
            )
        parts = []
        if plan.pause_count:
            parts.append(
                f"Pauses: {plan.pause_count}"
                if is_english()
                else f"пауз: {plan.pause_count}"
            )
        if plan.filler_count:
            parts.append(
                f"Filler words: {plan.filler_count}"
                if is_english()
                else f"слов-паразитов: {plan.filler_count}"
            )
        if plan.filler_labels:
            prefix = "Words: " if is_english() else "слова: "
            parts.append(prefix + ", ".join(plan.filler_labels[:8]))
        suffix = (
            " · Estimate is approximate: check the exported file."
            if is_english()
            else " · Оценка приблизительная: проверьте готовый файл."
        )
        self.estimate_label.setText(" · ".join(parts) + suffix)
        for span in plan.spans[:40]:
            span_time = (
                f"{format_time_text(span.start)}–{format_time_text(span.end)}"
            )
            if span.kind == "filler":
                label = span.label or (
                    "filler word" if is_english() else "слово-паразит"
                )
                self.details.addItem(
                    f'"{label}" · {span_time} · {span.duration:.2f} s'
                    if is_english()
                    else f"«{label}» · {span_time} · {span.duration:.2f} с"
                )
            else:
                self.details.addItem(
                    f"Pause · {span_time} · {span.duration:.2f} s"
                    if is_english()
                    else f"Пауза · {span_time} · {span.duration:.2f} с"
                )
        if len(plan.spans) > 40:
            extra = len(plan.spans) - 40
            self.details.addItem(
                f"…and {extra} more" if is_english() else f"…и ещё {extra}"
            )
        self.apply_button.setEnabled(True)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _disable(self) -> None:
        self.result_config = None
        super().accept()

    def _apply(self) -> None:
        config = self._current_config()
        if config is None or self._plan is None or not self._plan.has_cuts:
            return
        self.result_config = config
        super().accept()
