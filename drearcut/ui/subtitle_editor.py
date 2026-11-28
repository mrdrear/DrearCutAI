"""Clip subtitle editor with SRT/ASS import and export."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.models import clamp
from ..core.subtitle_track import (
    format_time_text,
    load_cues,
    parse_time_text,
    shift_cues,
    write_cues,
)
from ..core.subtitles import SubtitleCue
from . import theme

_EDIT_FLAGS = (
    Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable  # type: ignore[operator]
)
_READ_FLAGS = Qt.ItemIsEnabled | Qt.ItemIsSelectable  # type: ignore[operator]


class SubtitleEditorDialog(QDialog):
    """Edit the clip-relative cue list in a compact table.

    The dialog does not write files itself except through the explicit
    "Экспорт…" action: the clip editor applies the returned cues to the clip
    track so cancelling the clip editor leaves no partial state behind.
    """

    def __init__(
        self,
        cues: Sequence[SubtitleCue] | None,
        duration: float,
        *,
        auto_cues: Sequence[SubtitleCue] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.duration = max(0.5, float(duration or 0.5))
        self.auto_cues = list(auto_cues) if auto_cues is not None else None
        self._cues: list[SubtitleCue] = []
        self._dirty = False
        self._updating = False

        self.setWindowTitle("Редактор субтитров")
        self.setModal(True)
        self.resize(840, 640)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(12)

        title = QLabel("Субтитры клипа")
        title.setObjectName("pageTitle")
        outer.addWidget(title)
        subtitle = QLabel(
            "Время считается от начала клипа. Изменения сохранятся вместе "
            "с клипом и будут использованы при экспорте видео и SRT."
        )
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        outer.addWidget(subtitle)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(7)
        self.add_button = self._tool_button("Добавить", self._add_cue)
        toolbar.addWidget(self.add_button)
        self.delete_button = self._tool_button("Удалить", self._delete_selected)
        toolbar.addWidget(self.delete_button)
        self.merge_button = self._tool_button("Объединить", self._merge_selected)
        self.merge_button.setToolTip("Объединить две или несколько выбранных реплик")
        toolbar.addWidget(self.merge_button)
        self.split_button = self._tool_button("Разделить", self._split_selected)
        self.split_button.setToolTip("Разделить выбранную реплику по словам")
        toolbar.addWidget(self.split_button)
        toolbar.addStretch(1)
        self.import_button = self._tool_button("Импорт…", self._import_file)
        self.import_button.setToolTip("Загрузить SRT или ASS и заменить текущий список")
        toolbar.addWidget(self.import_button)
        self.export_button = self._tool_button("Экспорт…", self._export_file)
        self.export_button.setToolTip("Сохранить текущий список как SRT или ASS")
        toolbar.addWidget(self.export_button)
        outer.addLayout(toolbar)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["#", "Начало", "Конец", "Текст"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(
            QAbstractItemView.DoubleClicked
            | QAbstractItemView.EditKeyPressed
            | QAbstractItemView.SelectedClicked
        )
        self.table.setAlternatingRowColors(False)
        self.table.setShowGrid(False)
        self.table.setWordWrap(True)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        header.setSectionResizeMode(1, QHeaderView.Fixed)
        header.setSectionResizeMode(2, QHeaderView.Fixed)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setColumnWidth(0, 42)
        self.table.setColumnWidth(1, 96)
        self.table.setColumnWidth(2, 96)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setStyleSheet(
            """
            QTableWidget {
                background: #120D1E;
                border: 1px solid #2B2140;
                border-radius: 10px;
                gridline-color: #241A38;
            }
            QTableWidget::item { padding: 4px 6px; }
            QTableWidget::item:selected { background: #2E2049; color: #FFFFFF; }
            """
        )
        self.table.itemChanged.connect(self._item_changed)
        outer.addWidget(self.table, 1)

        shift_row = QHBoxLayout()
        shift_row.setSpacing(7)
        shift_label = QLabel("Сдвинуть все реплики")
        shift_label.setObjectName("muted")
        shift_row.addWidget(shift_label)
        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-30.0, 30.0)
        self.offset_spin.setDecimals(1)
        self.offset_spin.setSingleStep(0.1)
        self.offset_spin.setValue(0.0)
        self.offset_spin.setSuffix(" с")
        shift_row.addWidget(self.offset_spin)
        shift_button = self._tool_button("Применить", self._shift_all)
        shift_row.addWidget(shift_button)
        shift_row.addStretch(1)
        self.reset_button = self._tool_button("Из анализа", self._reset_from_analysis)
        self.reset_button.setToolTip("Снова собрать субтитры из транскрипта проекта")
        if self.auto_cues is None:
            self.reset_button.setEnabled(False)
            self.reset_button.setToolTip("В проекте нет транскрипта")
        shift_row.addWidget(self.reset_button)
        self.clear_button = self._tool_button("Очистить", self._clear)
        self.clear_button.setToolTip("Убрать все реплики и отключить субтитры клипа")
        shift_row.addWidget(self.clear_button)
        outer.addLayout(shift_row)

        self.info_label = QLabel("")
        self.info_label.setObjectName("tinyMuted")
        self.info_label.setWordWrap(True)
        outer.addWidget(self.info_label)

        self.status_label = QLabel("")
        self.status_label.setObjectName("tinyMuted")
        self.status_label.setWordWrap(True)
        outer.addWidget(self.status_label)

        footer = QHBoxLayout()
        footer.addStretch(1)
        cancel = QPushButton("Отмена")
        cancel.setCursor(Qt.PointingHandCursor)
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        save = QPushButton("Сохранить субтитры")
        save.setProperty("variant", "primary")
        save.setCursor(Qt.PointingHandCursor)
        save.clicked.connect(self.accept)
        footer.addWidget(save)
        outer.addLayout(footer)

        self._fill(cues or [], mark_dirty=False)
        self._update_info()

    @staticmethod
    def _tool_button(label: str, slot) -> QPushButton:
        button = QPushButton(label)
        button.setCursor(Qt.PointingHandCursor)
        button.clicked.connect(slot)
        return button

    # ------------------------------------------------------------------
    # Table helpers
    # ------------------------------------------------------------------
    def _fill(self, cues: Sequence[SubtitleCue], *, mark_dirty: bool = True) -> None:
        self._updating = True
        try:
            self.table.setRowCount(0)
            for cue in sorted(cues, key=lambda item: (item.start, item.end)):
                self._append_row(cue)
        finally:
            self._updating = False
        if mark_dirty:
            self._dirty = True
        self._renumber()
        self._update_info()

    def _append_row(self, cue: SubtitleCue) -> int:
        row = self.table.rowCount()
        self.table.insertRow(row)
        number = QTableWidgetItem(str(row + 1))
        number.setFlags(_READ_FLAGS)
        number.setTextAlignment(Qt.AlignCenter)
        self.table.setItem(row, 0, number)

        start = QTableWidgetItem(format_time_text(cue.start))
        start.setFlags(_EDIT_FLAGS)
        start.setTextAlignment(Qt.AlignCenter)
        start.setToolTip("Формат: минуты:секунды.сотые, например 0:05.25")
        self.table.setItem(row, 1, start)

        end = QTableWidgetItem(format_time_text(cue.end))
        end.setFlags(_EDIT_FLAGS)
        end.setTextAlignment(Qt.AlignCenter)
        end.setToolTip("Формат: минуты:секунды.сотые, например 0:07.80")
        self.table.setItem(row, 2, end)

        text = QTableWidgetItem(str(cue.text or "").replace("\n", " "))
        text.setFlags(_EDIT_FLAGS)
        text.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.setItem(row, 3, text)
        return row

    def _renumber(self) -> None:
        self._updating = True
        try:
            for row in range(self.table.rowCount()):
                item = self.table.item(row, 0)
                if item is not None:
                    item.setText(str(row + 1))
        finally:
            self._updating = False

    def _update_info(self) -> None:
        self.info_label.setText(
            f"Реплик: {self.table.rowCount()} · длительность клипа "
            f"{format_time_text(self.duration)}. Пустые реплики не попадут "
            "в видео."
        )

    def _item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating:
            return
        if item.column() in (1, 2):
            try:
                parse_time_text(item.text())
            except ValueError:
                colour = QColor(theme.DANGER)
            else:
                colour = QColor(theme.TEXT_SOFT)
            self._updating = True
            try:
                item.setForeground(QBrush(colour))
            finally:
                self._updating = False
        self._dirty = True
        self._update_info()

    def _selected_rows(self) -> list[int]:
        return sorted({index.row() for index in self.table.selectedIndexes()})

    def _row_cue(self, row: int) -> tuple[float, float, str] | None:
        start_item = self.table.item(row, 1)
        end_item = self.table.item(row, 2)
        text_item = self.table.item(row, 3)
        if start_item is None or end_item is None or text_item is None:
            return None
        try:
            start = parse_time_text(start_item.text())
            end = parse_time_text(end_item.text())
        except ValueError:
            return None
        return start, end, text_item.text().strip()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _add_cue(self) -> None:
        last_end = 0.0
        for row in range(self.table.rowCount()):
            parsed = self._row_cue(row)
            if parsed:
                last_end = max(last_end, parsed[1])
        start = min(max(0.0, last_end + 0.2), max(0.0, self.duration - 1.0))
        end = min(self.duration, start + 1.5)
        if end - start < 0.4:
            start = max(0.0, self.duration - 1.0)
            end = self.duration
        row = self._append_row(
            SubtitleCue(start=start, end=end, text="Новая реплика")
        )
        self._renumber()
        self._update_info()
        self._dirty = True
        self.table.setCurrentCell(row, 3)
        item = self.table.item(row, 3)
        if item is not None:
            self.table.editItem(item)

    def _delete_selected(self) -> None:
        rows = self._selected_rows()
        if not rows:
            QMessageBox.information(
                self, "Выберите реплики", "Отметьте строки, которые нужно удалить."
            )
            return
        for row in reversed(rows):
            self.table.removeRow(row)
        self._renumber()
        self._update_info()
        self._dirty = True

    def _merge_selected(self) -> None:
        rows = self._selected_rows()
        if len(rows) < 2:
            QMessageBox.information(
                self,
                "Нужно две реплики",
                "Выделите две или несколько строк, чтобы объединить их.",
            )
            return
        parsed = [(row, self._row_cue(row)) for row in rows]
        if any(value is None for _, value in parsed):
            QMessageBox.warning(
                self,
                "Проверьте время",
                "В выбранных строках есть некорректное время.",
            )
            return
        cues = [value for _, value in parsed if value is not None]
        start = min(cue[0] for cue in cues)
        end = max(cue[1] for cue in cues)
        text = " ".join(cue[2] for cue in cues if cue[2]).strip()
        first_row = min(rows)
        for row in reversed(rows):
            self.table.removeRow(row)
        self.table.insertRow(first_row)
        self._insert_cue_at(
            first_row, SubtitleCue(start=start, end=end, text=text)
        )
        self._renumber()
        self._update_info()
        self._dirty = True

    def _split_selected(self) -> None:
        rows = self._selected_rows()
        if len(rows) != 1:
            QMessageBox.information(
                self,
                "Выберите одну реплику",
                "Для разделения выделите ровно одну строку.",
            )
            return
        row = rows[0]
        parsed = self._row_cue(row)
        if parsed is None:
            QMessageBox.warning(
                self, "Проверьте время", "Время в выбранной строке некорректно."
            )
            return
        start, end, text = parsed
        words = text.split()
        if len(words) < 2 or end - start < 0.2:
            QMessageBox.information(
                self,
                "Нечего делить",
                "Для разделения нужна реплика минимум из двух слов.",
            )
            return
        split_at = len(words) // 2
        left_text = " ".join(words[:split_at])
        right_text = " ".join(words[split_at:])
        ratio = len(left_text) / max(1, len(left_text) + len(right_text))
        middle = start + (end - start) * ratio
        middle = max(start + 0.05, min(end - 0.05, middle))
        self.table.removeRow(row)
        self.table.insertRow(row)
        self._insert_cue_at(
            row, SubtitleCue(start=start, end=middle, text=left_text)
        )
        self.table.insertRow(row + 1)
        self._insert_cue_at(
            row + 1, SubtitleCue(start=middle, end=end, text=right_text)
        )
        self._renumber()
        self._update_info()
        self._dirty = True

    def _insert_cue_at(self, row: int, cue: SubtitleCue) -> None:
        number = QTableWidgetItem(str(row + 1))
        number.setFlags(_READ_FLAGS)
        number.setTextAlignment(Qt.AlignCenter)
        self.table.setItem(row, 0, number)

        start = QTableWidgetItem(format_time_text(cue.start))
        start.setFlags(_EDIT_FLAGS)
        start.setTextAlignment(Qt.AlignCenter)
        self.table.setItem(row, 1, start)

        end = QTableWidgetItem(format_time_text(cue.end))
        end.setFlags(_EDIT_FLAGS)
        end.setTextAlignment(Qt.AlignCenter)
        self.table.setItem(row, 2, end)

        text = QTableWidgetItem(str(cue.text or "").replace("\n", " "))
        text.setFlags(_EDIT_FLAGS)
        text.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.setItem(row, 3, text)

    def _shift_all(self) -> None:
        delta = float(self.offset_spin.value())
        if abs(delta) < 0.001:
            return
        cues = self._collect_cues()
        if cues is None:
            return
        shifted = shift_cues(cues, delta, self.duration)
        self._fill(shifted)
        self.status_label.setText(f"Все реплики сдвинуты на {delta:+.1f} с.")
        self.offset_spin.setValue(0.0)

    def _reset_from_analysis(self) -> None:
        if not self.auto_cues:
            QMessageBox.information(
                self,
                "Нет транскрипта",
                "В проекте нет распознанной речи, поэтому автоматические "
                "субтитры недоступны.",
            )
            return
        if self.table.rowCount() and not self._confirm_replace():
            return
        self._fill(self.auto_cues)
        self.status_label.setText("Субтитры собраны из транскрипта проекта.")
        self._update_info()

    def _clear(self) -> None:
        if self.table.rowCount():
            answer = QMessageBox.question(
                self,
                "Очистить субтитры?",
                "Все реплики будут удалены, а субтитры этого клипа отключены.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        self._fill([])
        self.status_label.setText("Субтитры клипа будут отключены.")
        self._update_info()

    def _confirm_replace(self) -> bool:
        answer = QMessageBox.question(
            self,
            "Заменить субтитры?",
            "Текущий список будет заменён. Несохранённые правки пропадут.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def _import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Импорт субтитров",
            "",
            "Субтитры (*.srt *.ass *.ssa);;Все файлы (*)",
        )
        if not path:
            return
        try:
            cues = load_cues(path)
        except Exception as exc:
            QMessageBox.warning(
                self, "Не удалось прочитать файл", str(exc)
            )
            return
        if not cues:
            QMessageBox.information(
                self,
                "Файл пуст",
                "В выбранном файле не найдено ни одной реплики.",
            )
            return
        if self.table.rowCount() and not self._confirm_replace():
            return
        self._fill(shift_cues(cues, 0.0, self.duration))
        self.status_label.setText(
            f"Импортировано реплик: {self.table.rowCount()} · {Path(path).name}"
        )
        self._update_info()

    def _export_file(self) -> None:
        cues = self._collect_cues()
        if cues is None:
            return
        if not cues:
            QMessageBox.information(
                self, "Нет субтитров", "Добавьте хотя бы одну реплику."
            )
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Экспорт субтитров",
            "clip_subtitles.srt",
            "SRT (*.srt);;ASS (*.ass)",
        )
        if not path:
            return
        target = Path(path)
        if not target.suffix:
            target = target.with_suffix(".ass" if "ASS" in selected_filter else ".srt")
        try:
            write_cues(cues, target)
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось сохранить файл", str(exc))
            return
        self.status_label.setText(f"Сохранено: {target}")

    def _collect_cues(self) -> list[SubtitleCue] | None:
        cues: list[SubtitleCue] = []
        errors: list[str] = []
        for row in range(self.table.rowCount()):
            parsed = self._row_cue(row)
            if parsed is None:
                errors.append(f"Строка {row + 1}: проверьте формат времени.")
                continue
            start, end, text = parsed
            if not text:
                errors.append(f"Строка {row + 1}: добавьте текст реплики.")
                continue
            if end <= start:
                errors.append(
                    f"Строка {row + 1}: конец должен быть позже начала."
                )
                continue
            if start >= self.duration - 0.01:
                errors.append(
                    f"Строка {row + 1}: начало выходит за конец клипа."
                )
                continue
            start = clamp(start, 0.0, self.duration)
            end = clamp(end, 0.0, self.duration)
            if end - start < 0.05:
                errors.append(f"Строка {row + 1}: реплика слишком короткая.")
                continue
            cues.append(SubtitleCue(start=start, end=end, text=text))
        if errors:
            QMessageBox.warning(
                self,
                "Проверьте субтитры",
                "\n".join(errors[:8])
                + ("\n…" if len(errors) > 8 else ""),
            )
            return None
        return sorted(cues, key=lambda cue: (cue.start, cue.end))

    # ------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------
    def cues(self) -> list[SubtitleCue]:
        return list(self._cues)

    def accept(self) -> None:
        cues = self._collect_cues()
        if cues is None:
            return
        self._cues = cues
        self._dirty = False
        super().accept()

    def reject(self) -> None:
        if self._dirty:
            answer = QMessageBox.question(
                self,
                "Закрыть без сохранения?",
                "Изменения в редакторе субтитров будут потеряны.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        super().reject()
