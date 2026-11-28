"""Runtime translation of the Russian interface strings into English.

DrearCut AI is written with Russian source strings so the default experience
stays unchanged.  When English is selected, :func:`tr` maps those strings to
English at display time.  Exact matches are used first, then templates that
were generated from f-strings (``Найдено [[0]] окон`` -> ``Found [[0]]
windows``).  Dynamic values are translated recursively, which keeps composed
text such as ``5 клипов`` natural in English.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

LANGUAGES: dict[str, str] = {"ru": "Русский", "en": "English"}
DEFAULT_LANGUAGE = "ru"

_language = DEFAULT_LANGUAGE
_exact: dict[str, str] = {}
_templates: list[tuple[str, re.Pattern[str], str]] = []
_phrase_map: dict[str, str] = {}
_phrase_regex: re.Pattern[str] | None = None
_cache: dict[str, str] = {}
_catalog_loaded = False
_qt_installed = False

_TOKEN_RE = re.compile(r"\[\[(\d+)\]\]")
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_UNIT_RE = re.compile(r"(?<=\d)\s*(Б|КБ|МБ|ГБ|ТБ|ПБ)(?![0-9A-Za-zА-Яа-яЁё_])")
_SECONDS_RE = re.compile(r"(?<=\d)\s*с(?=\s*(?:$|[.,;:!?)\]·\n]))")
_UNITS = {
    "Б": "B",
    "КБ": "KB",
    "МБ": "MB",
    "ГБ": "GB",
    "ТБ": "TB",
    "ПБ": "PB",
}


def has_cyrillic(text: Any) -> bool:
    return isinstance(text, str) and bool(_CYRILLIC_RE.search(text))


def language() -> str:
    return _language


def is_english() -> bool:
    return _language == "en"


def normalize_language(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text.startswith("en"):
        return "en"
    return "ru"


def configure(value: Any = None) -> str:
    """Select the interface language.  English reuses the loaded catalog."""
    global _language
    _language = normalize_language(value)
    if _language == "en":
        _load_catalog()
    return _language


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------
def _catalog_path() -> Path:
    return Path(__file__).with_name("locales") / "en.json"


def _template_regex(template: str) -> re.Pattern[str] | None:
    """Compile ``Текст [[0]] ещё`` into an anchored regular expression."""
    parts: list[str] = []
    position = 0
    tokens = 0
    for match in _TOKEN_RE.finditer(template):
        parts.append(re.escape(template[position : match.start()]))
        tokens += 1
        is_last = _TOKEN_RE.search(template, match.end()) is None
        parts.append(r"(.+)" if is_last else r"(.+?)")
        position = match.end()
    parts.append(re.escape(template[position:]))
    if not tokens:
        return None
    # Ignore templates that are only placeholders.
    literal = _TOKEN_RE.sub("", template)
    if not literal.strip():
        return None
    try:
        return re.compile("".join(parts), re.DOTALL)
    except re.error:
        return None


def _load_catalog() -> None:
    global _catalog_loaded, _exact, _templates, _phrase_map, _phrase_regex
    if _catalog_loaded:
        return
    _catalog_loaded = True
    path = _catalog_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        log.warning("English UI catalog is unavailable: %s", path, exc_info=True)
        return
    exact = raw.get("exact") or {}
    if isinstance(exact, dict):
        _exact = {
            str(source): str(target)
            for source, target in exact.items()
            if source and target
        }
    templates: list[tuple[str, re.Pattern[str], str]] = []
    for entry in raw.get("patterns") or []:
        try:
            source, target = entry
        except (TypeError, ValueError):
            continue
        source = str(source)
        target = str(target)
        if not source or not target or source == target:
            continue
        if _TOKEN_RE.findall(source) != _TOKEN_RE.findall(target):
            continue
        regex = _template_regex(source)
        if regex is not None:
            templates.append((source, regex, target))
    # More specific templates win over short generic ones.
    templates.sort(key=lambda item: len(item[0]), reverse=True)
    _templates = templates

    phrases = [
        (source, target)
        for source, target in _exact.items()
        if len(source) >= 3 and has_cyrillic(source) and "[[" not in source
    ]
    for source, target in list(phrases):
        stripped = source.strip()
        if stripped != source and len(stripped) >= 3 and stripped not in _exact:
            phrases.append((stripped, target.strip()))
        if stripped.endswith("."):
            short = stripped[:-1].rstrip()
            short_target = target.strip()
            if short_target.endswith("."):
                short_target = short_target[:-1].rstrip()
            if len(short) >= 3 and short not in _exact:
                phrases.append((short, short_target))
    phrases.sort(key=lambda item: len(item[0]), reverse=True)
    _phrase_map = dict(phrases)
    if phrases:
        alternatives = "|".join(re.escape(source) for source, _ in phrases)
        try:
            _phrase_regex = re.compile(
                rf"(?<![0-9A-Za-zА-Яа-яЁё_])(?:{alternatives})"
                rf"(?![0-9A-Za-zА-Яа-яЁё_])"
            )
        except re.error:
            _phrase_regex = None
    else:
        _phrase_regex = None
    _cache.clear()


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------
def tr(text: Any) -> Any:
    """Return the English display variant of *text* (identity in Russian)."""
    if not isinstance(text, str) or not text or _language != "en":
        return text
    if not has_cyrillic(text):
        return text
    cached = _cache.get(text)
    if cached is not None:
        return cached
    _load_catalog()
    result = _translate(text)
    if len(_cache) < 8000:
        _cache[text] = result
    return result


def _translate(text: str) -> str:
    exact = _exact.get(text)
    if exact is not None:
        return exact
    for _source, regex, target in _templates:
        match = regex.fullmatch(text)
        if match is None:
            continue
        groups = [tr(value) for value in match.groups()]
        try:
            return _TOKEN_RE.sub(
                lambda token: str(groups[int(token.group(1))])
                if int(token.group(1)) < len(groups)
                else token.group(0),
                target,
            )
        except (IndexError, ValueError):
            continue
    if _phrase_regex is not None:
        fixed = _fix_units(text)
        replaced = _phrase_regex.sub(
            lambda match: _phrase_map.get(match.group(0), match.group(0)),
            fixed,
        )
        if replaced != text:
            return replaced
    else:
        fixed = _fix_units(text)
        if fixed != text:
            return fixed
    return text


def _fix_units(text: str) -> str:
    text = _UNIT_RE.sub(
        lambda match: " " + _UNITS.get(match.group(1), match.group(1)),
        text,
    )
    return _SECONDS_RE.sub(" s", text)


# ---------------------------------------------------------------------------
# Qt integration
# ---------------------------------------------------------------------------
def _patch(cls: type, name: str, *, first_string: int = 1, skip_object: str = "") -> None:
    original = getattr(cls, name)
    if getattr(original, "_drearcut_i18n", False):
        return

    def wrapper(*args, **kwargs):
        values = list(args)
        if skip_object and values:
            checker = getattr(values[0], "objectName", None)
            if callable(checker) and checker() == skip_object:
                return original(*values, **kwargs)
        if first_string < len(values) and isinstance(values[first_string], str):
            values[first_string] = tr(values[first_string])
        return original(*values, **kwargs)

    wrapper._drearcut_i18n = True  # type: ignore[attr-defined]
    setattr(cls, name, wrapper)


def _patch_items(cls: type, name: str, *, skip_object: str = "") -> None:
    original = getattr(cls, name)
    if getattr(original, "_drearcut_i18n", False):
        return

    def wrapper(self, items, *args, **kwargs):
        if skip_object and self.objectName() == skip_object:
            return original(self, items, *args, **kwargs)
        if isinstance(items, (list, tuple)):
            items = [tr(item) for item in items]
        return original(self, items, *args, **kwargs)

    wrapper._drearcut_i18n = True  # type: ignore[attr-defined]
    setattr(cls, name, wrapper)


def install_qt(app) -> None:
    """Translate all standard widgets as they appear and when text changes."""
    global _qt_installed
    if _qt_installed or not is_english():
        return
    _qt_installed = True
    try:
        from PySide6.QtCore import QEvent, QObject
        from PySide6.QtGui import QAction
        from PySide6.QtWidgets import (
            QAbstractButton,
            QComboBox,
            QGroupBox,
            QLabel,
            QLineEdit,
            QListWidget,
            QListWidgetItem,
            QMenu,
            QMessageBox,
            QTabWidget,
            QTableWidget,
            QTableWidgetItem,
            QTextBrowser,
            QTreeWidgetItem,
            QWidget,
            QSpinBox,
            QDoubleSpinBox,
            QStatusBar,
        )
    except Exception:
        log.warning("Qt widgets are unavailable for translation", exc_info=True)
        return

    for entry in (
        (QLabel, "setText"),
        (QAbstractButton, "setText"),
        (QGroupBox, "setTitle"),
        (QWidget, "setWindowTitle"),
        (QWidget, "setToolTip"),
        (QWidget, "setStatusTip"),
        (QLineEdit, "setPlaceholderText"),
        (QTextBrowser, "setHtml"),
        (QTextBrowser, "setPlainText"),
        (QTextBrowser, "setText"),
        (QMessageBox, "setText"),
        (QMessageBox, "setInformativeText"),
        (QAction, "setText"),
        (QAction, "setToolTip"),
        (QAction, "setStatusTip"),
        (QTableWidgetItem, "setText"),
        (QListWidgetItem, "setText"),
        (QTreeWidgetItem, "setText"),
        (QComboBox, "addItem", {"skip_object": "uiLanguageCombo"}),
        (
            QComboBox,
            "setItemText",
            {"first_string": 2, "skip_object": "uiLanguageCombo"},
        ),
        (QListWidget, "addItem"),
        (QSpinBox, "setSuffix"),
        (QSpinBox, "setPrefix"),
        (QDoubleSpinBox, "setSuffix"),
        (QDoubleSpinBox, "setPrefix"),
        (QStatusBar, "showMessage"),
    ):
        cls, name = entry[0], entry[1]
        options = entry[2] if len(entry) > 2 else {}
        _patch(cls, name, **options)

    _patch_items(QComboBox, "addItems", skip_object="uiLanguageCombo")
    _patch_items(QListWidget, "addItems")
    _patch_items(QTableWidget, "setHorizontalHeaderLabels")
    _patch_items(QTableWidget, "setVerticalHeaderLabels")

    def _add_tab(widget, label, *args, **kwargs):
        return original_add_tab(widget, tr(label), *args, **kwargs)

    original_add_tab = QTabWidget.addTab
    if not getattr(original_add_tab, "_drearcut_i18n", False):
        _add_tab._drearcut_i18n = True  # type: ignore[attr-defined]
        QTabWidget.addTab = _add_tab

    def _set_tab_text(widget, index, label):
        return original_set_tab_text(widget, index, tr(label))

    original_set_tab_text = QTabWidget.setTabText
    if not getattr(original_set_tab_text, "_drearcut_i18n", False):
        _set_tab_text._drearcut_i18n = True  # type: ignore[attr-defined]
        QTabWidget.setTabText = _set_tab_text

    original_add_action = QMenu.addAction

    def _add_action(*args, **kwargs):
        values = list(args)
        for index, value in enumerate(values):
            if isinstance(value, str):
                values[index] = tr(value)
                break
        return original_add_action(*values, **kwargs)

    if not getattr(original_add_action, "_drearcut_i18n", False):
        _add_action._drearcut_i18n = True  # type: ignore[attr-defined]
        QMenu.addAction = _add_action

    class _TranslationFilter(QObject):
        def eventFilter(self, watched, event):  # noqa: N802
            try:
                if isinstance(watched, QWidget):
                    if event.type() == QEvent.Polish:
                        translate_widget(watched)
                    elif event.type() == QEvent.Show and watched.isWindow():
                        translate_tree(watched)
            except Exception:
                log.debug("UI translation pass failed", exc_info=True)
            return False

    app._drearcut_translation_filter = _TranslationFilter(app)  # type: ignore[attr-defined]
    app.installEventFilter(app._drearcut_translation_filter)  # type: ignore[attr-defined]


def _set_text(widget, current, setter) -> None:
    if has_cyrillic(current):
        translated = tr(current)
        if translated != current:
            setter(translated)


def _widget_classes():
    from PySide6.QtWidgets import (
        QAbstractButton,
        QComboBox,
        QGroupBox,
        QLabel,
        QLineEdit,
        QListWidget,
        QMessageBox,
        QTabWidget,
        QTableWidget,
        QTextBrowser,
    )

    return {
        "button": QAbstractButton,
        "combo": QComboBox,
        "group": QGroupBox,
        "label": QLabel,
        "line": QLineEdit,
        "list": QListWidget,
        "message": QMessageBox,
        "tabs": QTabWidget,
        "table": QTableWidget,
        "text": QTextBrowser,
    }


def translate_widget(widget) -> None:
    """Translate one widget; safe to call repeatedly."""
    if not is_english():
        return
    try:
        classes = _widget_classes()
    except Exception:
        return
    try:
        _set_text(widget, widget.windowTitle(), widget.setWindowTitle)
        _set_text(widget, widget.toolTip(), widget.setToolTip)
        if isinstance(widget, classes["label"]):
            _set_text(widget, widget.text(), widget.setText)
        if isinstance(widget, classes["button"]):
            _set_text(widget, widget.text(), widget.setText)
        if isinstance(widget, classes["group"]):
            _set_text(widget, widget.title(), widget.setTitle)
        if isinstance(widget, classes["line"]):
            _set_text(
                widget,
                widget.placeholderText(),
                widget.setPlaceholderText,
            )
        if isinstance(widget, classes["text"]):
            _set_text(widget, widget.toHtml(), widget.setHtml)
        if isinstance(widget, classes["message"]):
            _set_text(widget, widget.text(), widget.setText)
            _set_text(
                widget,
                widget.informativeText(),
                widget.setInformativeText,
            )
        if isinstance(widget, classes["tabs"]):
            for index in range(widget.count()):
                _set_text(
                    widget,
                    widget.tabText(index),
                    lambda value, i=index, w=widget: w.setTabText(i, value),
                )
        if isinstance(widget, classes["combo"]):
            if widget.objectName() != "uiLanguageCombo":
                for index in range(widget.count()):
                    _set_text(
                        widget,
                        widget.itemText(index),
                        lambda value, i=index, w=widget: w.setItemText(i, value),
                    )
        if isinstance(widget, classes["list"]):
            for index in range(widget.count()):
                item = widget.item(index)
                if item is not None:
                    _set_text(item, item.text(), item.setText)
        if isinstance(widget, classes["table"]):
            for column in range(widget.columnCount()):
                item = widget.horizontalHeaderItem(column)
                if item is not None:
                    _set_text(item, item.text(), item.setText)
    except Exception:
        return


def translate_tree(root) -> None:
    """Translate initial (constructor) texts of an already-built widget tree."""
    if not is_english():
        return
    try:
        from PySide6.QtGui import QAction
        from PySide6.QtWidgets import QWidget
    except Exception:
        return
    widgets = [root]
    try:
        widgets.extend(root.findChildren(QWidget))
    except Exception:
        pass
    for widget in widgets:
        translate_widget(widget)
    try:
        for action in root.findChildren(QAction):
            _set_text(action, action.text(), action.setText)
            _set_text(action, action.toolTip(), action.setToolTip)
    except Exception:
        pass
