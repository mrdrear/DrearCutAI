"""English interface catalog and runtime translation tests."""

from __future__ import annotations

import json
import os
import re
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from drearcut import i18n  # noqa: E402
from drearcut.core.models import clip_count_text, format_bytes  # noqa: E402
from drearcut.ui.widgets import time_ago  # noqa: E402

TOKEN = re.compile(r"\[\[(\d+)\]\]")


class CatalogTest(unittest.TestCase):
    def test_catalog_is_complete_and_consistent(self) -> None:
        path = Path(i18n.__file__).with_name("locales") / "en.json"
        catalog = json.loads(path.read_text(encoding="utf-8"))
        self.assertGreater(len(catalog["exact"]), 1200)
        self.assertGreater(len(catalog["patterns"]), 150)
        for source, target in catalog["exact"].items():
            self.assertTrue(source)
            self.assertTrue(target)
            self.assertNotIn("\u200b", target)
        for source, target in catalog["patterns"]:
            self.assertEqual(
                TOKEN.findall(source),
                TOKEN.findall(target),
                msg=f"Placeholder mismatch: {source!r} -> {target!r}",
            )

    def test_llm_prompts_are_not_in_the_catalog(self) -> None:
        path = Path(i18n.__file__).with_name("locales") / "en.json"
        text = path.read_text(encoding="utf-8")
        self.assertNotIn("старший режиссёр", text)
        self.assertNotIn("Отвечай ТОЛЬКО валидным JSON", text)
        self.assertNotIn("абсолютными секундами", text)


class TranslationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._previous = i18n.language()
        i18n.configure("en")
        self.addCleanup(i18n.configure, self._previous)

    def test_exact_strings(self) -> None:
        cases = {
            "Настройки": "Settings",
            "Экспорт": "Export",
            "Начало": "Start",
            "Конец": "End",
            "Приближение": "Zoom",
            "По оценке": "By score",
            "AI и модели": "AI models",
        }
        for source, expected in cases.items():
            self.assertEqual(i18n.tr(source), expected)

    def test_templates_and_units(self) -> None:
        self.assertEqual(i18n.tr("Клип 2 из 5"), "Clip 2 of 5")
        self.assertEqual(i18n.tr("8.2 с"), "8.2 s")
        self.assertEqual(i18n.tr("28 ГБ"), "28 GB")
        self.assertEqual(
            i18n.tr("1080×1920 с субтитрами"),
            "1080x1920 with subtitles",
        )
        self.assertEqual(
            i18n.tr("▣  1080×1920 с субтитрами"),
            "▣  1080x1920 with subtitles",
        )
        cuda = i18n.tr("Установлен · CUDA 12.4 GPU. Whisper тоже ускорен.")
        self.assertIn("Whisper is also accelerated.", cuda)
        pause = i18n.tr("Пауза · 0:01.2–0:02.4 · 1.20 с")
        self.assertIn("Pause", pause)
        self.assertTrue(pause.endswith("1.20 s"))

    def test_nested_values_are_translated(self) -> None:
        self.assertEqual(
            i18n.tr("Файл не найден: Настройки"),
            "File not found: Settings",
        )

    def test_counts_and_units(self) -> None:
        self.assertEqual(clip_count_text(1), "1 clip")
        self.assertEqual(clip_count_text(4), "4 clips")
        self.assertEqual(format_bytes(1536), "1.5 KB")
        moment = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
        self.assertIn("min ago", time_ago(moment))

    def test_russian_stays_unchanged(self) -> None:
        i18n.configure("ru")
        self.assertEqual(i18n.tr("Настройки"), "Настройки")
        self.assertEqual(clip_count_text(1), "1 клип")
        self.assertEqual(format_bytes(1536), "1.5 КБ")


class QtTranslationTest(unittest.TestCase):
    app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._previous = i18n.language()
        i18n.configure("en")
        i18n.install_qt(self.app)
        self.addCleanup(i18n.configure, self._previous)

    def test_widgets_are_translated_on_show_and_update(self) -> None:
        window = QWidget()
        layout = QVBoxLayout(window)
        label = QLabel("Настройки")
        button = QPushButton("Клип 2 из 5")
        layout.addWidget(label)
        layout.addWidget(button)
        window.show()
        self.app.processEvents()
        self.assertEqual(label.text(), "Settings")
        self.assertEqual(button.text(), "Clip 2 of 5")
        label.setText("Экспорт")
        self.app.processEvents()
        self.assertEqual(label.text(), "Export")
        window.close()


if __name__ == "__main__":
    unittest.main()
