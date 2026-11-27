"""Safe interactive smoke: clicks real buttons on every page without modal actions."""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, ".")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from drearcut.config import get_settings
from drearcut.core.components import ComponentManager
from drearcut.core.database import Database
from drearcut.core.model_manager import ModelManager
from drearcut.logging_setup import setup_logging
from drearcut.paths import ensure_layout
from drearcut.ui import theme
from drearcut.ui.main_window import MainWindow
from drearcut.ui.queue_service import AnalysisQueue

ensure_layout()
setup_logging()
app = QApplication(sys.argv)
theme.apply_theme(app)
db = Database()
models = ModelManager()
components = ComponentManager()
queue = AnalysisQueue(db)
window = MainWindow(db, models, components, queue)
window.resize(1440, 900)
window.show()
queue.start()


def settle(seconds: float = 0.25) -> None:
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def button(text: str, root=None) -> QPushButton:
    root = root or window
    for candidate in root.findChildren(QPushButton):
        if candidate.text().strip() == text:
            return candidate
    raise AssertionError(f"button not found: {text!r}")


def click(text: str, root=None) -> None:
    target = button(text, root)
    QTest.mouseClick(target, Qt.LeftButton)
    settle(0.15)


settle(0.6)

# Real navigation buttons.
for key in ("projects", "queue", "models", "settings", "home"):
    QTest.mouseClick(window._nav_buttons[key], Qt.LeftButton)
    settle(0.2)
    assert window.stack.currentWidget() is getattr(
        window,
        {
            "home": "home_page",
            "projects": "projects_page",
            "queue": "queue_page",
            "models": "models_page",
            "settings": "settings_page",
        }[key],
    )

# Home preset chips must persist the export preset.
window.navigate("home")
settle()
settings = get_settings()
for chip, expected in (("Shorts", "shorts"), ("Reels", "reels"), ("TikTok", "tiktok")):
    QTest.mouseClick(window.home_page.preset_chips._buttons[expected], Qt.LeftButton)
    settle(0.1)
    assert settings.get("export.preset_id") == expected, settings.get("export.preset_id")
click("Настройки анализа и экспорта")
assert window.stack.currentWidget() is window.settings_page

# Save settings through the real button.
click("Сохранить настройки")
assert settings.get("export.preset_id") == "tiktok"

# Models status refresh.
window.navigate("models")
settle(0.3)
click("Обновить статус")
assert window.models_page.recommend_label.text().startswith("Рекомендация")

# Queue pause/resume toggle.
window.navigate("queue")
settle()
click("Приостановить очередь")
assert queue.queue_paused is True
assert "Возобновить" in window.queue_page.queue_toggle.text()
click("Возобновить очередь")
assert queue.queue_paused is False

# "Add by link" opens the real dialog (or the install prompt) and closes.
window.navigate("home")
settle()


def close_link_modal() -> None:
    modal = QApplication.activeModalWidget()
    if modal is not None:
        modal.reject()


QTimer.singleShot(500, close_link_modal)
click("Добавить по ссылке")
settle(0.2)

# Projects search filters cards.
window.navigate("projects")
settle()
window.projects_page.search.setText("demo")
settle(0.2)
assert window.projects_page._cards, "project cards vanished after search"
window.projects_page.search.clear()
settle(0.2)

# Detail page sort chips and feedback buttons.
project = db.get_project("prj_03882326d74f440cb770cd2db744bd73")
assert project is not None
window.open_project(project.id)
settle(0.4)
page = window.detail_page
for label in ("По времени", "По длине", "По категории", "По оценке"):
    click(label, page)
    settle(0.1)
row = page._rows[0]
like = next(b for b in row.findChildren(QPushButton) if b.text() == "👍")
QTest.mouseClick(like, Qt.LeftButton)
settle(0.3)
assert db.list_clips(project.id)[0].feedback == 1
QTest.mouseClick(like, Qt.LeftButton)
settle(0.3)
assert db.list_clips(project.id)[0].feedback == 0

print("UI BUTTONS OK")
queue.shutdown(2.0)
