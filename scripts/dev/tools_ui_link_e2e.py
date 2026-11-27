"""End-to-end UI test for importing a video by URL.

Opens the real dialog from Home, probes a public YouTube link, downloads it,
imports the file into a project, and rejects the follow-up analysis dialog.
"""

from __future__ import annotations

import os
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, ".")

from pathlib import Path

from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from drearcut.core.components import ComponentManager
from drearcut.core.database import Database
from drearcut.core.model_manager import ModelManager
from drearcut.logging_setup import setup_logging
from drearcut.paths import ensure_layout
from drearcut.ui import theme
from drearcut.ui.dialogs import AnalysisDialog, LinkImportDialog, TaskProgressDialog
from drearcut.ui.main_window import MainWindow
from drearcut.ui.queue_service import AnalysisQueue

URL = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
TITLE = "Me at the zoo"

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

started = time.time()
state = {"dialog": None, "download_clicked": False, "project_id": ""}


def fail(message: str) -> None:
    print("FAIL", message, flush=True)
    queue.shutdown(2.0)
    app.exit(1)


def find_dialog():
    widget = QApplication.activeModalWidget()
    return widget if isinstance(widget, LinkImportDialog) else None


def wait_for_dialog() -> None:
    dialog = find_dialog()
    if dialog is None:
        if time.time() - started > 30:
            fail("link dialog did not open")
            return
        QTimer.singleShot(250, wait_for_dialog)
        return
    state["dialog"] = dialog
    print("DIALOG OPEN", dialog.component_badge.text(), flush=True)
    if not dialog.download_button.isEnabled():
        # The button becomes enabled after a valid URL is typed.
        pass
    dialog.url_edit.setText(URL)
    QTest.mouseClick(dialog.probe_button, Qt.LeftButton)
    QTimer.singleShot(400, wait_for_probe)


def wait_for_probe() -> None:
    dialog = state["dialog"]
    if not dialog.isVisible():
        fail("dialog closed during probe")
        return
    if dialog._probe_pending:
        if time.time() - started > 120:
            fail("probe timeout")
            return
        QTimer.singleShot(300, wait_for_probe)
        return
    if not dialog.info_card.isVisible():
        fail(f"probe failed: {dialog.status.text()}")
        return
    print("PROBED", dialog.info_title.text(), "|", dialog.info_meta.text(), flush=True)
    if TITLE not in dialog.info_title.text():
        fail("unexpected video title")
        return
    if not dialog.download_button.isEnabled():
        fail("download button stayed disabled")
        return
    state["download_clicked"] = True
    QTest.mouseClick(dialog.download_button, Qt.LeftButton)
    QTimer.singleShot(500, wait_for_download)


def wait_for_download() -> None:
    elapsed = time.time() - started
    if elapsed > 300:
        fail("download/import timeout")
        return
    modal = QApplication.activeModalWidget()
    if isinstance(modal, AnalysisDialog):
        modal.reject()
        QTimer.singleShot(200, wait_for_download)
        return
    if isinstance(modal, TaskProgressDialog):
        QTimer.singleShot(500, wait_for_download)
        return
    projects = [
        project
        for project in db.list_projects(limit=50)
        if Path(project.source_path).parent.name == "downloads"
        and (TITLE in project.name or TITLE in Path(project.source_path).name)
    ]
    if projects:
        project = projects[0]
        state["project_id"] = project.id
        print(
            "PROJECT",
            project.id,
            project.name,
            project.duration,
            project.width,
            project.height,
            project.status,
            flush=True,
        )
        print("SOURCE", project.source_path, flush=True)
        finish()
        return
    # A project import progress dialog may flash; keep polling.
    QTimer.singleShot(500, wait_for_download)


def finish() -> None:
    project = db.get_project(state["project_id"]) if state["project_id"] else None
    if project is not None:
        path = Path(project.source_path)
        db.delete_project(project.id)
        if path.is_file() and path.parent.name == "downloads":
            path.unlink(missing_ok=True)
    print("UI LINK E2E OK", flush=True)
    queue.shutdown(2.0)
    window.close()
    app.exit(0)


QTimer.singleShot(600, wait_for_dialog)
QTimer.singleShot(0, window._import_link)
code = app.exec()
sys.exit(code)
