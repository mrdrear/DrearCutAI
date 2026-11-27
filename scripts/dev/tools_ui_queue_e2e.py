"""End-to-end UI queue test: enqueue a real analysis through AnalysisQueue."""

import os
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, ".")

from pathlib import Path

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from drearcut.core.database import Database
from drearcut.core.model_manager import ModelManager
from drearcut.core.components import ComponentManager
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
window.show()
queue.start()

source = Path("data/temp/demo_import_ui.mp4").resolve()
projects = [p for p in db.list_projects(limit=200) if Path(p.source_path) == source]
assert projects, "Run tools_ui_flow.py first"
project = projects[0]
payload = {
    "use_vlm": True,
    "allow_signal_fallback": False,
    "model_id": "qwen3-vl-2b-q4",
    "whisper_model": "small",
    "language": "ru",
    "max_windows": 1,
    "min_clip_seconds": 8,
    "max_clip_seconds": 30,
    "preferred_seconds": 20,
    "force": True,
}
job = queue.enqueue(project.id, payload)
assert job is not None
print("ENQUEUED", job.id, project.id, flush=True)

window.open_project(project.id)
deadline = time.time() + 600
last = ""
while time.time() < deadline:
    app.processEvents(QEventLoop.AllEvents, 100)
    current = next((j for j in db.list_jobs(limit=20) if j.id == job.id), None)
    if current is None:
        break
    line = f"{current.status} {current.progress*100:.1f}% {current.stage} | {current.message}"
    if line != last:
        print("JOB", line, flush=True)
        last = line
    if current.status in ("done", "failed", "cancelled", "interrupted"):
        break
    time.sleep(0.3)
else:
    raise SystemExit("queue timeout")

current = next(j for j in db.list_jobs(limit=20) if j.id == job.id)
print("FINAL", current.status, current.error, flush=True)
clips = db.list_clips(project.id, order="score")
print("CLIPS", len(clips), flush=True)
for clip in clips:
    print(" -", round(clip.start, 1), round(clip.end, 1), round(clip.total_score, 2), clip.title, flush=True)
window.detail_page.refresh(force=True)
print("UI ROWS", len(window.detail_page._rows), flush=True)
queue.shutdown(5.0)
if current.status != "done" or not clips:
    raise SystemExit(1)
print("UI QUEUE E2E OK")
