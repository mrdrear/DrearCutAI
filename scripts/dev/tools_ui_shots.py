import os, sys, time
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, '.')
from PySide6.QtWidgets import QApplication
from drearcut.paths import ensure_layout
from drearcut.logging_setup import setup_logging
from drearcut.core.database import Database
from drearcut.core.model_manager import ModelManager
from drearcut.core.components import ComponentManager
from drearcut.ui.queue_service import AnalysisQueue
from drearcut.ui import theme
from drearcut.ui.main_window import MainWindow

ensure_layout(); setup_logging()
app = QApplication(sys.argv)
theme.apply_theme(app)
db = Database(); models = ModelManager(); comp = ComponentManager(); q = AnalysisQueue(db)
w = MainWindow(db, models, comp, q)
w.resize(1440, 900)
w.show()
app.processEvents()

out = 'data/temp/ui_shots'
os.makedirs(out, exist_ok=True)


def settle(seconds: float = 0.25) -> None:
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


for key, name in [
    ('home', 'home'),
    ('projects', 'projects'),
    ('queue', 'queue'),
    ('models', 'models'),
    ('settings', 'settings'),
]:
    w.navigate(key)
    settle()
    w.grab().save(f'{out}/{name}.png')
project = db.get_project('prj_03882326d74f440cb770cd2db744bd73')
if project:
    w.open_project(project.id)
    settle()
    w.grab().save(f'{out}/detail.png')
print('saved', os.listdir(out))

