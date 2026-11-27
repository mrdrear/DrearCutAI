import os, sys, shutil, time
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
sys.path.insert(0, '.')
from pathlib import Path
from PySide6.QtWidgets import QApplication
from drearcut.paths import ensure_layout
from drearcut.logging_setup import setup_logging
from drearcut.core.database import Database
from drearcut.core.model_manager import ModelManager
from drearcut.core.components import ComponentManager
from drearcut.ui.queue_service import AnalysisQueue
from drearcut.ui import theme
from drearcut.ui.main_window import MainWindow
from drearcut.ui.dialogs import AnalysisDialog, ClipEditorDialog, ExportDialog
from drearcut.ui.workers import import_projects

ensure_layout(); setup_logging()
app = QApplication(sys.argv)
theme.apply_theme(app)
db = Database(); models = ModelManager(); comp = ComponentManager(); q = AnalysisQueue(db)
w = MainWindow(db, models, comp, q)
w.show()

project = db.get_project('prj_03882326d74f440cb770cd2db744bd73')
assert project is not None
w.open_project(project.id)
page = w.detail_page
print('detail title:', page.title_label.text())
print('detail clips rows:', len(page._rows), 'db clips:', len(db.list_clips(project.id)))
print('model badge:', page.model_badge.text())

clip = db.list_clips(project.id)[0]
editor = ClipEditorDialog(db, project, clip, w)
print('editor title len:', len(editor.title_edit.text()), 'start:', editor.start_spin.value(), 'end:', editor.end_spin.value())
editor.close()

export = ExportDialog(w.settings, project, [clip], parent=w)
print('export preset:', export.preset_chips.value, 'size:', export.width_spin.value(), export.height_spin.value())
export.close()

analysis = AnalysisDialog(w.settings, models, project, batch_count=2, parent=w)
print('analysis payload keys:', sorted(analysis.payload().keys()))
analysis.close()

# Import a fresh copy through the real background import helper.
src = Path('data/temp/demo_ru.mp4').resolve()
copy = Path('data/temp/demo_import_ui.mp4').resolve()
shutil.copy2(src, copy)
result = import_projects(db, [str(copy)], preset_id='tiktok', progress=lambda p: None)
print('import projects:', len(result['projects']), 'errors:', result['errors'])
new_project = result['projects'][0]
print('imported:', new_project.id, new_project.duration, new_project.width, new_project.height)
print('in home cards:', any(c.project.id == new_project.id for c in w.home_page._project_cards))
w.navigate('projects')
print('projects page cards:', len(w.projects_page._cards))
q.start()
q.shutdown(2.0)
print('UI FLOW OK')

