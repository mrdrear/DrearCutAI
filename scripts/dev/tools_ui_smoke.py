import os, sys
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
sys.path.insert(0, '.')
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from drearcut.paths import ensure_layout
from drearcut.logging_setup import setup_logging
from drearcut.config import get_settings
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
w.show()
q.start()
def checks():
    print('pages', w.stack.count(), 'current', w.stack.currentWidget().__class__.__name__)
    print('home projects', len(w.home_page._project_cards))
    print('models cards', len(w.models_page._cards))
    w.navigate('projects'); print('nav projects ok')
    w.navigate('queue'); print('nav queue ok')
    w.navigate('models'); print('nav models ok')
    w.navigate('settings'); print('nav settings ok')
    w.navigate('home'); print('nav home ok')
    print('queue jobs', len(q.jobs()))
QTimer.singleShot(700, checks)
QTimer.singleShot(2600, app.quit)
code = app.exec()
print('exit', code)
q.shutdown(1.0)
