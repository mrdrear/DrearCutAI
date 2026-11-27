import sys, traceback
sys.path.insert(0, '.')
mods = [
 'drearcut.ui.theme','drearcut.ui.widgets','drearcut.ui.workers','drearcut.ui.queue_service',
 'drearcut.ui.dialogs','drearcut.ui.pages.home','drearcut.ui.pages.projects',
 'drearcut.ui.pages.project_detail','drearcut.ui.pages.queue_page',
 'drearcut.ui.pages.models_page','drearcut.ui.pages.settings_page',
 'drearcut.ui.main_window','drearcut.app'
]
failed = 0
for m in mods:
    try:
        __import__(m); print('OK', m)
    except Exception:
        failed += 1
        print('FAIL', m)
        traceback.print_exc()
print('FAILED', failed)
