import sys, time, logging, json
sys.path.insert(0, '.')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
from drearcut.core.database import Database
from drearcut.core.exporter import ExportService
from drearcut.core.models import ExportOptions
db=Database()
project=db.get_project('prj_03882326d74f440cb770cd2db744bd73')
clips=db.list_clips(project.id)
opts=ExportOptions(preset_id='tiktok', width=1080, height=1920, fps=30, video_bitrate='8M',
    crop_mode='auto', subtitles=True, subtitle_style='neon', subtitle_position='auto',
    normalize_audio=True, output_dir=str(__import__('pathlib').Path('data/temp/export_test').resolve()))
last=[0]
def progress(p):
    now=time.time()
    if now-last[0] > 3 or p.get('progress',0)>=1.0:
        last[0]=now
        print('PROGRESS', round(float(p.get('progress',0))*100,1), p.get('message'), flush=True)
t0=time.time()
try:
    result=ExportService(db).export_clips(project, clips, opts, progress=progress)
    print('DONE', round(time.time()-t0,1), 's files:')
    for f in result.files:
        print(f, f.stat().st_size)
    print('warnings', result.warnings)
    prev=ExportService(db).render_preview(project, clips[0], opts)
    print('PREVIEW', prev, prev.stat().st_size)
except Exception:
    import traceback; traceback.print_exc()
