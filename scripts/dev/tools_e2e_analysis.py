import sys, time, logging
sys.path.insert(0, '.')
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
from pathlib import Path
from drearcut.core.database import Database
from drearcut.core.analyzer import AnalysisPipeline, AnalysisOptions
from drearcut.core.media import MediaService
from drearcut.core.models import ProjectRecord
db = Database()
src = Path('data/temp/demo_ru.mp4').resolve()
existing = [p for p in db.list_projects(limit=100) if Path(p.source_path) == src]
if existing:
    project = existing[0]
    print('Reusing project', project.id)
else:
    info = MediaService().probe(src)
    project = ProjectRecord(name='demo_ru', source_path=str(src), duration=info.duration,
        width=info.width, height=info.height, fps=info.fps, has_audio=info.has_audio, status='new')
    db.create_project(project)
    print('Created project', project.id)
last=[0]
def progress(p):
    now=time.time()
    if now-last[0] > 4 or p.get('progress',0)>=1.0 or p.get('stage')=='semantic':
        last[0]=now
        print('PROGRESS', round(float(p.get('progress',0))*100,1), p.get('stage'), '|', p.get('message'), flush=True)
options = AnalysisOptions(use_vlm=True, allow_signal_fallback=False, model_id='qwen3-vl-2b-q4',
    whisper_model='small', language='ru', max_windows=4, min_clip_seconds=10, max_clip_seconds=45, preferred_seconds=30)
t0=time.time()
try:
    bundle = AnalysisPipeline(db, progress=progress).analyze(project.id, options=options)
    print('DONE in', round(time.time()-t0,1), 's mode', bundle.engine_mode, 'warnings', bundle.warnings)
    clips = db.list_clips(project.id, order='score')
    print('CLIPS', len(clips))
    for c in clips:
        print('---', c.id, round(c.start,1), round(c.end,1), c.total_score, c.category, c.title)
        print('   ', c.summary[:200])
except Exception:
    import traceback; traceback.print_exc()
