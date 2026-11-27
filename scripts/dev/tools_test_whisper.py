import sys, time, logging
sys.path.insert(0,'.')
logging.basicConfig(level=logging.INFO)
from pathlib import Path
from drearcut.core.model_manager import ModelManager
from drearcut.core.transcription import TranscriptionService
mm=ModelManager()
print('whisper path', mm.whisper_local_path('small'))
svc=TranscriptionService(mm)
t0=time.time()
def cb(p,m):
    if int(p*100) % 20 == 0: print(round(p*100,1), m, flush=True)
res=svc.transcribe(Path('data/temp/narration60.wav'), duration=60, model_name='small', language='ru', progress=cb)
print('seconds', round(time.time()-t0,1))
print('language', res.language, 'segments', len(res.segments), 'words', sum(len(s.words) for s in res.segments))
for s in res.segments[:6]:
    print(round(s.start,1), round(s.end,1), s.text)
