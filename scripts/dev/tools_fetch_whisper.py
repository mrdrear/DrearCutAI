import sys, time, logging
sys.path.insert(0, '.')
logging.basicConfig(level=logging.INFO)
from drearcut.core.model_manager import ModelManager
mm = ModelManager()
print('Whisper installed?', mm.whisper_installed('small'))
last=[0]
def cb(p):
    now=time.time()
    if now-last[0] > 4 or p.get('phase') in ('done','metadata'):
        last[0]=now
        print(p.get('phase'), p.get('message'), round(p.get('progress',0)*100,1), '%', p.get('speed',0), flush=True)
path=mm.install_whisper('small', progress=cb)
print('Installed whisper at', path)
