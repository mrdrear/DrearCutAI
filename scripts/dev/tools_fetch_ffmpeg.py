import sys, time, logging
sys.path.insert(0, '.')
logging.basicConfig(level=logging.INFO)
from drearcut.core.components import ComponentManager
cm = ComponentManager()
print('FFmpeg paths before:', cm.ffmpeg_paths())
last=[0]
def cb(p):
    now=time.time()
    if now-last[0] > 3 or p.get('phase') in ('done','extract','verify'):
        last[0]=now
        print(p.get('phase'), p.get('message'), round(p.get('progress',0)*100,1), '%', flush=True)
cm.install_ffmpeg(progress=cb)
print('FFmpeg installed:', cm.ffmpeg_paths())
