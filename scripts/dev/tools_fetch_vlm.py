import sys, time, logging
sys.path.insert(0, '.')
logging.basicConfig(level=logging.INFO)
from drearcut.core.model_manager import ModelManager
mm = ModelManager()
print('VLM installed?', mm.is_installed('qwen3-vl-2b-q4'))
last=[0]
def cb(p):
    now=time.time()
    if now-last[0] > 5 or p.get('phase') == 'done':
        last[0]=now
        print(p.get('phase'), p.get('message'), round(p.get('progress',0)*100,1), '%', round(p.get('speed',0)/1e6,2), 'MB/s', flush=True)
print(mm.install_vlm('qwen3-vl-2b-q4', progress=cb))
