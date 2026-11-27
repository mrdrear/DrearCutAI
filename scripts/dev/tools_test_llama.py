import sys, time, logging
sys.path.insert(0, '.')
logging.basicConfig(level=logging.INFO)
from pathlib import Path
from drearcut.core.llm_engine import LlamaEngine
from drearcut.paths import temp_dir, find_ffmpeg
import subprocess
ff = find_ffmpeg()
img = temp_dir() / 'vision_test.jpg'
if not img.exists():
    subprocess.run([str(ff), '-hide_banner','-loglevel','error','-y','-f','lavfi','-i','testsrc2=size=640x360:rate=1:duration=1','-frames:v','1', str(img)], check=True)
print('image', img, img.stat().st_size)
eng = LlamaEngine()
t0=time.time()
try:
    eng.ensure_started('qwen3-vl-2b-q4', timeout=300)
    print('STARTED in', round(time.time()-t0,1), 's', eng.health())
    print('--- chat ---')
    answer = eng.chat(
        [{'role':'system','content':'Ты кратко описываешь изображения по-русски.'},
         {'role':'user','content':'Что на изображении? Ответь одним предложением.'}],
        images=[img], max_tokens=120, temperature=0.1, timeout=300)
    print('ANSWER:', answer)
except Exception as e:
    import traceback; traceback.print_exc()
finally:
    eng.stop()
