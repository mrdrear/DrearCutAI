import sys, subprocess, tempfile, os
sys.path.insert(0, '.')
from pathlib import Path
from drearcut.paths import temp_dir, find_ffmpeg
ff = find_ffmpeg(); print('ffmpeg', ff)
out = temp_dir() / 'synthetic_test.mp4'
if not out.exists():
    cmd = [str(ff), '-hide_banner','-loglevel','error','-y',
      '-f','lavfi','-i','testsrc2=size=1280x720:rate=30:duration=8',
      '-f','lavfi','-i','sine=frequency=440:sample_rate=48000:duration=8',
      '-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p','-c:a','aac','-shortest', str(out)]
    subprocess.run(cmd, check=True)
print(out, out.stat().st_size)
from drearcut.core.media import MediaService
m=MediaService(); info=m.probe(out); print(info)
audio=temp_dir()/'synthetic_test.wav'; m.extract_audio(out, audio); print('audio', audio.stat().st_size)
from drearcut.core.audio_analysis import analyze_audio
at=analyze_audio(audio, duration=info.duration); print('events', len(at.events), 'lufs', at.integrated_lufs)
from drearcut.core.vision import VisualAnalyzer
v=VisualAnalyzer(m).analyze(out, duration=info.duration, sample_fps=1.0); print('samples', len(v.samples), 'scenes', len(v.scenes))
