import sys
sys.path.insert(0, '.')
import importlib
mods = ['drearcut.config','drearcut.paths','drearcut.errors','drearcut.logging_setup','drearcut.core.models','drearcut.core.database','drearcut.core.presets','drearcut.core.feedback','drearcut.core.download_utils','drearcut.core.components','drearcut.core.model_manager','drearcut.core.hardware','drearcut.core.media','drearcut.core.audio_analysis','drearcut.core.vision','drearcut.core.crop','drearcut.core.subtitles','drearcut.core.llm_engine','drearcut.core.transcription','drearcut.core.analyzer','drearcut.core.exporter']
for m in mods:
    importlib.import_module(m)
    print('OK', m)
