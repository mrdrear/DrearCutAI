"""Persistent application settings with safe defaults.

Settings are deliberately kept lightweight and human-readable.  Project data,
clips, feedback and exports live in SQLite; this file only stores application
preferences and runtime selections.
"""

from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any

from .paths import data_root


DEFAULT_SETTINGS: dict[str, Any] = {
    "version": 1,
    "ui": {
        "language": "ru",
        "start_page": "home",
        "window_width": 1560,
        "window_height": 960,
        "window_x": None,
        "window_y": None,
        "maximized": False,
        "sidebar_collapsed": False,
    },
    "analysis": {
        "vlm_model_id": "qwen3-vl-2b-q4",
        "whisper_model": "small",
        "language": "auto",
        "device": "auto",
        "video_sample_fps": 1.5,
        "max_candidates": 10,
        "min_clip_seconds": 12,
        "max_clip_seconds": 75,
        "preferred_clip_seconds": 38,
        "context_lead_seconds": 2.0,
        "context_tail_seconds": 1.5,
        "duplicate_overlap": 0.42,
        "allow_signal_fallback": False,
        "analyze_with_vlm": True,
        "chunk_seconds": 180,
        "max_vlm_windows": 12,
        "save_keyframes": True,
        "diarization": True,
        "object_tracking": True,
    },
    "export": {
        "preset_id": "tiktok",
        "width": 1080,
        "height": 1920,
        "fps": 30,
        "video_bitrate": "8M",
        "video_encoder": "auto",
        "audio_bitrate": "192k",
        "crop_mode": "auto",
        "subtitles": True,
        "save_srt": True,
        "save_metadata": True,
        "subtitle_style": "neon",
        "subtitle_position": "auto",
        "normalize_audio": True,
        "output_dir": "",
        "filename_template": "{index:02d}_{title}",
        "music_path": "",
        "music_volume": 0.18,
        "music_ducking": True,
        "hook_enabled": False,
        "hook_text": "",
        "hook_duration": 3.0,
        "cta_enabled": False,
        "cta_text": "",
        "cta_duration": 3.0,
        "make_cover": False,
        "variant_count": 1,
        "speaker_labels": True,
        "streamer_layout": False,
    },
    "brand": {
        "logo_path": "",
        "handle": "",
        "accent": "#8B5CF6",
        "logo_position": "top_right",
        "logo_opacity": 0.85,
        "logo_enabled": False,
    },
    "models": {
        "llama_gpu_layers": "auto",
        "llama_backend": "auto",
        "llama_context": 8192,
        "llama_threads": 0,
        "whisper_device": "auto",
        "whisper_compute_type": "auto",
        "auto_start_llama": True,
        "allow_cuda_component_download": True,
        "last_model_check": "",
    },
    "components": {
        "ffmpeg_prompted": False,
        "llama_prompted": False,
        "ytdlp_prompted": False,
        "llama_variant": "auto",
    },
    "link_import": {
        "max_height": 1080,
        "last_url": "",
    },
    "privacy": {
        "local_only": True,
        "telemetry": False,
    },
    "paths": {
        "last_video_dir": "",
        "last_export_dir": "",
    },
    "power": {
        "keep_awake_during_jobs": True,
        "close_to_tray": False,
    },
}


def _deep_merge(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in (incoming or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


class SettingsStore:
    """Thread-safe settings store backed by a single JSON file."""

    def __init__(self, path: Path | None = None):
        self.path = path or (data_root() / "settings.json")
        self._lock = threading.RLock()
        self._data: dict[str, Any] = copy.deepcopy(DEFAULT_SETTINGS)
        self.load()

    def load(self) -> None:
        with self._lock:
            self._data = copy.deepcopy(DEFAULT_SETTINGS)
            if self.path.is_file():
                try:
                    payload = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(payload, dict):
                        self._data = _deep_merge(self._data, payload)
                except Exception:
                    # Corrupted settings must never prevent the app from starting.
                    pass

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(tmp, self.path)

    def get(self, dotted_key: str, default: Any = None) -> Any:
        with self._lock:
            current: Any = self._data
            for part in dotted_key.split("."):
                if not isinstance(current, dict) or part not in current:
                    return default
                current = current[part]
            return copy.deepcopy(current)

    def set(self, dotted_key: str, value: Any, save: bool = True) -> None:
        with self._lock:
            parts = dotted_key.split(".")
            current = self._data
            for part in parts[:-1]:
                if part not in current or not isinstance(current[part], dict):
                    current[part] = {}
                current = current[part]
            current[parts[-1]] = value
            if save:
                self.save()

    def update(self, values: dict[str, Any], save: bool = True) -> None:
        with self._lock:
            self._data = _deep_merge(self._data, values)
            if save:
                self.save()

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def reset_section(self, section: str) -> None:
        with self._lock:
            if section in DEFAULT_SETTINGS:
                self._data[section] = copy.deepcopy(DEFAULT_SETTINGS[section])
                self.save()


_settings: SettingsStore | None = None
_settings_lock = threading.Lock()


def get_settings() -> SettingsStore:
    global _settings
    with _settings_lock:
        if _settings is None:
            _settings = SettingsStore()
        return _settings


def reset_settings_singleton() -> None:
    global _settings
    with _settings_lock:
        _settings = None
