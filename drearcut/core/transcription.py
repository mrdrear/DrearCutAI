"""Embedded faster-whisper / CTranslate2 speech recognition."""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
from threading import Event
from typing import Callable

from ..config import get_settings
from ..errors import ModelNotInstalledError, TranscriptionError
from ..paths import temp_dir
from .components import CUDA12_DLLS, ComponentManager
from .media import MediaService
from .model_manager import WHISPER_CATALOG, ModelManager
from .models import TranscriptSegment, TranscriptWord, TranscriptionResult

log = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]

_CUDA_HINTS = (
    "cublas",
    "cudnn",
    "cuda",
    "nvcuda",
    "gpu",
    "library not found",
    "cannot be loaded",
    "out of memory",
)


def _looks_like_gpu_failure(exc: BaseException) -> bool:
    text = f"{exc} {getattr(exc, 'details', '')}".lower()
    return any(hint in text for hint in _CUDA_HINTS)


def _ctranslate2_dir() -> Path | None:
    try:
        spec = importlib.util.find_spec("ctranslate2")
        if spec and spec.origin:
            return Path(spec.origin).resolve().parent
    except Exception:
        pass
    try:
        import ctranslate2

        return Path(ctranslate2.__file__).resolve().parent
    except Exception:
        return None


def _cuda_runtime_dirs() -> list[Path]:
    """Directories that can provide cuBLAS/cuDNN to CTranslate2."""
    dirs: list[Path] = []
    try:
        cuda_dir = ComponentManager().cuda_runtime_dir()
        if cuda_dir is not None:
            dirs.append(cuda_dir)
    except Exception:
        log.debug("CUDA runtime lookup failed", exc_info=True)
    package_dir = _ctranslate2_dir()
    if package_dir is not None:
        dirs.append(package_dir)
    unique: list[Path] = []
    seen: set[str] = set()
    for directory in dirs:
        key = str(directory).lower()
        if key not in seen:
            seen.add(key)
            unique.append(directory)
    return unique


_DLL_DIR_HANDLES: list[object] = []
_REGISTERED_DLL_DIRS: set[str] = set()


def _register_cuda_dlls() -> list[Path]:
    """Make managed CUDA 12 DLLs visible before CTranslate2 loads cuBLAS.

    CTranslate2 reports a CUDA device even when cuBLAS is missing; the model
    only fails later during inference.  ``os.add_dll_directory`` plus PATH makes
    the DLLs shipped with the llama.cpp CUDA 12.4 build usable by Whisper.
    """
    if os.name != "nt":
        return _cuda_runtime_dirs()
    dirs = _cuda_runtime_dirs()
    for directory in dirs:
        key = str(directory).lower()
        if key in _REGISTERED_DLL_DIRS:
            continue
        _REGISTERED_DLL_DIRS.add(key)
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(str(directory)))
        except Exception:
            log.debug("Could not add DLL directory %s", directory, exc_info=True)
        current = os.environ.get("PATH", "")
        parts = [part for part in current.split(os.pathsep) if part]
        if key not in {part.lower() for part in parts}:
            os.environ["PATH"] = str(directory) + os.pathsep + current
        log.info("Whisper CUDA DLL directory: %s", directory)
    return dirs


def _cuda_runtime_available() -> bool:
    """True when the CUDA 12 libraries required by CTranslate2 are present."""
    if os.name != "nt":
        return True
    for directory in _cuda_runtime_dirs():
        try:
            if all((directory / name).is_file() for name in CUDA12_DLLS):
                return True
        except OSError:
            continue
    return False



class TranscriptionService:
    def __init__(self, models: ModelManager | None = None):
        self.models = models or ModelManager()

    def available(self, model_name: str) -> bool:
        return self.models.whisper_installed(model_name)

    def ensure_available(self, model_name: str) -> Path:
        if not self.available(model_name):
            info = WHISPER_CATALOG.get(model_name, {})
            raise ModelNotInstalledError(
                f"Модель распознавания речи {info.get('name', model_name)} не установлена.",
                hint="Скачайте её в разделе «AI и модели».",
            )
        return self.models.whisper_dir(model_name)

    def resolve_device(self, requested: str = "auto") -> tuple[str, str]:
        settings = get_settings()
        device = requested or str(settings.get("models.whisper_device", "auto"))
        compute = str(settings.get("models.whisper_compute_type", "auto"))
        if device == "auto":
            try:
                _register_cuda_dlls()
                import ctranslate2

                if ctranslate2.get_cuda_device_count() > 0 and _cuda_runtime_available():
                    device = "cuda"
                else:
                    device = "cpu"
            except Exception:
                device = "cpu"
        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"
        return device, compute

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        duration: float = 0.0,
        model_name: str | None = None,
        language: str | None = None,
        device: str | None = None,
        progress: ProgressCallback | None = None,
        cancel: Event | None = None,
        use_checkpoint: bool = False,
    ) -> TranscriptionResult:
        audio_path = Path(audio_path)
        if not audio_path.is_file():
            raise TranscriptionError(
                "Аудиофайл для распознавания речи не найден."
            )
        settings = get_settings()
        model_name = model_name or str(settings.get("analysis.whisper_model", "small"))
        local_model = self.ensure_available(model_name)
        language_value = language or str(settings.get("analysis.language", "auto"))
        if language_value in ("auto", ""):
            language_value = None
        requested_device = device or str(settings.get("analysis.device", "auto"))
        if requested_device == "auto":
            requested_device = str(settings.get("models.whisper_device", "auto"))
        device_name, compute_type = self.resolve_device(requested_device)
        if device_name != "cpu":
            _register_cuda_dlls()
        if progress:
            progress(0.01, "Загружаем модель распознавания речи")
        try:
            from faster_whisper import WhisperModel
        except Exception as exc:
            raise TranscriptionError(
                "Компонент faster-whisper не установлен.",
                hint="Переустановите DrearCut AI.",
            ) from exc
        if cancel is not None and cancel.is_set():
            raise TranscriptionError("Распознавание отменено.")

        try:
            model = self._load_model(WhisperModel, local_model, device_name, compute_type)
        except Exception as exc:
            log.warning(
                "Whisper GPU initialization failed (%s), falling back to CPU", exc
            )
            if device_name != "cpu":
                if progress:
                    progress(0.02, "GPU недоступен, Whisper работает на CPU")
                device_name, compute_type = "cpu", "int8"
                try:
                    model = self._load_model(
                        WhisperModel, local_model, device_name, compute_type
                    )
                except Exception as cpu_exc:
                    raise TranscriptionError(
                        "Не удалось запустить модель распознавания речи.",
                        details=str(cpu_exc),
                    ) from cpu_exc
            else:
                raise TranscriptionError(
                    "Не удалось запустить модель распознавания речи.",
                    details=str(exc),
                ) from exc

        if progress:
            progress(
                0.06,
                f"Распознавание речи · {model_name} · {device_name.upper()}",
            )

        while True:
            try:
                result = self._infer(
                    model,
                    audio_path,
                    model_name=model_name,
                    language=language_value,
                    fallback_duration=duration,
                    progress=progress,
                    cancel=cancel,
                    device=device_name,
                    compute_type=compute_type,
                )
                log.info(
                    "Transcribed %.1f min speech with %s on %s: %d segments",
                    result.duration / 60.0,
                    model_name,
                    device_name,
                    len(result.segments),
                )
                if progress:
                    progress(1.0, "Речь распознана")
                return result
            except TranscriptionError:
                raise
            except Exception as exc:
                if device_name != "cpu" and _looks_like_gpu_failure(exc):
                    log.warning(
                        "Whisper inference failed on %s (%s); retrying on CPU",
                        device_name,
                        exc,
                    )
                    if progress:
                        progress(
                            0.07,
                            "GPU-ускорение недоступно, продолжаем на CPU",
                        )
                    device_name, compute_type = "cpu", "int8"
                    try:
                        model = self._load_model(
                            WhisperModel, local_model, device_name, compute_type
                        )
                    except Exception as cpu_exc:
                        raise TranscriptionError(
                            "Не удалось запустить Whisper на CPU.",
                            details=str(cpu_exc),
                        ) from cpu_exc
                    continue
                log.exception("Whisper transcription failed")
                raise TranscriptionError(
                    "Не удалось распознать речь в этом видео.",
                    hint="Попробуйте модель Whisper Small или CPU-режим в настройках.",
                    details=str(exc),
                ) from exc

    def _infer(
        self,
        model,
        audio_path: Path,
        *,
        model_name: str,
        language: str | None,
        fallback_duration: float,
        progress: ProgressCallback | None,
        cancel: Event | None,
        device: str,
        compute_type: str,
    ) -> TranscriptionResult:
        segments_iter, info = model.transcribe(
            str(audio_path),
            language=language,
            task="transcribe",
            beam_size=5,
            best_of=5,
            patience=1.0,
            temperature=0.0,
            vad_filter=True,
            vad_parameters={
                "threshold": 0.45,
                "min_speech_duration_ms": 220,
                "min_silence_duration_ms": 420,
                "speech_pad_ms": 180,
            },
            word_timestamps=True,
            condition_on_previous_text=False,
            without_timestamps=False,
            compression_ratio_threshold=2.4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
        )
        detected_duration = float(
            getattr(info, "duration", 0.0) or fallback_duration or 0.0
        )
        segments: list[TranscriptSegment] = []
        for segment in segments_iter:
            if cancel is not None and cancel.is_set():
                try:
                    segments_iter.close()
                except Exception:
                    pass
                raise TranscriptionError("Распознавание отменено.")
            text = (segment.text or "").strip()
            if not text:
                continue
            words = []
            for word in getattr(segment, "words", None) or []:
                word_text = (word.word or "").strip()
                if not word_text:
                    continue
                words.append(
                    TranscriptWord(
                        start=float(word.start or segment.start),
                        end=float(word.end or segment.end),
                        text=word_text,
                        probability=float(getattr(word, "probability", 1.0) or 1.0),
                    )
                )
            segments.append(
                TranscriptSegment(
                    start=float(segment.start or 0.0),
                    end=float(segment.end or 0.0),
                    text=text,
                    words=words,
                    no_speech_probability=float(
                        getattr(segment, "no_speech_prob", 0.0) or 0.0
                    ),
                )
            )
            if progress and detected_duration > 0:
                fraction = min(1.0, float(segment.end or 0.0) / detected_duration)
                progress(
                    0.06 + 0.92 * fraction,
                    f"Распознано сегментов: {len(segments)}",
                )
        if progress:
            progress(0.99, "Сохраняем транскрипт")
        return TranscriptionResult(
            language=str(getattr(info, "language", language or "unknown")),
            language_probability=float(
                getattr(info, "language_probability", 0.0) or 0.0
            ),
            model=model_name,
            device=device,
            compute_type=compute_type,
            duration=detected_duration,
            segments=segments,
        )

    @staticmethod
    def _load_model(WhisperModel, model_path: Path, device: str, compute_type: str):
        cpu_threads = max(1, min(8, (os.cpu_count() or 4) - 1))
        return WhisperModel(
            str(model_path),
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            num_workers=1,
            download_root=None,
            local_files_only=True,
        )

    def transcribe_video(
        self,
        video_path: str | Path,
        *,
        duration: float = 0.0,
        progress: ProgressCallback | None = None,
        cancel: Event | None = None,
    ) -> TranscriptionResult:
        """Convenience wrapper used by tests and the CLI analyzer."""
        import time as _time

        temp = temp_dir() / f"whisper_{os.getpid()}_{int(_time.time())}.wav"
        try:
            if progress:
                progress(0.0, "Извлекаем аудиодорожку")
            MediaService().extract_audio(video_path, temp)
            return self.transcribe(
                temp,
                duration=duration,
                progress=progress,
                cancel=cancel,
            )
        finally:
            try:
                temp.unlink(missing_ok=True)
            except Exception:
                pass
