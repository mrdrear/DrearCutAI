"""Application bootstrap for the DrearCut AI desktop client."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import traceback

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox

from . import __app_name__, __version__
from . import i18n
from .config import get_settings
from .core.components import ComponentManager
from .core.database import Database
from .core.model_manager import ModelManager
from .errors import friendly_error
from .logging_setup import install_exception_hook, setup_logging
from .paths import ensure_layout, logs_dir
from .ui import theme
from .ui.main_window import MainWindow
from .ui.queue_service import AnalysisQueue

log = logging.getLogger(__name__)


def _windows_app_id() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "MrDrear.DrearCutAI.1"
        )
    except Exception:
        pass


def _install_ui_exception_hook(window: MainWindow) -> None:
    """Show a friendly dialog for unexpected exceptions, keeping details in logs."""
    previous = sys.excepthook
    showing = {"active": False}

    def hook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            previous(exc_type, exc_value, exc_tb)
            return
        log.critical(
            "Uncaught UI exception:\n%s",
            "".join(traceback.format_exception(exc_type, exc_value, exc_tb)),
        )
        if showing["active"]:
            return
        showing["active"] = True

        def present() -> None:
            try:
                title, message, hint = friendly_error(exc_value)
                from .ui.dialogs import ErrorDialog

                ErrorDialog(
                    title,
                    message,
                    hint,
                    "".join(
                        traceback.format_exception(exc_type, exc_value, exc_tb)
                    )[-8000:],
                    window,
                ).exec()
            except Exception:
                log.exception("Could not display the error dialog")
                try:
                    QMessageBox.critical(
                        window,
                        "Ошибка DrearCut AI",
                        "Операция не завершена. Подробности записаны в журнал:\n"
                        + str(logs_dir()),
                    )
                except Exception:
                    pass
            finally:
                showing["active"] = False

        QTimer.singleShot(0, present)

    sys.excepthook = hook


def _first_run_hint(window: MainWindow, models: ModelManager, components: ComponentManager) -> None:
    settings = get_settings()
    ffmpeg_ready = bool(components.ffmpeg_paths())
    llama_ready = bool(components.llama_runtime_paths())
    vlm_ready = bool(
        models.find_any_installed(
            str(settings.get("analysis.vlm_model_id", "qwen3-vl-2b-q4"))
        )
    )
    whisper_ready = any(
        models.whisper_installed(name) for name in ("tiny", "base", "small", "medium", "large-v3")
    )
    missing = [
        label
        for label, ok in (
            ("FFmpeg", ffmpeg_ready),
            ("AI-движок llama.cpp", llama_ready),
            ("Qwen3-VL", vlm_ready),
            ("Whisper", whisper_ready),
        )
        if not ok
    ]
    if not missing:
        window.go_home()
        window._notify(
            "Всё готово",
            "Компоненты и модели на месте. Добавьте видео, чтобы начать.",
            "success",
        )
        return
    window.navigate("models")
    window._notify(
        "Первичная настройка",
        "Не хватает: " + ", ".join(missing) + ". Скачайте компоненты здесь — "
        "это займёт несколько минут и больше не потребуется.",
        "info",
    )


def run(argv: list[str] | None = None) -> int:
    setup_logging()
    install_exception_hook()
    ensure_layout()
    _windows_app_id()

    app_args = list(argv if argv is not None else sys.argv)
    smoke_test = "--smoke-test" in app_args or os.environ.get(
        "DREARCUT_SMOKE_TEST", ""
    ).strip() in ("1", "true", "yes")
    app_args = [arg for arg in app_args if arg != "--smoke-test"]

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(app_args)
    app.setApplicationName(__app_name__)
    app.setApplicationDisplayName(__app_name__)
    app.setApplicationVersion(__version__)
    app.setOrganizationName("Mr Drear")
    app.setOrganizationDomain("mrdrear.local")
    i18n.configure(get_settings().get("ui.language", "ru"))
    theme.apply_theme(app)
    i18n.install_qt(app)

    log.info("Starting DrearCut AI %s", __version__)
    try:
        db = Database()
        models = ModelManager()
        components = ComponentManager()
        queue = AnalysisQueue(db)
        window = MainWindow(db, models, components, queue)
    except Exception:
        log.exception("Fatal error during application startup")
        QMessageBox.critical(
            None,
            "DrearCut AI не запустился",
            "При запуске произошла ошибка. Журнал приложения сохранён в:\n"
            f"{logs_dir()}",
        )
        return 1

    _install_ui_exception_hook(window)
    window.show()
    queue.start()
    if smoke_test:
        _run_smoke_test(app, window, queue)
    else:
        QTimer.singleShot(450, lambda: _first_run_hint(window, models, components))

    exit_code = app.exec()
    try:
        queue.shutdown(3.0)
    except Exception:
        log.debug("Queue shutdown after exit failed", exc_info=True)
    log.info("DrearCut AI closed with code %s", exit_code)
    return int(exit_code)


def _run_smoke_test(app: QApplication, window: MainWindow, queue: AnalysisQueue) -> None:
    """Headless self-check used by the Windows build pipeline."""

    def check() -> None:
        try:
            for key in ("home", "projects", "queue", "models", "settings", "home"):
                window.navigate(key)
            if window.stack.count() < 6:
                raise RuntimeError("Not all main pages were created")
            summary = window.models_page.models.installed_summary()
            installed_models = sum(
                1 for group in summary.values() for item in group if item["installed"]
            )
            components = window.models_page.components.status()
            ffmpeg_ready = bool(components["ffmpeg"]["installed"])
            llama_ready = bool(components["llama"]["installed"])
            ytdlp_ready = bool(components.get("ytdlp", {}).get("installed"))
            cuda_info = components.get("cuda", {})
            cuda_ready = bool(cuda_info.get("runtime_ready"))
            preferred = str(components.get("llama", {}).get("preferred") or "")
            try:
                from .core.transcription import TranscriptionService

                whisper_device, whisper_compute = TranscriptionService().resolve_device("auto")
            except Exception:
                log.debug("Smoke test: Whisper device probe failed", exc_info=True)
                whisper_device, whisper_compute = "error", ""
            gpu_fields = "gpu=skipped"
            if os.environ.get("DREARCUT_SMOKE_GPU", "").strip().lower() in (
                "1",
                "true",
                "yes",
            ):
                gpu_fields = _smoke_gpu_check(window.models_page.models)
            cover_fields = "cover=skipped"
            try:
                import tempfile
                from pathlib import Path

                import numpy as np

                from .core.content import make_cover

                cover_target = Path(tempfile.gettempdir()) / "drearcut_smoke_cover.jpg"
                make_cover(
                    np.zeros((120, 80, 3), dtype=np.uint8),
                    cover_target,
                    title="Проверка обложки",
                    handle="smoke",
                )
                if not cover_target.is_file() or cover_target.stat().st_size < 500:
                    raise RuntimeError("Cover smoke test did not write an image")
                cover_target.unlink(missing_ok=True)
                cover_fields = "cover=1"
            except Exception as exc:
                log.exception("Smoke test: cover generation failed")
                raise RuntimeError("Cover smoke test failed") from exc
            summary_line = (
                f"pages={window.stack.count()} models={len(window.models_page._cards)} "
                f"queue_jobs={len(queue.jobs())} installed_models={installed_models} "
                f"ffmpeg={int(ffmpeg_ready)} llama={int(llama_ready)} "
                f"ytdlp={int(ytdlp_ready)} cuda_runtime={int(cuda_ready)} "
                f"cuda_variant={cuda_info.get('variant', '')} preferred={preferred} "
                f"whisper={whisper_device}/{whisper_compute} {gpu_fields} {cover_fields}"
            )
            log.info("SMOKE TEST OK: %s", summary_line)
            target = os.environ.get("DREARCUT_SMOKE_OUTPUT", "").strip()
            if target:
                from pathlib import Path

                Path(target).write_text(
                    "SMOKE TEST OK\n" + summary_line.replace(" ", "\n") + "\n",
                    encoding="utf-8",
                )
            app.exit(0)
        except Exception:
            log.exception("SMOKE TEST FAILED")
            target = os.environ.get("DREARCUT_SMOKE_OUTPUT", "").strip()
            if target:
                from pathlib import Path

                Path(target).write_text("SMOKE TEST FAILED\n", encoding="utf-8")
            app.exit(2)

    QTimer.singleShot(1500, check)


def _smoke_gpu_check(models: ModelManager) -> str:
    """Optional GPU self-check: launches llama-server and runs a tiny chat."""

    from .core.llm_engine import LlamaEngine

    installed = models.find_any_installed()
    if not installed:
        raise RuntimeError("GPU smoke test requested, but no VLM model is installed")
    model_id, _model_path, _mmproj = installed
    engine = LlamaEngine()
    try:
        engine.ensure_started(model_id)
        status = engine.status()
        reply = engine.chat(
            [{"role": "user", "content": "Reply with exactly: GPU ready"}],
            max_tokens=16,
            temperature=0.1,
        )
        if not reply.strip():
            raise RuntimeError("GPU smoke chat returned an empty reply")
        log.info(
            "SMOKE GPU: backend=%s ngl=%s/%s active=%s variant=%s reply=%r",
            status["backend"],
            status["gpu_layers_offloaded"],
            status["gpu_layers_total"],
            status["gpu_active"],
            status["runtime_variant"],
            reply[:120],
        )
        return (
            f"gpu_backend={status['backend']} "
            f"gpu_ngl={status['gpu_layers_offloaded']}/{status['gpu_layers_total']} "
            f"gpu_active={int(status['gpu_active'])} "
            f"gpu_variant={status['runtime_variant']} "
            f"{_smoke_whisper_check(models)}"
        )
    finally:
        engine.stop()


def _smoke_whisper_check(models: ModelManager) -> str:
    """Runs a tiny Whisper transcription so the packaged CUDA path is exercised."""

    import math
    import struct
    import tempfile
    import wave
    from pathlib import Path

    from .core.transcription import TranscriptionService

    service = TranscriptionService(models)
    model_name = str(get_settings().get("analysis.whisper_model", "small"))
    if not service.available(model_name):
        return "whisper_gpu=skipped"
    path = Path(tempfile.gettempdir()) / "drearcut_smoke_whisper.wav"
    try:
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            frames = bytearray()
            for index in range(24000):
                value = int(6000 * math.sin(2 * math.pi * 440 * index / 16000))
                frames += struct.pack("<h", value)
            handle.writeframes(bytes(frames))
        result = service.transcribe(
            path, duration=1.5, model_name=model_name, language="ru"
        )
    finally:
        try:
            path.unlink()
        except OSError:
            pass
    log.info(
        "SMOKE WHISPER: device=%s language=%s segments=%s",
        result.device,
        result.language,
        len(result.segments),
    )
    return f"whisper_gpu={result.device}"
