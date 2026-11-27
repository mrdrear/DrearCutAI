"""Rotating local logs and crash reporting for the desktop app."""

from __future__ import annotations

import logging
import logging.handlers
import sys
import traceback
from datetime import datetime
from pathlib import Path

from .paths import logs_dir


LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


class _SafeStreamHandler(logging.StreamHandler):
    """Console handler that survives a missing/disabled console in windowed builds."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if sys.stderr is None:
                return
            super().emit(record)
        except Exception:
            pass


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    root = logging.getLogger()
    if getattr(root, "_drearcut_configured", False):
        return logging.getLogger("drearcut")

    root.setLevel(level)
    log_file = logs_dir() / "drearcut.log"
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=8 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    file_handler.setLevel(logging.DEBUG)
    root.addHandler(file_handler)

    console = _SafeStreamHandler()
    console.setFormatter(logging.Formatter(LOG_FORMAT))
    console.setLevel(logging.INFO)
    root.addHandler(console)

    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    root._drearcut_configured = True  # type: ignore[attr-defined]
    logging.getLogger("drearcut").info(
        "DrearCut AI logging started — %s", datetime.now().isoformat(timespec="seconds")
    )
    return logging.getLogger("drearcut")


def install_exception_hook() -> None:
    """Log uncaught exceptions; the Qt event loop shows a friendly dialog too."""
    previous = sys.excepthook

    def hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            previous(exc_type, exc_value, exc_tb)
            return
        logging.getLogger("drearcut.crash").critical(
            "Uncaught exception:\n%s",
            "".join(traceback.format_exception(exc_type, exc_value, exc_tb)),
        )
        try:
            previous(exc_type, exc_value, exc_tb)
        except Exception:
            pass

    sys.excepthook = hook


def log_path() -> Path:
    return logs_dir() / "drearcut.log"
