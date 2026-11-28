"""Capture documentation screenshots of the main pages.

Run from the repository root:

    python scripts/dev/capture_screenshots.py

The window is rendered with the native Windows platform plugin (so text uses
system fonts) but is never shown on screen. Results go to ``docs/screenshots``.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from drearcut import i18n  # noqa: E402
from drearcut.config import get_settings  # noqa: E402
from drearcut.core.components import ComponentManager  # noqa: E402
from drearcut.core.database import Database  # noqa: E402
from drearcut.core.model_manager import ModelManager  # noqa: E402
from drearcut.paths import data_root, ensure_layout  # noqa: E402
from drearcut.core.subtitles import SubtitleCue  # noqa: E402
from drearcut.core.models import (  # noqa: E402
    AudioEvent,
    TranscriptSegment,
    TranscriptWord,
    TranscriptionResult,
)
from drearcut.ui import theme  # noqa: E402
from drearcut.ui.cleanup_dialog import CleanupDialog  # noqa: E402
from drearcut.ui.dialogs import ClipEditorDialog, ExportDialog  # noqa: E402
from drearcut.ui.main_window import MainWindow  # noqa: E402
from drearcut.ui.queue_service import AnalysisQueue  # noqa: E402
from drearcut.ui.subtitle_editor import SubtitleEditorDialog  # noqa: E402


def capture(window: QWidget, target: Path, name: str) -> None:
    QTest.qWait(450)
    pixmap = window.grab()
    path = target / f"{name}.png"
    pixmap.save(str(path), "PNG")
    print(f"saved {path} ({pixmap.width()}x{pixmap.height()})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lang",
        choices=("ru", "en"),
        default="ru",
        help="Interface language for the screenshots.",
    )
    args = parser.parse_args()

    ensure_layout()
    settings = get_settings()
    original_language = settings.get("ui.language", "ru")
    if args.lang == "en":
        settings.set("ui.language", "en", save=False)
    i18n.configure(args.lang)
    app = QApplication([sys.argv[0]])
    app.setApplicationName("DrearCut AI")
    theme.apply_theme(app)
    i18n.install_qt(app)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        # Work on a copy so documentation screenshots never expose real paths
        # and never modify the user's projects.
        source_db = data_root() / "drearcut.db"
        db_path = Path(tmp) / "drearcut.db"
        if source_db.is_file():
            src = sqlite3.connect(source_db)
            dst = sqlite3.connect(db_path)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
        db = Database(db_path)
        with db.connection() as conn:
            conn.execute(
                "UPDATE projects SET name=?, source_path=? WHERE id IN "
                "(SELECT id FROM projects ORDER BY updated_at DESC LIMIT 1)",
                ("Подкаст «Технологии» — выпуск 12", "C:\\Video\\podcast_12.mp4"),
            )

        window = MainWindow(
            db, ModelManager(), ComponentManager(), AnalysisQueue(db)
        )
        window.setAttribute(Qt.WA_DontShowOnScreen, True)
        window.resize(1440, 900)
        window.show()
        QTest.qWait(400)

        target = ROOT / "docs" / "screenshots"
        if args.lang == "en":
            target = target / "en"
        target.mkdir(parents=True, exist_ok=True)

        for key in ("home", "projects", "models", "settings"):
            window.navigate(key)
            capture(window, target, key)

        projects = db.list_projects()
        if projects:
            project = projects[0]
            window.open_project(project.id)
            # Let the “source file missing” toast fade out for a clean shot.
            QTest.qWait(4800)
            capture(window, target, "project")

            clips = db.list_clips(project.id)
            if clips:
                editor = ClipEditorDialog(db, project, clips[0], window)
                editor.setAttribute(Qt.WA_DontShowOnScreen, True)
                editor.show()
                QTest.qWait(600)
                capture(editor, target, "clip_editor")

                start = editor.start_spin.value()
                end = editor.end_spin.value()
                cues = editor._auto_cues(start, end) or [
                    SubtitleCue(0.4, 2.4, "Этот момент стоит показать целиком"),
                    SubtitleCue(3.0, 5.2, "Здесь начинается самое интересное"),
                    SubtitleCue(6.1, 8.0, "Смотрите, как меняется история"),
                ]
                subtitles = SubtitleEditorDialog(
                    cues,
                    max(0.5, end - start),
                    auto_cues=cues,
                    parent=editor,
                )
                subtitles.setAttribute(Qt.WA_DontShowOnScreen, True)
                subtitles.show()
                capture(subtitles, target, "subtitle_editor")
                subtitles.done(0)
                QTest.qWait(150)

                cleanup_words = [
                    TranscriptWord(0.4, 0.7, "Ну"),
                    TranscriptWord(0.8, 1.1, "вот"),
                    TranscriptWord(1.2, 2.6, "этот момент стоит показать"),
                    TranscriptWord(3.1, 4.2, "целиком"),
                    TranscriptWord(6.5, 7.0, "короче"),
                    TranscriptWord(7.2, 9.1, "здесь начинается самое интересное"),
                    TranscriptWord(9.4, 10.0, "как"),
                    TranscriptWord(10.1, 10.5, "бы"),
                    TranscriptWord(10.8, 13.0, "смотрите как меняется история"),
                    TranscriptWord(15.0, 17.4, "финальный вывод выпуска"),
                ]
                cleanup = CleanupDialog(
                    TranscriptionResult(
                        segments=[
                            TranscriptSegment(
                                start=0.0,
                                end=18.0,
                                text="Ну вот этот момент стоит показать целиком",
                                words=cleanup_words,
                            )
                        ]
                    ),
                    [
                        AudioEvent(start=4.6, end=6.2, kind="silence"),
                        AudioEvent(start=13.2, end=14.8, kind="silence"),
                    ],
                    0.0,
                    22.0,
                    parent=editor,
                )
                cleanup.setAttribute(Qt.WA_DontShowOnScreen, True)
                cleanup.show()
                capture(cleanup, target, "cleanup")
                cleanup.done(0)
                QTest.qWait(150)
                editor.done(0)
                QTest.qWait(200)

                export = ExportDialog(
                    get_settings(), project, clips, parent=window
                )
                export.setAttribute(Qt.WA_DontShowOnScreen, True)
                export.show()
                capture(export, target, "export")
                export.done(0)
                QTest.qWait(150)

        window.close()

    if settings.get("ui.language", "ru") != original_language:
        settings.set("ui.language", original_language)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
