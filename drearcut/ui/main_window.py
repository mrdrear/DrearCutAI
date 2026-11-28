"""Main application window and cross-page workflows."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..config import get_settings
from ..core.components import ComponentManager
from ..core.database import Database
from ..core.hardware import detect_hardware
from ..core.link_import import LinkVideoInfo
from ..core.model_manager import ModelManager
from ..core.models import ClipRecord, ExportOptions, ProjectRecord, clip_count_text
from ..errors import friendly_error
from ..paths import find_ffmpeg
from . import theme
from .dialogs import (
    AnalysisDialog,
    ClipEditorDialog,
    ConfirmDialog,
    ExportDialog,
    ExportHistoryDialog,
    LinkImportDialog,
    TaskProgressDialog,
    VideoPlayerDialog,
    show_error,
)
from .pages.home import HomePage
from .pages.models_page import ModelsPage
from .pages.project_detail import ProjectDetailPage
from .pages.projects import ProjectsPage
from .pages.queue_page import QueuePage
from .pages.settings_page import SettingsPage
from .queue_service import AnalysisQueue
from .widgets import Toast, format_bytes
from .workers import (
    ExportTask,
    FunctionTask,
    LinkDownloadTask,
    LinkProbeTask,
    PreviewTask,
    import_projects,
)

log = logging.getLogger(__name__)

NAV_ITEMS = (
    ("home", "⌂", "Главная"),
    ("projects", "▤", "Проекты"),
    ("queue", "≡", "Очередь"),
    ("models", "◆", "AI и модели"),
    ("settings", "⚙", "Настройки"),
)


class MainWindow(QMainWindow):
    def __init__(
        self,
        db: Database,
        models: ModelManager,
        components: ComponentManager,
        queue: AnalysisQueue,
        parent=None,
    ):
        super().__init__(parent)
        self.db = db
        self.models = models
        self.components = components
        self.queue = queue
        self.settings = get_settings()
        self.setWindowTitle("DrearCut AI by Mr Drear")
        self.setWindowIcon(theme.app_icon())
        self.setMinimumSize(1180, 760)
        self.resize(
            int(self.settings.get("ui.window_width", 1560)),
            int(self.settings.get("ui.window_height", 960)),
        )
        if self.settings.get("ui.maximized"):
            self.showMaximized()

        self._nav_buttons: dict[str, QPushButton] = {}
        self._players: list[VideoPlayerDialog] = []
        self._link_probe_task = None
        self._link_download_task = None
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(450)
        self._refresh_timer.timeout.connect(self._refresh_views)

        root = QWidget()
        root.setObjectName("appRoot")
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        layout.addWidget(self._build_sidebar())

        self.stack = QStackedWidget()
        self.stack.setObjectName("pageRoot")
        layout.addWidget(self.stack, 1)

        self.home_page = HomePage(db, models, queue)
        self.projects_page = ProjectsPage(db, queue)
        self.detail_page = ProjectDetailPage(db, queue)
        self.queue_page = QueuePage(db, queue)
        self.models_page = ModelsPage(models, components)
        self.settings_page = SettingsPage(db, models, components)

        self._pages = {
            "home": self.home_page,
            "projects": self.projects_page,
            "detail": self.detail_page,
            "queue": self.queue_page,
            "models": self.models_page,
            "settings": self.settings_page,
        }
        for page in self._pages.values():
            self.stack.addWidget(page)

        self.toast = Toast(root)
        self._wire_pages()
        self._wire_queue()
        self._refresh_sidebar_status()
        self.go_home()

        self.statusBar().showMessage("Локальный режим · видео не покидает компьютер")
        self.statusBar().setSizeGripEnabled(False)
        version = QLabel(f"DrearCut AI {__version__}")
        version.setObjectName("tinyMuted")
        self.statusBar().addPermanentWidget(version)

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------
    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(238)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(16, 22, 16, 16)
        layout.setSpacing(5)

        brand = QHBoxLayout()
        brand.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(theme.app_icon().pixmap(44, 44))
        logo.setFixedSize(44, 44)
        brand.addWidget(logo)
        brand_text = QVBoxLayout()
        brand_text.setSpacing(1)
        title = QLabel("DrearCut AI")
        title.setObjectName("brandTitle")
        brand_text.addWidget(title)
        subtitle = QLabel("BY MR DREAR")
        subtitle.setObjectName("brandSubtitle")
        brand_text.addWidget(subtitle)
        brand.addLayout(brand_text, 1)
        layout.addLayout(brand)
        layout.addSpacing(22)

        caption = QLabel("РАБОЧЕЕ ПРОСТРАНСТВО")
        caption.setObjectName("sectionCaption")
        layout.addWidget(caption)
        layout.addSpacing(2)

        group = QButtonGroup(self)
        group.setExclusive(True)
        for key, glyph, label in NAV_ITEMS:
            button = QPushButton(f"  {glyph}    {label}")
            button.setObjectName("navButton")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.setMinimumHeight(42)
            button.clicked.connect(lambda checked=False, k=key: self.navigate(k))
            group.addButton(button)
            layout.addWidget(button)
            self._nav_buttons[key] = button
        layout.addSpacing(18)

        caption2 = QLabel("ИНСТРУМЕНТЫ")
        caption2.setObjectName("sectionCaption")
        layout.addWidget(caption2)
        layout.addSpacing(2)
        analyze_button = QPushButton("  ✦    Новый анализ")
        analyze_button.setObjectName("navButton")
        analyze_button.setCursor(Qt.PointingHandCursor)
        analyze_button.setMinimumHeight(42)
        analyze_button.clicked.connect(self._new_analysis)
        layout.addWidget(analyze_button)

        layout.addStretch(1)

        footer = QFrame()
        footer.setObjectName("sidebarFooter")
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(12, 10, 12, 10)
        footer_layout.setSpacing(4)
        self.sidebar_status = QLabel("Проверка компонентов…")
        self.sidebar_status.setObjectName("tinyMuted")
        self.sidebar_status.setWordWrap(True)
        footer_layout.addWidget(self.sidebar_status)
        self.sidebar_detail = QLabel("")
        self.sidebar_detail.setObjectName("tinyMuted")
        self.sidebar_detail.setWordWrap(True)
        footer_layout.addWidget(self.sidebar_detail)
        layout.addWidget(footer)
        return sidebar

    def _refresh_sidebar_status(self) -> None:
        ffmpeg = find_ffmpeg()
        vlm = self.models.find_any_installed(
            str(self.settings.get("analysis.vlm_model_id", "qwen3-vl-2b-q4"))
        )
        components_ready = bool(ffmpeg) and bool(self.components.llama_runtime_paths())
        models_ready = bool(vlm)
        if components_ready and models_ready:
            self.sidebar_status.setText("●  Всё готово к работе")
            self.sidebar_status.setStyleSheet(f"color: {theme.SUCCESS};")
            self.sidebar_detail.setText("Локальный режим · интернет не нужен")
        elif components_ready:
            self.sidebar_status.setText("●  Не хватает AI-модели")
            self.sidebar_status.setStyleSheet(f"color: {theme.WARNING};")
            self.sidebar_detail.setText("Откройте «AI и модели», чтобы скачать")
        else:
            self.sidebar_status.setText("●  Требуется первичная настройка")
            self.sidebar_status.setStyleSheet(f"color: {theme.WARNING};")
            self.sidebar_detail.setText("FFmpeg, движок и модели — в разделе «AI и модели»")

    # ------------------------------------------------------------------
    # Wiring
    # ------------------------------------------------------------------
    def _wire_pages(self) -> None:
        self.home_page.filesSelected.connect(self._import_files)
        self.home_page.linkRequested.connect(self._import_link)
        self.home_page.openProject.connect(self.open_project)
        self.home_page.openModels.connect(lambda: self.navigate("models"))
        self.home_page.openSettings.connect(lambda: self.navigate("settings"))
        self.home_page.openQueue.connect(lambda: self.navigate("queue"))
        self.home_page.openProjects.connect(lambda: self.navigate("projects"))
        self.home_page.notify.connect(self._notify)

        self.projects_page.openProject.connect(self.open_project)
        self.projects_page.addFilesRequested.connect(self._import_files)
        self.projects_page.linkRequested.connect(self._import_link)
        self.projects_page.analyzeRequested.connect(self._analyze_project)
        self.projects_page.notify.connect(self._notify)

        self.detail_page.backRequested.connect(lambda: self.navigate("projects"))
        self.detail_page.analyzeRequested.connect(self._analyze_project)
        self.detail_page.editClipRequested.connect(self._edit_clip)
        self.detail_page.exportClipRequested.connect(self._export_clips)
        self.detail_page.previewClipRequested.connect(self._preview_clip)
        self.detail_page.openExportRequested.connect(self._show_export_history)
        self.detail_page.notify.connect(self._notify)

        self.queue_page.openProject.connect(self.open_project)
        self.queue_page.notify.connect(self._notify)
        self.queue_page.errorRaised.connect(self._show_error_dialog)

        self.models_page.notify.connect(self._notify)
        self.models_page.changed.connect(self._configuration_changed)

        self.settings_page.notify.connect(self._notify)
        self.settings_page.settingsChanged.connect(self._settings_changed)

        for page in (self.home_page, self.projects_page):
            page.notify.connect(self._notify)

    def _wire_queue(self) -> None:
        self.queue.progress.connect(self.home_page.on_progress)
        self.queue.progress.connect(self.detail_page.on_progress)
        self.queue.jobChanged.connect(self.queue_page._job_changed)
        self.queue.projectChanged.connect(self._project_changed)
        self.queue.stateChanged.connect(self._queue_state_changed)
        self.queue.errorRaised.connect(self._show_error_dialog)

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------
    def navigate(self, key: str) -> None:
        page = self._pages.get(key)
        if page is None:
            return
        self.stack.setCurrentWidget(page)
        active_nav = "projects" if key == "detail" else key
        for nav_key, button in self._nav_buttons.items():
            button.setChecked(nav_key == active_nav)
        if key in ("home", "projects", "queue", "models", "settings"):
            if hasattr(page, "refresh"):
                page.refresh()
        if key == "projects":
            self.projects_page.refresh()
        if key == "models":
            self.models_page.refresh()
        if key == "queue":
            self.queue_page.refresh()
        self._refresh_sidebar_status()
        self.toast.reposition()

    def go_home(self) -> None:
        self.navigate("home")

    def open_project(self, project_id: str) -> None:
        project = self.db.get_project(project_id)
        if project is None:
            self._notify("Проект не найден", "Возможно, он был удалён.", "warning")
            return
        if project.media_missing:
            self._notify(
                "Исходный файл недоступен",
                "Видео было перемещено или удалено. Верните файл по прежнему пути, "
                "чтобы продолжить работу.",
                "warning",
            )
        self.detail_page.load(project_id)
        self.stack.setCurrentWidget(self.detail_page)
        for key, button in self._nav_buttons.items():
            button.setChecked(key == "projects")

    def _new_analysis(self) -> None:
        projects = [
            project
            for project in self.db.list_projects(limit=200)
            if project.status in ("new", "error", "paused") and not project.media_missing
        ]
        if not projects:
            self._notify(
                "Нет видео для анализа",
                "Добавьте видеофайл на главной странице.",
                "info",
            )
            self.navigate("home")
            return
        self._analyze_project(projects[0].id)

    # ------------------------------------------------------------------
    # Import
    # ------------------------------------------------------------------
    def _import_files(self, paths: list[str]) -> None:
        if not paths:
            return
        dialog = TaskProgressDialog(
            "Добавление видео",
            "Проверяем файлы и создаём проекты…",
            cancelable=False,
            parent=self,
        )
        preset_id = str(self.settings.get("export.preset_id", "tiktok"))

        def run(emit):
            return import_projects(
                self.db, paths, preset_id=preset_id, progress=emit
            )

        task = FunctionTask(run, parent=self)
        task.progress.connect(dialog.update_progress)
        task.succeeded.connect(lambda result: self._import_finished(result, dialog))
        task.failed.connect(
            lambda t, m, h, d: (
                dialog.finish(),
                self._show_error_dialog(t, m, h, d),
            )
        )
        task.finished.connect(dialog.finish)
        dialog.show()
        task.start()

    # ------------------------------------------------------------------
    # Import by link
    # ------------------------------------------------------------------
    def _import_link(self) -> None:
        ready = False
        try:
            ready = bool(self.components.ytdlp_path()) and self.components.ytdlp_ready()
        except Exception:
            log.debug("Could not check yt-dlp component", exc_info=True)
        if not ready:
            dialog = ConfirmDialog(
                "Нужен загрузчик по ссылке",
                "Чтобы скачивать видео с YouTube, VK Видео, Rutube и других сервисов, "
                "установите компонент «Загрузчик по ссылке» (около 24 МБ). "
                "Он скачивается один раз и работает локально.",
                "Открыть AI и модели",
                parent=self,
            )
            if dialog.exec() == ConfirmDialog.Accepted:
                self.navigate("models")
                self._notify(
                    "Установите компонент",
                    "В разделе «Компоненты» нажмите «Скачать» напротив загрузчика по ссылке.",
                    "info",
                )
            return

        dialog = LinkImportDialog(self.settings, self.components, parent=self)
        dialog.probeRequested.connect(lambda url: self._probe_link(dialog, url))
        dialog.openModelsRequested.connect(self._open_models_for_links)
        if dialog.exec() != LinkImportDialog.Accepted:
            return
        payload = dialog.payload()
        url = str(payload.get("url") or "")
        info = payload.get("info")
        if not url:
            return
        progress = TaskProgressDialog(
            "Загрузка видео",
            "Готовим загрузку по ссылке…",
            cancelable=True,
            parent=self,
        )
        task = LinkDownloadTask(
            url,
            max_height=int(payload.get("max_height", 1080) or 0),
            info=info if isinstance(info, LinkVideoInfo) else None,
            parent=self,
        )
        self._link_download_task = task
        progress.cancelRequested.connect(task.cancel)
        state = {"finished": False}

        def on_success(result) -> None:
            state["finished"] = True
            progress.finish()
            if not isinstance(result, dict):
                self._show_error_dialog(
                    "Видео не добавлено",
                    "Загрузчик не вернул путь к файлу.",
                    "Повторите попытку.",
                    repr(result),
                )
                return
            path = str(result.get("path") or "")
            if not path or not Path(path).is_file():
                self._show_error_dialog(
                    "Видео не добавлено",
                    "Скачанный файл не найден на диске.",
                    "Проверьте свободное место и повторите попытку.",
                    path,
                )
                return
            title = str(result.get("title") or Path(path).stem)
            size = int(result.get("bytes") or 0)
            detail = title + (f" · {format_bytes(size)}" if size > 0 else "")
            self._notify("Видео скачано", detail, "success")
            self._import_files([path])

        def on_failed(t: str, m: str, h: str, d: str) -> None:
            state["finished"] = True
            progress.finish()
            self._show_error_dialog(t, m, h, d)

        def on_finished() -> None:
            if self._link_download_task is task:
                self._link_download_task = None
            if not state["finished"]:
                progress.finish()
                self._notify(
                    "Загрузка отменена",
                    "Видео не добавлено. Ссылку можно вставить заново.",
                    "info",
                )

        task.progress.connect(progress.update_progress)
        task.succeeded.connect(on_success)
        task.failed.connect(on_failed)
        task.finished.connect(on_finished)
        progress.show()
        task.start()

    def _probe_link(self, dialog: LinkImportDialog, url: str) -> None:
        task = LinkProbeTask(url, parent=self)
        self._link_probe_task = task

        def on_success(info) -> None:
            if dialog.isVisible():
                dialog.set_probe_result(info)

        def on_failed(t: str, m: str, h: str, d: str) -> None:
            if dialog.isVisible():
                dialog.set_probe_error(t, m)

        def on_finished() -> None:
            if self._link_probe_task is task:
                self._link_probe_task = None

        task.succeeded.connect(on_success)
        task.failed.connect(on_failed)
        task.finished.connect(on_finished)
        task.start()

    def _open_models_for_links(self) -> None:
        self.navigate("models")
        self._notify(
            "Компоненты",
            "Установите «Загрузчик по ссылке», чтобы скачивать видео с YouTube и VK.",
            "info",
        )

    def _import_finished(self, result: dict, dialog: TaskProgressDialog) -> None:
        dialog.finish()
        projects: list[ProjectRecord] = result.get("projects", [])
        errors: list[tuple[str, str]] = result.get("errors", [])
        self._refresh_views()
        self._refresh_sidebar_status()
        if not projects:
            message = "\n".join(f"{name}: {error}" for name, error in errors[:5])
            self._show_error_dialog(
                "Видео не добавлены",
                message or "Не удалось прочитать выбранные файлы.",
                "Проверьте, что файлы не повреждены и доступны для чтения.",
                "",
            )
            return
        if errors:
            self._notify(
                "Часть файлов пропущена",
                "\n".join(f"{name}: {error}" for name, error in errors[:3]),
                "warning",
            )
        self.navigate("home" if len(projects) == 1 else "queue")
        QTimer.singleShot(
            350, lambda: self._offer_analysis_after_import(projects)
        )

    def _offer_analysis_after_import(self, projects: list[ProjectRecord]) -> None:
        first = projects[0]
        dialog = AnalysisDialog(
            self.settings,
            self.models,
            first,
            batch_count=len(projects),
            parent=self,
        )
        if dialog.exec() != AnalysisDialog.Accepted:
            self._notify(
                "Видео добавлены",
                "Анализ можно запустить в любой момент из проекта.",
                "success",
            )
            return
        payload = dialog.payload()
        self._persist_analysis_preferences(payload)
        started = 0
        for project in projects:
            job = self.queue.enqueue(project.id, dict(payload))
            if job is not None:
                started += 1
        self._refresh_views()
        self.navigate("queue")
        self._notify(
            "Анализ запущен",
            f"В очередь добавлено: {started}. Можно наблюдать за прогрессом здесь.",
            "success",
        )

    # ------------------------------------------------------------------
    # Analysis
    # ------------------------------------------------------------------
    def _analyze_project(self, project_id: str) -> None:
        project = self.db.get_project(project_id)
        if project is None:
            return
        if project.media_missing:
            self._show_error_dialog(
                "Видео недоступно",
                "Исходный файл этого проекта не найден на диске.",
                "Верните файл по прежнему пути или создайте новый проект.",
                project.source_path,
            )
            return
        dialog = AnalysisDialog(self.settings, self.models, project, parent=self)
        if dialog.exec() != AnalysisDialog.Accepted:
            return
        payload = dialog.payload()
        self._persist_analysis_preferences(payload)
        job = self.queue.enqueue(project.id, payload)
        if job is None:
            self._notify("Не удалось поставить задачу", "Проект не найден.", "danger")
            return
        self.open_project(project.id)
        self._notify(
            "Задача добавлена",
            "Анализ начнётся автоматически. Прогресс виден на странице проекта.",
            "success",
        )

    def _persist_analysis_preferences(self, payload: dict) -> None:
        try:
            self.settings.update(
                {
                    "analysis": {
                        "vlm_model_id": payload.get("model_id"),
                        "whisper_model": payload.get("whisper_model"),
                        "language": payload.get("language"),
                        "max_candidates": payload.get("max_windows"),
                        "min_clip_seconds": payload.get("min_clip_seconds"),
                        "max_clip_seconds": payload.get("max_clip_seconds"),
                        "preferred_clip_seconds": payload.get("preferred_seconds"),
                        "analyze_with_vlm": payload.get("use_vlm"),
                        "allow_signal_fallback": payload.get("allow_signal_fallback"),
                    }
                }
            )
        except Exception:
            log.debug("Could not persist analysis preferences", exc_info=True)

    # ------------------------------------------------------------------
    # Clip editor / preview / export
    # ------------------------------------------------------------------
    def _edit_clip(self, project_id: str, clip_id: str) -> None:
        project = self.db.get_project(project_id)
        clip = self.db.get_clip(clip_id)
        if project is None or clip is None:
            self._notify("Клип не найден", "Обновите список клипов.", "warning")
            return
        dialog = ClipEditorDialog(self.db, project, clip, self)
        dialog.previewRequested.connect(
            lambda edited: self._preview_clip_object(project, edited)
        )
        dialog.exportRequested.connect(
            lambda edited: self._export_clip_objects(project, [edited])
        )

        def saved(_clip) -> None:
            self.detail_page.refresh()
            self.home_page.refresh()

        dialog.saved.connect(saved)
        dialog.exec()

    def _preview_clip(self, project_id: str, clip_id: str) -> None:
        project = self.db.get_project(project_id)
        clip = self.db.get_clip(clip_id)
        if project is None or clip is None:
            return
        self._preview_clip_object(project, clip)

    def _preview_clip_object(self, project: ProjectRecord, clip: ClipRecord) -> None:
        options = self._default_export_options(project)
        dialog = TaskProgressDialog(
            "Предпросмотр клипа",
            "Рендерим вертикальный фрагмент 540×960…",
            cancelable=True,
            parent=self,
        )
        task = PreviewTask(self.db, project, clip, options, parent=self)
        dialog.cancelRequested.connect(task.cancel)

        def on_success(path) -> None:
            dialog.finish()
            player = VideoPlayerDialog(
                path,
                f"Предпросмотр · {clip.title or 'клип'}",
                self,
            )
            player.setAttribute(Qt.WA_DeleteOnClose, True)
            self._players = [p for p in self._players if p.isVisible()]
            self._players.append(player)
            player.show()
            player.raise_()

        task.progress.connect(dialog.update_progress)
        task.succeeded.connect(on_success)
        task.failed.connect(
            lambda t, m, h, d: (
                dialog.finish(),
                self._show_error_dialog(t, m, h, d),
            )
        )
        task.finished.connect(dialog.finish)
        dialog.show()
        task.start()

    def _export_clips(self, project_id: str, clip_id: str) -> None:
        project = self.db.get_project(project_id)
        if project is None:
            return
        if clip_id:
            clip = self.db.get_clip(clip_id)
            clips = [clip] if clip else []
        else:
            clips = self.db.list_clips(project_id, order="score")
        if not clips:
            self._notify("Нет клипов", "Сначала выполните анализ проекта.", "warning")
            return
        self._export_clip_objects(project, [c for c in clips if c is not None])

    def _export_clip_objects(self, project: ProjectRecord, clips: list[ClipRecord]) -> None:
        dialog = ExportDialog(self.settings, project, clips, parent=self)
        if dialog.exec() != ExportDialog.Accepted:
            return
        options = dialog.export_options()
        self._remember_export_options(options)
        progress = TaskProgressDialog(
            "Экспорт клипов",
            f"Готовим к экспорту: {clip_count_text(len(clips))}…",
            cancelable=True,
            parent=self,
        )
        task = ExportTask(self.db, project, clips, options, parent=self)
        progress.cancelRequested.connect(task.cancel)
        state = {"finished": False}

        def on_progress(payload: dict) -> None:
            if isinstance(payload, dict) and payload.get("clip_count"):
                progress.detail.setText(
                    f"Клип {int(payload.get('clip_index', 0)) + 1} "
                    f"из {int(payload['clip_count'])}"
                )
            progress.update_progress(payload)

        def on_success(result) -> None:
            state["finished"] = True
            progress.finish()
            self.detail_page.refresh()
            self.home_page.refresh()
            files = list(getattr(result, "files", []) or [])
            warnings = list(getattr(result, "warnings", []) or [])
            folder = str(files[0].parent) if files else ""
            self._show_export_done(files, folder, warnings)

        def on_failed(t, m, h, d) -> None:
            state["finished"] = True
            progress.finish()
            self._show_error_dialog(t, m, h, d)

        def on_finished() -> None:
            if not state["finished"]:
                progress.finish()

        task.progress.connect(on_progress)
        task.succeeded.connect(on_success)
        task.failed.connect(on_failed)
        task.finished.connect(on_finished)
        progress.show()
        task.start()

    def _show_export_done(
        self, files: list[Path], folder: str, warnings: list[str]
    ) -> None:
        box = QMessageBox(self)
        box.setWindowTitle("Экспорт завершён")
        box.setIcon(QMessageBox.Information)
        text = f"Готово файлов: {len(files)}."
        if files:
            text += "\n" + "\n".join(path.name for path in files[:6])
            if len(files) > 6:
                text += f"\n…и ещё {len(files) - 6}"
        if warnings:
            text += "\n\n" + "\n".join(warnings[:3])
        box.setText(text)
        open_button = box.addButton("Открыть папку", QMessageBox.AcceptRole)
        box.addButton("Закрыть", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() == open_button and folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _default_export_options(self, project: ProjectRecord) -> ExportOptions:
        return ExportOptions(
            preset_id=str(self.settings.get("export.preset_id", project.preset_id or "tiktok")),
            width=int(self.settings.get("export.width", 1080)),
            height=int(self.settings.get("export.height", 1920)),
            fps=int(self.settings.get("export.fps", 30)),
            video_bitrate=str(self.settings.get("export.video_bitrate", "8M")),
            video_encoder=str(self.settings.get("export.video_encoder", "auto")),
            crop_mode=str(self.settings.get("export.crop_mode", "auto")),
            subtitles=bool(self.settings.get("export.subtitles", True)),
            save_srt=bool(self.settings.get("export.save_srt", True)),
            save_metadata=bool(self.settings.get("export.save_metadata", True)),
            subtitle_style=str(self.settings.get("export.subtitle_style", "neon")),
            subtitle_position=str(self.settings.get("export.subtitle_position", "auto")),
            normalize_audio=bool(self.settings.get("export.normalize_audio", True)),
            output_dir=str(self.settings.get("export.output_dir", "") or ""),
        )

    def _remember_export_options(self, options: ExportOptions) -> None:
        try:
            self.settings.update(
                {
                    "export": {
                        "preset_id": options.preset_id,
                        "width": options.width,
                        "height": options.height,
                        "fps": options.fps,
                        "video_bitrate": options.video_bitrate,
                        "video_encoder": options.video_encoder,
                        "crop_mode": options.crop_mode,
                        "subtitles": options.subtitles,
                        "save_srt": options.save_srt,
                        "save_metadata": options.save_metadata,
                        "subtitle_style": options.subtitle_style,
                        "subtitle_position": options.subtitle_position,
                        "normalize_audio": options.normalize_audio,
                        "output_dir": options.output_dir,
                    }
                }
            )
        except Exception:
            log.debug("Could not remember export options", exc_info=True)

    def _show_export_history(self, project_id: str) -> None:
        project = self.db.get_project(project_id)
        if project is None:
            return
        ExportHistoryDialog(self.db, project, self).exec()

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------
    def _project_changed(self, project_id: str) -> None:
        self._refresh_timer.start()
        if project_id == self.detail_page.project_id:
            self.detail_page.on_project_changed(project_id)

    def _queue_state_changed(self) -> None:
        self._refresh_timer.start()

    def _refresh_views(self) -> None:
        current = self.stack.currentWidget()
        if current in (self.home_page, self.projects_page):
            current.refresh()
        if current is self.detail_page:
            self.detail_page.refresh()
        if current is self.queue_page:
            self.queue_page.refresh()
        self._refresh_sidebar_status()

    def _configuration_changed(self) -> None:
        self._refresh_sidebar_status()
        self.home_page.refresh()
        self.settings_page.load_values()

    def _settings_changed(self) -> None:
        self.home_page.refresh()
        self._refresh_sidebar_status()

    def _notify(self, title: str, message: str = "", kind: str = "info") -> None:
        self.toast.show_message(title, message, kind)

    def _show_error_dialog(self, title: str, message: str, hint: str = "", details: str = "") -> None:
        show_error(self, title=title, message=message, hint=hint, details=details)

    # ------------------------------------------------------------------
    # Window lifecycle
    # ------------------------------------------------------------------
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "toast"):
            self.toast.reposition()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.queue.busy:
            dialog = ConfirmDialog(
                "Закрыть приложение?",
                "Анализ будет приостановлен, а сохранённые этапы останутся на диске. "
                "После запуска задачу можно продолжить без повторной обработки.",
                "Закрыть приложение",
                "Остаться",
                danger=True,
                parent=self,
            )
            if dialog.exec() != ConfirmDialog.Accepted:
                event.ignore()
                return
        try:
            self.settings.update(
                {
                    "ui": {
                        "window_width": int(self.width()),
                        "window_height": int(self.height()),
                        "window_x": int(self.x()),
                        "window_y": int(self.y()),
                        "maximized": bool(self.isMaximized()),
                    }
                }
            )
        except Exception:
            log.debug("Could not persist window geometry", exc_info=True)
        try:
            self.queue.shutdown(timeout=12.0)
        except Exception:
            log.exception("Error while shutting down the analysis queue")
        for player in self._players:
            try:
                player.close()
            except Exception:
                pass
        super().closeEvent(event)
