"""Home / quick-start page."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...config import get_settings
from ...core.components import ComponentManager
from ...core.database import Database
from ...core.model_manager import ModelManager, WHISPER_CATALOG
from ...core.models import ProjectRecord, format_duration
from ...paths import find_ffmpeg
from .. import theme
from ..queue_service import AnalysisQueue
from ..widgets import (
    Badge,
    Card,
    ChipGroup,
    EmptyState,
    FileDropArea,
    PageHeader,
    ProjectCard,
    SUPPORTED_VIDEO_SUFFIXES,
    format_bytes,
    section_header,
)

GRID_COLUMNS = 3


class SetupRow(QWidget):
    def __init__(self, title: str, description: str, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 3, 0, 3)
        layout.setSpacing(10)
        text = QVBoxLayout()
        text.setSpacing(0)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-weight: 600; color: #E9E2FA;")
        self.description = QLabel(description)
        self.description.setObjectName("tinyMuted")
        text.addWidget(self.title)
        text.addWidget(self.description)
        layout.addLayout(text, 1)
        self.badge = Badge("Проверка", "")
        layout.addWidget(self.badge, 0, Qt.AlignRight)

    def set_state(self, installed: bool, text: str = "", detail: str = "") -> None:
        if installed:
            self.badge.set_state(text or "Готово", "success")
        else:
            self.badge.set_state(text or "Не установлено", "warning")
        if detail:
            self.description.setText(detail)


class HomePage(QWidget):
    filesSelected = Signal(list)
    linkRequested = Signal()
    openProject = Signal(str)
    openModels = Signal()
    openSettings = Signal()
    openQueue = Signal()
    openProjects = Signal()
    notify = Signal(str, str, str)

    def __init__(self, db: Database, models: ModelManager, queue: AnalysisQueue, parent=None):
        super().__init__(parent)
        self.db = db
        self.models = models
        self.queue = queue
        self.settings = get_settings()
        self.components = ComponentManager()
        self._project_cards: list[ProjectCard] = []
        self._active_project_id = ""
        self._last_progress = 0.0

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        self.content_layout = QVBoxLayout(content)
        self.content_layout.setContentsMargins(30, 26, 30, 34)
        self.content_layout.setSpacing(20)
        scroll.setWidget(content)
        root.addWidget(scroll)

        add_button = QPushButton("＋  Добавить видео")
        add_button.setProperty("variant", "primary")
        add_button.setCursor(Qt.PointingHandCursor)
        add_button.clicked.connect(self._browse)
        link_button = QPushButton("Добавить по ссылке")
        link_button.setCursor(Qt.PointingHandCursor)
        link_button.clicked.connect(self.linkRequested.emit)
        header_actions = QWidget()
        header_actions_layout = QHBoxLayout(header_actions)
        header_actions_layout.setContentsMargins(0, 0, 0, 0)
        header_actions_layout.setSpacing(8)
        header_actions_layout.addWidget(link_button)
        header_actions_layout.addWidget(add_button)
        self.header = PageHeader(
            "Главная",
            "Локальный AI-монтажёр: найдите лучшие моменты длинного видео и превратите их в вертикальные клипы.",
            header_actions,
        )
        self.content_layout.addWidget(self.header)

        # Active analysis ------------------------------------------------
        self.active_card = QFrame()
        self.active_card.setObjectName("infoBanner")
        active_layout = QHBoxLayout(self.active_card)
        active_layout.setContentsMargins(16, 12, 16, 12)
        active_layout.setSpacing(14)
        pulse = QLabel("◉")
        pulse.setStyleSheet(f"color: {theme.ACCENT_LIGHT}; font-size: 16pt;")
        active_layout.addWidget(pulse)
        active_text = QVBoxLayout()
        active_text.setSpacing(3)
        self.active_title = QLabel("Анализ выполняется")
        self.active_title.setStyleSheet("font-weight: 600; color: #FFFFFF;")
        self.active_stage = QLabel("")
        self.active_stage.setObjectName("tinyMuted")
        self.active_bar = QProgressBar()
        self.active_bar.setRange(0, 1000)
        self.active_bar.setTextVisible(False)
        self.active_bar.setObjectName("thin")
        active_text.addWidget(self.active_title)
        active_text.addWidget(self.active_stage)
        active_text.addWidget(self.active_bar)
        active_layout.addLayout(active_text, 1)
        self.active_open = QPushButton("Открыть проект")
        self.active_open.setCursor(Qt.PointingHandCursor)
        self.active_open.clicked.connect(self._open_active_project)
        active_layout.addWidget(self.active_open)
        self.active_card.hide()
        self.content_layout.addWidget(self.active_card)

        # Hero -----------------------------------------------------------
        hero = QFrame()
        hero.setObjectName("heroCard")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(30, 28, 30, 28)
        hero_layout.setSpacing(28)
        text_col = QVBoxLayout()
        text_col.setSpacing(12)
        kicker = QLabel("ЛОКАЛЬНЫЙ AI-МОНТАЖ  ·  БЕЗ ОБЛАКА")
        kicker.setStyleSheet(
            f"color: {theme.ACCENT_LIGHT}; font-size: 8.5pt; font-weight: 700; letter-spacing: 1.5px;"
        )
        text_col.addWidget(kicker)
        hero_title = QLabel("Одно длинное видео.\nГотовые клипы для вертикали.")
        hero_title.setObjectName("heroTitle")
        hero_title.setWordWrap(True)
        text_col.addWidget(hero_title)
        hero_text = QLabel(
            "DrearCut AI слушает речь, смотрит каждый кадр, находит сильные моменты "
            "и собирает клипы с умным кадрированием и субтитрами — прямо на вашем компьютере."
        )
        hero_text.setObjectName("heroText")
        hero_text.setWordWrap(True)
        hero_text.setMaximumWidth(640)
        text_col.addWidget(hero_text)

        features = QHBoxLayout()
        features.setSpacing(18)
        for glyph, label in (
            ("◆", "Qwen3-VL понимает контекст"),
            ("♪", "Whisper слышит речь"),
            ("▣", "1080×1920 с субтитрами"),
        ):
            item = QLabel(f"{glyph}  {label}")
            item.setStyleSheet("color: #C9BBE8; font-size: 9pt;")
            features.addWidget(item)
        features.addStretch(1)
        text_col.addLayout(features)
        text_col.addSpacing(4)
        hero_buttons = QHBoxLayout()
        choose = QPushButton("Выбрать видео")
        choose.setProperty("variant", "primary")
        choose.setCursor(Qt.PointingHandCursor)
        choose.clicked.connect(self._browse)
        hero_buttons.addWidget(choose)
        link_hero = QPushButton("Вставить ссылку")
        link_hero.setCursor(Qt.PointingHandCursor)
        link_hero.clicked.connect(self.linkRequested.emit)
        hero_buttons.addWidget(link_hero)
        how = QPushButton("Как это работает")
        how.setCursor(Qt.PointingHandCursor)
        how.clicked.connect(self._show_how)
        hero_buttons.addWidget(how)
        hero_buttons.addStretch(1)
        text_col.addLayout(hero_buttons)
        hero_layout.addLayout(text_col, 1)

        phone = QFrame()
        phone.setFixedSize(186, 330)
        phone.setStyleSheet(
            "background: #0B0713; border: 1px solid #4E367C; border-radius: 24px;"
        )
        phone_layout = QVBoxLayout(phone)
        phone_layout.setContentsMargins(9, 9, 9, 9)
        screen = QFrame()
        screen.setStyleSheet(
            "background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2A1354, "
            "stop:0.55 #160D2A, stop:1 #3B1250); border-radius: 17px;"
        )
        screen_layout = QVBoxLayout(screen)
        screen_layout.setContentsMargins(12, 12, 12, 12)
        screen_layout.setAlignment(Qt.AlignCenter)
        play = QLabel("▶")
        play.setAlignment(Qt.AlignCenter)
        play.setStyleSheet("font-size: 34pt; color: #FFFFFF; background: transparent;")
        screen_layout.addWidget(play)
        caption = QLabel("AI CLIP")
        caption.setAlignment(Qt.AlignCenter)
        caption.setStyleSheet(
            f"color: {theme.ACCENT_LIGHT}; font-size: 8pt; font-weight: 700; letter-spacing: 2px;"
        )
        screen_layout.addWidget(caption)
        sub = QLabel("Лучший момент\nсобран автоматически")
        sub.setAlignment(Qt.AlignCenter)
        sub.setWordWrap(True)
        sub.setStyleSheet("color: #D8CBF0; font-size: 9pt; background: transparent;")
        sub.setMinimumHeight(sub.fontMetrics().lineSpacing() * 2 + 8)
        screen_layout.addWidget(sub)
        phone_layout.addWidget(screen, 1)
        hero_layout.addWidget(phone, 0, Qt.AlignVCenter)
        self.content_layout.addWidget(hero)

        # Drop + quick settings -----------------------------------------
        quick_row = QHBoxLayout()
        quick_row.setSpacing(16)
        self.drop = FileDropArea()
        self.drop.filesDropped.connect(self._files_dropped)
        self.drop.browseRequested.connect(self._browse)
        self.drop.linkRequested.connect(self.linkRequested.emit)
        quick_row.addWidget(self.drop, 2)

        quick_card = Card()
        quick_layout = QVBoxLayout(quick_card)
        quick_layout.setContentsMargins(18, 16, 18, 16)
        quick_layout.setSpacing(11)
        quick_layout.addWidget(section_header("Быстрый старт", "Формат будущих клипов"))
        self.preset_chips = ChipGroup(
            [
                ("tiktok", "TikTok"),
                ("shorts", "Shorts"),
                ("reels", "Reels"),
                ("custom", "Свой"),
            ],
            str(self.settings.get("export.preset_id", "tiktok")),
        )
        self.preset_chips.changed.connect(self._preset_changed)
        quick_layout.addWidget(self.preset_chips)
        self.format_label = QLabel("")
        self.format_label.setObjectName("muted")
        quick_layout.addWidget(self.format_label)
        settings_button = QPushButton("Настройки анализа и экспорта")
        settings_button.setCursor(Qt.PointingHandCursor)
        settings_button.clicked.connect(self.openSettings.emit)
        quick_layout.addWidget(settings_button)
        quick_layout.addStretch(1)
        quick_row.addWidget(quick_card, 1)
        self.content_layout.addLayout(quick_row)

        # Setup status ---------------------------------------------------
        setup_card = Card()
        setup_layout = QVBoxLayout(setup_card)
        setup_layout.setContentsMargins(18, 16, 18, 16)
        setup_layout.setSpacing(9)
        setup_header = section_header(
            "Готовность приложения",
            "Всё работает локально. Скачайте компоненты один раз — и можно монтировать.",
        )
        models_button = QPushButton("AI и компоненты")
        models_button.setCursor(Qt.PointingHandCursor)
        models_button.clicked.connect(self.openModels.emit)
        setup_header.layout().addWidget(models_button)
        setup_layout.addWidget(setup_header)
        self.ffmpeg_row = SetupRow("FFmpeg", "Обработка видео и звука")
        self.llama_row = SetupRow("AI-движок llama.cpp", "Локальный запуск Qwen3-VL")
        self.vlm_row = SetupRow("Qwen3-VL", "Понимание кадров и контекста")
        self.whisper_row = SetupRow("Whisper", "Распознавание речи")
        for row in (self.ffmpeg_row, self.llama_row, self.vlm_row, self.whisper_row):
            setup_layout.addWidget(row)
        self.content_layout.addWidget(setup_card)

        # Recent projects ------------------------------------------------
        self.recent_header = section_header("Последние проекты", "Продолжите с того места, где остановились")
        all_projects = QPushButton("Все проекты")
        all_projects.setProperty("variant", "ghost")
        all_projects.setCursor(Qt.PointingHandCursor)
        all_projects.clicked.connect(self.openProjects.emit)
        self.recent_header.layout().addWidget(all_projects)
        self.content_layout.addWidget(self.recent_header)
        self.projects_host = QWidget()
        self.projects_grid = QGridLayout(self.projects_host)
        self.projects_grid.setContentsMargins(0, 0, 0, 0)
        self.projects_grid.setSpacing(14)
        self.content_layout.addWidget(self.projects_host)
        self.empty_projects = EmptyState(
            "🎬",
            "Пока нет проектов",
            "Добавьте первое видео — анализ запустится в фоне, а вы сможете продолжать работу.",
            None,
        )
        self.content_layout.addWidget(self.empty_projects)
        self.content_layout.addStretch(1)

        self._update_format_label()
        self.refresh()

    # ------------------------------------------------------------------
    # Public refresh
    # ------------------------------------------------------------------
    def refresh(self) -> None:
        self._load_projects()
        self._refresh_setup()
        self._refresh_active()
        self.format_label.setText(self._format_text())

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------
    def _load_projects(self) -> None:
        projects = self.db.list_projects(limit=6)
        for card in self._project_cards:
            card.setParent(None)
            card.deleteLater()
        self._project_cards.clear()
        self.empty_projects.setVisible(not projects)
        self.recent_header.setVisible(bool(projects))
        self.projects_host.setVisible(bool(projects))
        if not projects:
            return
        for index, project in enumerate(projects):
            card = ProjectCard(project)
            card.openRequested.connect(self.openProject.emit)
            self.projects_grid.addWidget(
                card, index // GRID_COLUMNS, index % GRID_COLUMNS
            )
            self._project_cards.append(card)
        for column in range(GRID_COLUMNS):
            self.projects_grid.setColumnStretch(column, 1)

    # ------------------------------------------------------------------
    # Setup state
    # ------------------------------------------------------------------
    def _refresh_setup(self) -> None:
        ffmpeg = find_ffmpeg()
        self.ffmpeg_row.set_state(
            bool(ffmpeg),
            "Установлен" if ffmpeg else "Не установлен",
            (
                "Локальный компонент готов к работе"
                if ffmpeg
                else "Нужен для анализа, кадрирования и экспорта"
            ),
        )
        llama = self.components.llama_runtime_paths()
        self.llama_row.set_state(
            bool(llama),
            "Установлен" if llama else "Не установлен",
            (
                "Доступно: " + ", ".join(sorted(llama))
                if llama
                else "Локальный AI-сервер для Qwen3-VL"
            ),
        )
        installed_vlm = self.models.find_any_installed(
            str(self.settings.get("analysis.vlm_model_id", "qwen3-vl-2b-q4"))
        )
        if installed_vlm:
            descriptor = self.models.get_vlm(installed_vlm[0])
            self.vlm_row.set_state(
                True,
                "Установлена",
                f"{descriptor.name} · {format_bytes(descriptor.approximate_size)}",
            )
        else:
            self.vlm_row.set_state(
                False, "Не установлена", "Модель понимания видео · Qwen3-VL"
            )
        whisper_name = str(self.settings.get("analysis.whisper_model", "small"))
        whisper_ok = self.models.whisper_installed(whisper_name)
        if not whisper_ok:
            whisper_ok = any(
                self.models.whisper_installed(key) for key in WHISPER_CATALOG
            )
        self.whisper_row.set_state(
            whisper_ok,
            "Установлена" if whisper_ok else "Не установлена",
            (
                f"Модель: {whisper_name}"
                if whisper_ok
                else "Распознавание речи · Whisper"
            ),
        )

    # ------------------------------------------------------------------
    # Active analysis
    # ------------------------------------------------------------------
    def _refresh_active(self) -> None:
        project_id = self.queue.current_project_id
        if not project_id:
            self.active_card.hide()
            self._active_project_id = ""
            return
        project = self.db.get_project(project_id)
        self._active_project_id = project_id
        self.active_card.show()
        self.active_title.setText(
            f"Анализ: {project.display_name if project else 'видео'}"
        )
        self.active_stage.setText(
            f"{self._last_progress * 100:.0f}% · {project.stage if project else ''}"
        )
        self.active_bar.setValue(int(self._last_progress * 1000))

    def on_progress(self, project_id: str, payload: dict) -> None:
        if project_id != self._active_project_id:
            self._refresh_active()
        try:
            value = float(payload.get("progress", 0.0))
        except Exception:
            value = 0.0
        if project_id == self.queue.current_project_id:
            self._last_progress = value
            self.active_card.show()
            self.active_bar.setValue(int(value * 1000))
            message = str(payload.get("message") or payload.get("stage") or "Анализ")
            self.active_stage.setText(f"{value * 100:.0f}% · {message}")

    def _open_active_project(self) -> None:
        if self._active_project_id:
            self.openProject.emit(self._active_project_id)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _browse(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите видео для анализа",
            str(self.settings.get("paths.last_video_dir", "") or Path.home()),
            "Видео (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.wmv *.mpg *.mpeg *.ts *.mts *.flv);;Все файлы (*.*)",
        )
        if paths:
            self.settings.set("paths.last_video_dir", str(Path(paths[0]).parent))
            self._files_dropped(paths)

    def _files_dropped(self, paths: list[str]) -> None:
        videos = [
            path
            for path in paths
            if Path(path).is_file()
            and (Path(path).suffix.lower() in SUPPORTED_VIDEO_SUFFIXES or not Path(path).suffix)
        ]
        if not videos:
            self.notify.emit(
                "Нет подходящих файлов",
                "Выберите видеофайл: MP4, MOV, MKV, AVI или WEBM.",
                "warning",
            )
            return
        self.filesSelected.emit(videos)

    def _preset_changed(self, preset_id: str) -> None:
        self.settings.set("export.preset_id", preset_id)
        self._update_format_label()
        self.notify.emit("Формат обновлён", self._format_text(), "success")

    def _update_format_label(self) -> None:
        self.format_label.setText(self._format_text())

    def _format_text(self) -> str:
        from ...core.presets import get_preset

        preset = get_preset(str(self.settings.get("export.preset_id", "tiktok")))
        return f"{preset.name} · {preset.width}×{preset.height} · {preset.fps} FPS · субтитры"

    def _show_how(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        QMessageBox.information(
            self,
            "Как работает DrearCut AI",
            "1. Добавьте одно или несколько видео.\n"
            "2. Приложение извлечёт звук, распознает речь и просмотрит каждый кадр.\n"
            "3. Qwen3-VL проверит моменты-кандидаты и предложит клипы с границами.\n"
            "4. Вы редактируете клипы и экспортируете вертикальные видео 1080×1920 "
            "с умным кадрированием и субтитрами.\n\n"
            "Всё выполняется локально. Ничего не отправляется в интернет.",
        )
