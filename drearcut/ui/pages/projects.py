"""All projects grid with search, filters and batch actions."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...config import get_settings
from ...core.database import Database
from ...core.models import ProjectRecord, format_duration, plural_ru
from .. import theme
from ..dialogs import ConfirmDialog, show_error
from ..queue_service import AnalysisQueue
from ..widgets import (
    Badge,
    Card,
    EmptyState,
    PageHeader,
    ProjectCard,
    SUPPORTED_VIDEO_SUFFIXES,
    status_badge,
)

COLUMNS = 3


class ProjectTile(ProjectCard):
    """Project card with extra context actions."""

    deleteRequested = Signal(str)
    analyzeRequested = Signal(str)

    def __init__(self, project: ProjectRecord, parent=None):
        super().__init__(project, parent)
        layout = self.layout()
        extra = QHBoxLayout()
        extra.setSpacing(6)
        self.analyze_button = QPushButton(
            "Повторить" if project.status in ("ready", "error") else "Анализ"
        )
        self.analyze_button.setCursor(Qt.PointingHandCursor)
        self.analyze_button.clicked.connect(
            lambda: self.analyzeRequested.emit(self.project.id)
        )
        extra.addWidget(self.analyze_button)
        extra.addStretch(1)
        self.menu_button = QPushButton("⋯")
        self.menu_button.setObjectName("iconButton")
        self.menu_button.setFixedSize(28, 28)
        self.menu_button.setToolTip("Действия с проектом")
        self.menu_button.clicked.connect(self._menu)
        extra.addWidget(self.menu_button)
        layout.addLayout(extra)

    def _menu(self) -> None:
        from PySide6.QtWidgets import QMenu

        menu = QMenu(self)
        open_action = menu.addAction("Открыть проект")
        analyze_action = menu.addAction("Запустить анализ")
        reveal_action = menu.addAction("Показать исходное видео")
        menu.addSeparator()
        delete_action = menu.addAction("Удалить проект…")
        chosen = menu.exec(self.menu_button.mapToGlobal(self.menu_button.rect().bottomLeft()))
        if chosen == open_action:
            self.openRequested.emit(self.project.id)
        elif chosen == analyze_action:
            self.analyzeRequested.emit(self.project.id)
        elif chosen == reveal_action:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices

            path = Path(self.project.source_path)
            QDesktopServices.openUrl(
                QUrl.fromLocalFile(str(path.parent if path.is_file() else path))
            )
        elif chosen == delete_action:
            self.deleteRequested.emit(self.project.id)


class ProjectsPage(QWidget):
    openProject = Signal(str)
    addFilesRequested = Signal(list)
    linkRequested = Signal()
    analyzeRequested = Signal(str)
    notify = Signal(str, str, str)

    def __init__(self, db: Database, queue: AnalysisQueue, parent=None):
        super().__init__(parent)
        self.db = db
        self.queue = queue
        self.settings = get_settings()
        self._cards: list[ProjectTile] = []
        self._filter = "all"

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(30, 26, 30, 34)
        layout.setSpacing(18)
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
            "Проекты",
            "Каждое видео — отдельный проект с историей анализа, клипами и экспортами.",
            header_actions,
        )
        layout.addWidget(self.header)

        toolbar = Card(soft=True)
        toolbar_layout = QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(12, 10, 12, 10)
        toolbar_layout.setSpacing(10)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск по названию или пути…")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._reload)
        toolbar_layout.addWidget(self.search, 1)
        self.filter_combo = QComboBox()
        for key, label in (
            ("all", "Все проекты"),
            ("ready", "Готовые"),
            ("analyzing", "В работе"),
            ("new", "Без анализа"),
            ("error", "С ошибкой"),
        ):
            self.filter_combo.addItem(label, key)
        self.filter_combo.currentIndexChanged.connect(self._filter_changed)
        toolbar_layout.addWidget(self.filter_combo)
        refresh = QPushButton("Обновить")
        refresh.clicked.connect(self.refresh)
        toolbar_layout.addWidget(refresh)
        layout.addWidget(toolbar)

        self.summary = QLabel("")
        self.summary.setObjectName("muted")
        layout.addWidget(self.summary)

        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(14)
        layout.addWidget(self.grid_host)

        empty_button = QPushButton("Добавить первое видео")
        empty_button.setProperty("variant", "primary")
        empty_button.setCursor(Qt.PointingHandCursor)
        empty_button.clicked.connect(self._browse)
        self.empty = EmptyState(
            "🎞",
            "Проектов пока нет",
            "Добавьте видеофайл. Приложение проанализирует его локально и предложит "
            "лучшие вертикальные клипы.",
            empty_button,
        )
        layout.addWidget(self.empty)
        layout.addStretch(1)

        self.refresh()

    # ------------------------------------------------------------------
    def refresh(self) -> None:
        self._reload()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()

    def _filter_changed(self) -> None:
        self._filter = str(self.filter_combo.currentData())
        self._reload()

    def _reload(self) -> None:
        projects = self.db.list_projects(limit=400, search=self.search.text().strip())
        if self._filter != "all":
            projects = [p for p in projects if self._matches(p)]
        for card in self._cards:
            card.setParent(None)
            card.deleteLater()
        self._cards.clear()
        self.empty.setVisible(not projects)
        self.grid_host.setVisible(bool(projects))
        stats = self.db.stats()
        total_duration = sum(p.duration for p in projects)
        self.summary.setText(
            f"{len(projects)} {plural_ru(len(projects), 'проект', 'проекта', 'проектов')} · "
            f"{format_duration(total_duration)} видео · "
            f"клипов в базе: {stats.get('clips', 0)} · экспортов: {stats.get('exports', 0)}"
        )
        for index, project in enumerate(projects):
            tile = ProjectTile(project)
            tile.openRequested.connect(self.openProject.emit)
            tile.analyzeRequested.connect(self.analyzeRequested.emit)
            tile.deleteRequested.connect(self._delete_project)
            self.grid.addWidget(tile, index // COLUMNS, index % COLUMNS)
            self._cards.append(tile)
        for column in range(COLUMNS):
            self.grid.setColumnStretch(column, 1)

    def _matches(self, project: ProjectRecord) -> bool:
        status = (project.status or "new").lower()
        if self._filter == "ready":
            return status == "ready"
        if self._filter == "analyzing":
            return status in ("analyzing", "queued", "paused")
        if self._filter == "new":
            return status in ("new", "")
        if self._filter == "error":
            return status == "error"
        return True

    def _browse(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Выберите видео",
            str(self.settings.get("paths.last_video_dir", "") or Path.home()),
            "Видео (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.wmv *.mpg *.mpeg *.ts *.mts *.flv);;Все файлы (*.*)",
        )
        if paths:
            self.settings.set("paths.last_video_dir", str(Path(paths[0]).parent))
            self.addFilesRequested.emit(paths)

    def _delete_project(self, project_id: str) -> None:
        project = self.db.get_project(project_id)
        if not project:
            return
        dialog = ConfirmDialog(
            "Удалить проект?",
            f"«{project.display_name}» и все найденные клипы будут удалены из приложения. "
            "Исходный видеофайл на диске останется нетронутым.",
            "Удалить проект",
            danger=True,
            parent=self,
        )
        if dialog.exec() != ConfirmDialog.Accepted:
            return
        try:
            self.db.delete_project(project_id)
        except Exception as exc:
            show_error(self, exc, title="Не удалось удалить проект")
            return
        self.notify.emit("Проект удалён", project.display_name, "success")
        self.refresh()
