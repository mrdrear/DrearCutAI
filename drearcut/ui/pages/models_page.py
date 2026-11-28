"""Models & components manager: downloads, verification, cleanup."""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...config import get_settings
from ...core.components import ComponentManager, LLAMA_VARIANTS, YTDLP_SIZE
from ...core.download_utils import free_space_bytes
from ...core.hardware import detect_hardware
from ...core.model_manager import ModelManager, VLM_CATALOG, WHISPER_CATALOG
from ...core.models import ModelDescriptor
from ...paths import data_root, models_dir
from .. import theme
from ..dialogs import ConfirmDialog, TaskProgressDialog, show_error
from ..widgets import Badge, Card, PageHeader, format_bytes, section_header
from ..workers import DownloadTask, VerifyModelTask

log = logging.getLogger(__name__)


class ComponentRow(QFrame):
    installRequested = Signal(str)
    removeRequested = Signal(str)

    def __init__(self, key: str, title: str, description: str, parent=None):
        super().__init__(parent)
        self.key = key
        self.setObjectName("rowCard")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 11, 14, 11)
        layout.setSpacing(12)
        info = QVBoxLayout()
        info.setSpacing(3)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-weight: 600; color: #F5F1FF;")
        info.addWidget(self.title)
        self.description = QLabel(description)
        self.description.setObjectName("tinyMuted")
        self.description.setWordWrap(True)
        info.addWidget(self.description)
        layout.addLayout(info, 1)
        self.badge = Badge("Проверка", "")
        layout.addWidget(self.badge)
        self.install_button = QPushButton("Скачать")
        self.install_button.setCursor(Qt.PointingHandCursor)
        self.install_button.clicked.connect(lambda: self.installRequested.emit(self.key))
        layout.addWidget(self.install_button)
        self.remove_button = QPushButton("Удалить")
        self.remove_button.setProperty("variant", "danger")
        self.remove_button.setCursor(Qt.PointingHandCursor)
        self.remove_button.clicked.connect(lambda: self.removeRequested.emit(self.key))
        layout.addWidget(self.remove_button)

    def set_state(self, installed: bool, text: str, detail: str = "", can_remove: bool = True) -> None:
        self.badge.set_state(text, "success" if installed else "warning")
        if detail:
            self.description.setText(detail)
        self.install_button.setText("Переустановить" if installed else "Скачать")
        self.remove_button.setVisible(installed and can_remove)


class ModelCard(Card):
    installRequested = Signal(str, str)  # kind, id
    removeRequested = Signal(str, str)
    verifyRequested = Signal(str, str)
    activateRequested = Signal(str, str)

    def __init__(self, descriptor: ModelDescriptor, parent=None):
        super().__init__(parent)
        self.descriptor = descriptor
        self.setMinimumHeight(178)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        title = QLabel(descriptor.display_name)
        title.setObjectName("cardTitle")
        title.setWordWrap(True)
        top.addWidget(title, 1)
        self.recommended = Badge("Рекомендуется", "accent")
        self.recommended.hide()
        top.addWidget(self.recommended)
        self.badge = Badge("", "")
        top.addWidget(self.badge)
        layout.addLayout(top)

        meta_parts = [format_bytes(descriptor.size_bytes)]
        if descriptor.kind == "vlm":
            meta_parts.append(f"RAM ≈ {descriptor.recommended_ram_gb:.0f} ГБ")
            if descriptor.recommended_vram_gb:
                meta_parts.append(f"VRAM ≈ {descriptor.recommended_vram_gb:.0f} ГБ")
        else:
            meta_parts.append("faster-whisper · CTranslate2")
        meta = QLabel(" · ".join(meta_parts))
        meta.setObjectName("tinyMuted")
        layout.addWidget(meta)

        description = QLabel(descriptor.description)
        description.setObjectName("muted")
        description.setWordWrap(True)
        description.setMinimumHeight(38)
        layout.addWidget(description)

        if descriptor.quality:
            quality = QLabel(descriptor.quality)
            quality.setObjectName("tinyMuted")
            quality.setWordWrap(True)
            layout.addWidget(quality)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setObjectName("thin")
        self.progress.hide()
        layout.addWidget(self.progress)

        self.detail = QLabel("")
        self.detail.setObjectName("tinyMuted")
        self.detail.setWordWrap(True)
        self.detail.hide()
        layout.addWidget(self.detail)
        layout.addStretch(1)

        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.install_button = QPushButton("Скачать")
        self.install_button.setProperty("variant", "primary")
        self.install_button.setCursor(Qt.PointingHandCursor)
        self.install_button.clicked.connect(
            lambda: self.installRequested.emit(descriptor.kind, descriptor.id)
        )
        actions.addWidget(self.install_button)
        self.activate_button = QPushButton("Использовать")
        self.activate_button.setCursor(Qt.PointingHandCursor)
        self.activate_button.clicked.connect(
            lambda: self.activateRequested.emit(descriptor.kind, descriptor.id)
        )
        self.activate_button.hide()
        actions.addWidget(self.activate_button)
        self.verify_button = QPushButton("Проверить")
        self.verify_button.setCursor(Qt.PointingHandCursor)
        self.verify_button.clicked.connect(
            lambda: self.verifyRequested.emit(descriptor.kind, descriptor.id)
        )
        self.verify_button.hide()
        actions.addWidget(self.verify_button)
        actions.addStretch(1)
        self.delete_button = QPushButton("Удалить")
        self.delete_button.setProperty("variant", "danger")
        self.delete_button.setCursor(Qt.PointingHandCursor)
        self.delete_button.clicked.connect(
            lambda: self.removeRequested.emit(descriptor.kind, descriptor.id)
        )
        self.delete_button.hide()
        actions.addWidget(self.delete_button)
        layout.addLayout(actions)
        self.set_descriptor(descriptor)

    def set_descriptor(self, descriptor: ModelDescriptor) -> None:
        self.descriptor = descriptor
        installed = descriptor.status == "installed" or bool(descriptor.installed_paths)
        self.badge.set_state("Установлена" if installed else "Не установлена", "success" if installed else "")
        self.install_button.setText("Переустановить" if installed else "Скачать")
        self.verify_button.setVisible(installed and descriptor.kind == "vlm")
        self.delete_button.setVisible(installed)
        self.activate_button.setVisible(installed)

    def set_busy(self, active: bool, progress: float = 0.0, message: str = "") -> None:
        self.install_button.setEnabled(not active)
        self.delete_button.setEnabled(not active)
        self.progress.setVisible(active)
        self.detail.setVisible(active)
        if active:
            self.progress.setValue(int(max(0.0, min(1.0, progress)) * 1000))
            self.detail.setText(message)

    def mark_recommended(self, recommended: bool, text: str = "Рекомендуется") -> None:
        self.recommended.setText(text)
        self.recommended.setVisible(recommended)


class ModelsPage(QWidget):
    notify = Signal(str, str, str)
    changed = Signal()

    def __init__(self, models: ModelManager, components: ComponentManager, parent=None):
        super().__init__(parent)
        self.models = models
        self.components = components
        self.settings = get_settings()
        self.hardware = detect_hardware()
        self._cards: dict[str, ModelCard] = {}
        self._tasks: dict[str, DownloadTask | VerifyModelTask] = {}
        self._dialogs: dict[str, TaskProgressDialog] = {}
        self._component_rows: dict[str, ComponentRow] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        inner = QVBoxLayout(content)
        inner.setContentsMargins(30, 26, 30, 34)
        inner.setSpacing(16)
        scroll.setWidget(content)
        layout.addWidget(scroll)

        refresh = QPushButton("Обновить статус")
        refresh.setCursor(Qt.PointingHandCursor)
        refresh.clicked.connect(self.refresh)
        inner.addWidget(
            PageHeader(
                "AI и модели",
                "Всё скачивается внутри приложения с проверкой размера и контрольных сумм. "
                "Модели работают локально и не отправляют видео в интернет.",
                refresh,
            )
        )

        # Hardware ---------------------------------------------------------
        hardware_card = Card(soft=True)
        hw_layout = QHBoxLayout(hardware_card)
        hw_layout.setContentsMargins(18, 13, 18, 13)
        hw_layout.setSpacing(26)
        from ..widgets import StatTile

        cpu_name = self.hardware.cpu_name or "Процессор"
        self.cpu_tile = StatTile(cpu_name[:38], "процессор")
        self.ram_tile = StatTile(f"{self.hardware.ram_total_gb:.0f} ГБ", "память")
        gpu_name = self.hardware.gpu_name or "Не найдена"
        vram = (
            f"{self.hardware.vram_total_mb / 1024:.0f} ГБ"
            if self.hardware.vram_total_mb
            else "—"
        )
        self.gpu_tile = StatTile(gpu_name[:34], f"видеокарта · {vram}")
        self.profile_tile = StatTile(
            {"light": "Лёгкий", "balanced": "Сбалансированный", "quality": "Качество"}.get(
                self.hardware.recommended_profile, self.hardware.recommended_profile
            ),
            "профиль",
            theme.ACCENT_LIGHT,
        )
        for tile in (self.cpu_tile, self.ram_tile, self.gpu_tile, self.profile_tile):
            hw_layout.addWidget(tile)
        hw_layout.addStretch(1)
        inner.addWidget(hardware_card)

        self.recommend_label = QLabel("")
        self.recommend_label.setObjectName("muted")
        self.recommend_label.setWordWrap(True)
        inner.addWidget(self.recommend_label)
        self.disk_label = QLabel("")
        self.disk_label.setObjectName("tinyMuted")
        inner.addWidget(self.disk_label)

        # Components -------------------------------------------------------
        components_card = Card()
        components_layout = QVBoxLayout(components_card)
        components_layout.setContentsMargins(18, 15, 18, 15)
        components_layout.setSpacing(9)
        components_layout.addWidget(
            section_header(
                "Компоненты",
                "FFmpeg, llama.cpp и загрузчик по ссылке устанавливаются автоматически, "
                "без ручной настройки.",
            )
        )
        for key, title, description in (
            ("ffmpeg", "FFmpeg 9.1", "Обработка видео, звука, кадров и финальный рендер"),
            ("llama", "llama.cpp (Vulkan / CPU)", "Локальный сервер для Qwen3-VL"),
            (
                "cuda",
                "CUDA-ускорение NVIDIA (опционально)",
                "Максимальная скорость Qwen3-VL и Whisper на NVIDIA. Крупная загрузка, "
                "Vulkan работает и без неё.",
            ),
            (
                "ytdlp",
                "Загрузчик по ссылке · yt-dlp",
                "Скачивание видео с YouTube, VK Видео, Rutube, Дзена и других сервисов",
            ),
        ):
            row = ComponentRow(key, title, description)
            row.installRequested.connect(self._install_component)
            row.removeRequested.connect(self._remove_component)
            components_layout.addWidget(row)
            self._component_rows[key] = row
        inner.addWidget(components_card)

        # VLM ---------------------------------------------------------------
        vlm_header = section_header(
            "Понимание видео · Qwen3-VL",
            "Модель смотрит кадры и понимает контекст. Для 4 ГБ видеопамяти "
            "рекомендуется 2B Q4 — остальные варианты тяжелее.",
        )
        self.vlm_header_host = QWidget()
        vlm_header_layout = QVBoxLayout(self.vlm_header_host)
        vlm_header_layout.setContentsMargins(0, 6, 0, 0)
        vlm_header_layout.addWidget(vlm_header)
        inner.addWidget(self.vlm_header_host)

        self.vlm_host = QWidget()
        vlm_layout = QVBoxLayout(self.vlm_host)
        vlm_layout.setContentsMargins(0, 0, 0, 0)
        vlm_layout.setSpacing(10)
        for model in ModelManager.list_vlm():
            descriptor = self.models.descriptor(model, self.hardware)
            card = ModelCard(descriptor)
            card.installRequested.connect(self._install_model)
            card.removeRequested.connect(self._remove_model)
            card.verifyRequested.connect(self._verify_model)
            card.activateRequested.connect(self._activate_model)
            vlm_layout.addWidget(card)
            self._cards[model.id] = card
        inner.addWidget(self.vlm_host)

        # Whisper -----------------------------------------------------------
        whisper_header = QWidget()
        whisper_layout = QVBoxLayout(whisper_header)
        whisper_layout.setContentsMargins(0, 6, 0, 0)
        whisper_layout.addWidget(
            section_header(
                "Распознавание речи · Whisper",
                "faster-whisper на CTranslate2. Small — хороший баланс скорости и точности "
                "для русского языка.",
            )
        )
        inner.addWidget(whisper_header)
        gpu_name = (self.hardware.gpu_name or "").lower()
        if "amd" in gpu_name or "radeon" in gpu_name or "intel" in gpu_name:
            beta_note = QLabel(
                "AMD/Intel: распознавание речи работает на CPU в режиме beta. "
                "Ускорение появится после тестирования на этих видеокартах."
            )
            beta_note.setObjectName("tinyMuted")
            beta_note.setWordWrap(True)
            inner.addWidget(beta_note)
        self.whisper_host = QWidget()
        whisper_models = QVBoxLayout(self.whisper_host)
        whisper_models.setContentsMargins(0, 0, 0, 0)
        whisper_models.setSpacing(10)
        for name, info in WHISPER_CATALOG.items():
            descriptor = ModelDescriptor(
                id=name,
                display_name=info["name"],
                kind="whisper",
                size_bytes=int(info["size"]),
                description=info.get("description", ""),
                license="MIT",
                repo_id=info.get("repo", ""),
                quality=info.get("quality", ""),
            )
            card = ModelCard(descriptor)
            card.installRequested.connect(self._install_model)
            card.removeRequested.connect(self._remove_model)
            card.verifyRequested.connect(self._verify_model)
            card.activateRequested.connect(self._activate_model)
            whisper_models.addWidget(card)
            self._cards[f"whisper:{name}"] = card
        inner.addWidget(self.whisper_host)

        note = QLabel(
            "Модели распространяются по лицензиям Apache-2.0 (Qwen3-VL) и MIT (Whisper, llama.cpp). "
            "Скачивание можно отменить — частичные файлы докачиваются при следующей попытке."
        )
        note.setObjectName("tinyMuted")
        note.setWordWrap(True)
        inner.addWidget(note)
        inner.addStretch(1)

        self.refresh()

    # ------------------------------------------------------------------
    def refresh(self) -> None:
        recommended_id, second_id = self.models.recommend(self.hardware)
        for model_id, card in self._cards.items():
            if model_id.startswith("whisper:"):
                name = model_id.split(":", 1)[1]
                card.descriptor.status = (
                    "installed" if self.models.whisper_installed(name) else "not_installed"
                )
                installed_path = self.models.whisper_dir(name)
                card.descriptor.installed_paths = (
                    [str(installed_path)] if self.models.whisper_installed(name) else []
                )
                card.mark_recommended(name == "small", "Баланс")
            else:
                descriptor = next(
                    (
                        d
                        for d in self.models.list_descriptors(self.hardware)
                        if d.id == model_id
                    ),
                    None,
                )
                if descriptor is None:
                    continue
                card.set_descriptor(descriptor)
                card.mark_recommended(
                    model_id == recommended_id,
                    "Рекомендуется" if model_id == recommended_id else "Альтернатива",
                )
                if model_id == second_id and model_id != recommended_id:
                    card.mark_recommended(True, "Если хватает памяти")
            active = card.descriptor.id in self._tasks
            card.set_busy(active)

        profile_name = {
            "light": "лёгкий",
            "balanced": "сбалансированный",
            "quality": "максимальное качество",
        }.get(self.hardware.recommended_profile, self.hardware.recommended_profile)
        self.recommend_label.setText(
            f"Рекомендация для этого компьютера: Qwen3-VL 2B Q4 + Whisper small. "
            f"Профиль «{profile_name}», видеопамять "
            f"{self.hardware.vram_total_mb / 1024:.1f} ГБ, память {self.hardware.ram_total_gb:.0f} ГБ."
        )
        try:
            free = free_space_bytes(models_dir())
        except Exception:
            free = 0
        self.disk_label.setText(
            f"Свободно на диске: {format_bytes(free)} · папка данных: {data_root()}"
        )
        self._refresh_components()
        self._sync_active_models()

    def _refresh_components(self) -> None:
        ffmpeg = self.components.ffmpeg_paths()
        self._component_rows["ffmpeg"].set_state(
            bool(ffmpeg),
            "Установлен" if ffmpeg else "Не установлен",
            f"Найден: {ffmpeg[0]}" if ffmpeg else "Обработка видео, звука и финальный рендер",
        )
        runtimes = self.components.llama_runtime_paths()
        self._component_rows["llama"].set_state(
            bool(runtimes),
            "Установлен" if runtimes else "Не установлен",
            (
                "Доступно: " + ", ".join(sorted(runtimes))
                if runtimes
                else "Локальный сервер для Qwen3-VL"
            ),
            can_remove=True,
        )
        cuda_variant = self.components.cuda_variant()
        cuda_spec = LLAMA_VARIANTS.get(cuda_variant)
        cuda_installed = cuda_variant in runtimes
        cuda_runtime = self.components.cuda_runtime_ready()
        cuda_supported = bool(
            self.hardware.cuda_available
            or "nvidia" in (self.hardware.gpu_name or "").lower()
            or "geforce" in (self.hardware.gpu_name or "").lower()
        )
        if not cuda_supported:
            cuda_detail = "NVIDIA не найдена: CUDA недоступна, Vulkan/CPU работают."
        elif cuda_installed:
            cuda_detail = f"Установлен · {cuda_spec.name if cuda_spec else cuda_variant}."
            if cuda_runtime:
                cuda_detail += " Whisper тоже ускорен."
            elif cuda_variant == "cuda135":
                cuda_detail += " Whisper работает на CPU: для него нужен CUDA 12 runtime."
            else:
                cuda_detail += " CUDA runtime не найден — переустановите компонент."
        else:
            size = f" · {cuda_spec.download_size / (1024 ** 3):.2f} ГБ" if cuda_spec else ""
            cuda_detail = f"Ускоряет Qwen3-VL и Whisper на NVIDIA{size}"
        self._component_rows["cuda"].set_state(
            cuda_installed,
            "Установлен" if cuda_installed else "Не установлен",
            cuda_detail,
            can_remove=cuda_installed,
        )
        self._component_rows["cuda"].install_button.setEnabled(cuda_supported)
        ytdlp = self.components.ytdlp_path()
        ytdlp_version = self.components.ytdlp_version() if ytdlp else ""
        self._component_rows["ytdlp"].set_state(
            bool(ytdlp) and bool(ytdlp_version),
            "Установлен" if ytdlp and ytdlp_version else "Не установлен",
            (
                f"Версия {ytdlp_version}" if ytdlp_version else "Загрузка видео по ссылке с YouTube, VK и других сервисов"
            ),
            can_remove=True,
        )

    def _sync_active_models(self) -> None:
        vlm = str(self.settings.get("analysis.vlm_model_id", "qwen3-vl-2b-q4"))
        whisper = str(self.settings.get("analysis.whisper_model", "small"))
        for model_id, card in self._cards.items():
            installed = card.descriptor.status == "installed"
            if model_id.startswith("whisper:"):
                active = installed and model_id.split(":", 1)[1] == whisper
            else:
                active = installed and model_id == vlm
            card.activate_button.setText("Активна" if active else "Использовать")
            card.activate_button.setEnabled(installed and not active)

    # ------------------------------------------------------------------
    # Install flows
    # ------------------------------------------------------------------
    def _confirm_download(self, title: str, size: int, hint: str = "") -> bool:
        try:
            free = free_space_bytes(models_dir())
        except Exception:
            free = 0
        needed = size + 1_500_000_000
        warning = ""
        if free and free < needed:
            warning = (
                f"\n\nВнимание: свободно {format_bytes(free)}, а для загрузки и распаковки "
                f"нужно примерно {format_bytes(needed)}. Освободите место на диске."
            )
        dialog = ConfirmDialog(
            title,
            f"Будет скачано {format_bytes(size)}. Загрузка выполняется внутри приложения "
            f"и не требует браузера. Прерванная загрузка продолжится с того же места."
            + (f"\n\n{hint}" if hint else "")
            + warning,
            "Скачать" if not warning else "Всё равно скачать",
            danger=bool(warning),
            parent=self,
        )
        return dialog.exec() == ConfirmDialog.Accepted

    def _install_model(self, kind: str, model_id: str) -> None:
        if kind == "vlm":
            descriptor = next(
                (d for d in self.models.list_descriptors(self.hardware) if d.id == model_id),
                None,
            )
            size = descriptor.size_bytes if descriptor else 0
            name = descriptor.display_name if descriptor else model_id
        else:
            info = WHISPER_CATALOG.get(model_id, {})
            size = int(info.get("size", 0))
            name = info.get("name", model_id)
        if not self._confirm_download(
            f"Скачать {name}?",
            size,
            "Модель можно удалить в любой момент — видео и проекты останутся.",
        ):
            return
        task = DownloadTask(kind, model_id, parent=self)
        key = model_id if kind == "vlm" else f"whisper:{model_id}"
        self._start_task(key, task, f"Загрузка · {name}", cancelable=True)

    def _install_component(self, key: str) -> None:
        if key == "ffmpeg":
            if not self._confirm_download(
                "Установить FFmpeg?",
                119_467_219,
                "FFmpeg нужен для анализа, кадрирования и экспорта.",
            ):
                return
            task = DownloadTask("ffmpeg", parent=self)
            self._start_task("component:ffmpeg", task, "Установка FFmpeg", cancelable=True)
        elif key == "ytdlp":
            if not self._confirm_download(
                "Установить загрузчик по ссылке?",
                YTDLP_SIZE,
                "Компонент нужен для скачивания видео с YouTube, VK Видео и других сервисов. "
                "Ссылка обрабатывается локально, видео сохраняется только на ваш диск.",
            ):
                return
            task = DownloadTask("ytdlp", parent=self)
            self._start_task(
                "component:ytdlp", task, "Установка загрузчика по ссылке", cancelable=True
            )
        elif key == "cuda":
            if not (
                self.hardware.cuda_available
                or "nvidia" in (self.hardware.gpu_name or "").lower()
                or "geforce" in (self.hardware.gpu_name or "").lower()
            ):
                self.notify.emit(
                    "CUDA недоступна",
                    "Видеокарта NVIDIA не найдена. Qwen3-VL работает через Vulkan или CPU.",
                    "warning",
                )
                return
            variant = self.components.cuda_variant()
            spec = LLAMA_VARIANTS.get(variant)
            size = spec.download_size if spec else 800_000_000
            if not self._confirm_download(
                "Включить CUDA-ускорение NVIDIA?",
                size,
                "Будет установлена сборка CUDA для вашей видеокарты и runtime-библиотеки. "
                "Они ускорят Qwen3-VL и Whisper. Vulkan/CPU останутся как резерв.",
            ):
                return
            task = DownloadTask("llama", "cuda", parent=self)
            self._start_task(
                "component:cuda", task, "Установка CUDA-ускорения", cancelable=True
            )
        else:
            if not self._confirm_download(
                "Установить llama.cpp?",
                120_000_000,
                "Будут установлены сборки Vulkan (для видеокарты) и CPU (резерв).",
            ):
                return
            task = DownloadTask("llama", "auto", parent=self)
            self._start_task("component:llama", task, "Установка AI-движка", cancelable=True)

    def _start_task(self, key: str, task, title: str, cancelable: bool) -> None:
        card = self._cards.get(key)
        if key.startswith("component:"):
            component = key.split(":", 1)[1]
            row = self._component_rows.get(component)
            if row is not None:
                row.install_button.setEnabled(False)
        elif card is not None:
            card.set_busy(True, 0.0, "Подготовка…")
        dialog = TaskProgressDialog(title, "Подготовка…", cancelable=cancelable, parent=self)
        dialog.cancelRequested.connect(task.cancel)
        self._dialogs[key] = dialog
        self._tasks[key] = task

        def on_progress(payload: dict) -> None:
            dialog.update_progress(payload)
            if card is not None and isinstance(payload, dict):
                card.set_busy(
                    True,
                    float(payload.get("progress", 0.0) or 0.0),
                    str(payload.get("message") or ""),
                )

        def on_success(result) -> None:
            self._finish_task(key)
            dialog.finish()
            self.refresh()
            self.changed.emit()
            self.notify.emit(
                "Готово",
                f"{title} завершено. Компонент доступен приложению.",
                "success",
            )
            if key.startswith("component:llama") or key.startswith("component:ffmpeg"):
                pass

        def on_failure(t: str, m: str, h: str, d: str) -> None:
            self._finish_task(key)
            dialog.finish()
            self.refresh()
            self.notify.emit(t or "Ошибка загрузки", m, "danger")
            show_error(self, title=t, message=m, hint=h, details=d)

        task.progress.connect(on_progress)
        task.succeeded.connect(on_success)
        task.failed.connect(on_failure)
        task.finished.connect(lambda: self._finish_task(key))
        if not task.isRunning():
            task.start()
        dialog.show()

    def _finish_task(self, key: str) -> None:
        task = self._tasks.pop(key, None)
        if task is not None and task.isRunning():
            return
        dialog = self._dialogs.pop(key, None)
        if dialog is not None:
            dialog.deleteLater()
        card = self._cards.get(key)
        if card is not None:
            card.set_busy(False)
        if key.startswith("component:"):
            row = self._component_rows.get(key.split(":", 1)[1])
            if row is not None:
                row.install_button.setEnabled(True)

    def _verify_model(self, kind: str, model_id: str) -> None:
        if kind != "vlm":
            return
        task = VerifyModelTask(model_id, parent=self)
        dialog = TaskProgressDialog("Проверка модели", "Считаем контрольную сумму…", cancelable=False, parent=self)
        dialog.cancel_button.hide()
        self._tasks[model_id] = task
        self._dialogs[model_id] = dialog

        def done(result) -> None:
            ok = bool(result.get("ok"))
            dialog.finish()
            self._tasks.pop(model_id, None)
            self._dialogs.pop(model_id, None)
            self.refresh()
            self.notify.emit(
                "Проверка пройдена" if ok else "Файлы отличаются",
                "Контрольные суммы совпадают."
                if ok
                else "Модель повреждена — скачайте её заново.",
                "success" if ok else "warning",
            )

        def fail(t, m, h, d) -> None:
            dialog.finish()
            self._tasks.pop(model_id, None)
            self._dialogs.pop(model_id, None)
            show_error(self, title=t, message=m, hint=h, details=d)

        task.progress.connect(dialog.update_progress)
        task.succeeded.connect(done)
        task.failed.connect(fail)
        task.start()
        dialog.show()

    def _remove_model(self, kind: str, model_id: str) -> None:
        name = model_id
        card = self._cards.get(model_id if kind == "vlm" else f"whisper:{model_id}")
        if card is not None:
            name = card.descriptor.display_name
        if kind == "vlm" and str(self.settings.get("analysis.vlm_model_id")) == model_id:
            QMessageBox.warning(
                self,
                "Модель используется",
                "Сначала выберите другую модель Qwen3-VL в настройках анализа.",
            )
            return
        dialog = ConfirmDialog(
            "Удалить модель?",
            f"«{name}» будет удалена с диска. Это освободит место; проекты и клипы "
            "останутся. Модель можно скачать снова.",
            "Удалить",
            danger=True,
            parent=self,
        )
        if dialog.exec() != ConfirmDialog.Accepted:
            return
        try:
            if kind == "vlm":
                self.models.delete_vlm(model_id)
            else:
                self.models.delete_whisper(model_id)
        except Exception as exc:
            show_error(self, exc, title="Не удалось удалить модель")
            return
        self.refresh()
        self.changed.emit()
        self.notify.emit("Модель удалена", name, "success")

    def _remove_component(self, key: str) -> None:
        if key == "ffmpeg":
            title = "Удалить FFmpeg?"
            name = "FFmpeg"
        elif key == "ytdlp":
            title = "Удалить загрузчик по ссылке?"
            name = "yt-dlp"
        elif key == "cuda":
            title = "Удалить CUDA-ускорение?"
            name = "CUDA-компоненты"
        else:
            title = "Удалить AI-движок?"
            name = "llama.cpp"
        if key == "cuda":
            consequence = (
                "Qwen3-VL вернётся на Vulkan/CPU, Whisper — на процессор. "
                "Анализ продолжит работать."
            )
        elif key == "ytdlp":
            consequence = "Скачивание видео по ссылке станет недоступно до повторной установки."
        else:
            consequence = "Анализ и экспорт станут недоступны до повторной установки."
        dialog = ConfirmDialog(
            title,
            f"{name} будет удалён из папки компонентов приложения. {consequence}",
            "Удалить",
            danger=True,
            parent=self,
        )
        if dialog.exec() != ConfirmDialog.Accepted:
            return
        try:
            self.components.remove_component(key)
        except Exception as exc:
            show_error(self, exc, title="Не удалось удалить компонент")
            return
        self.refresh()
        self.changed.emit()
        self.notify.emit("Компонент удалён", name, "success")

    def _activate_model(self, kind: str, model_id: str) -> None:
        if kind == "vlm":
            self.settings.set("analysis.vlm_model_id", model_id)
        else:
            self.settings.set("analysis.whisper_model", model_id)
        self.refresh()
        self.notify.emit(
            "Модель выбрана",
            "Она будет использоваться в следующих анализах.",
            "success",
        )
