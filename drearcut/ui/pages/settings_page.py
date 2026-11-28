"""Settings: analysis defaults, export defaults, privacy, logs."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ... import __version__
from ...config import DEFAULT_SETTINGS, get_settings
from ...core.components import ComponentManager
from ...core.database import Database
from ...core.download_utils import free_space_bytes
from ...core.encoders import ENCODER_CHOICES
from ...core.hardware import detect_hardware
from ...core.model_manager import ModelManager, WHISPER_CATALOG
from ...i18n import LANGUAGES
from ...links import DONATION_URL
from ...paths import data_root, logs_dir
from .. import theme
from ..dialogs import ConfirmDialog, show_about, show_error
from ..widgets import Card, PageHeader, format_bytes, section_header


class SettingsPage(QWidget):
    notify = Signal(str, str, str)
    settingsChanged = Signal()

    def __init__(
        self,
        db: Database,
        models: ModelManager,
        components: ComponentManager | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.db = db
        self.models = models
        self.components = components or ComponentManager()
        self.settings = get_settings()
        self.hardware = detect_hardware()
        self._loading = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(30, 26, 30, 34)
        layout.setSpacing(16)
        scroll.setWidget(content)
        outer.addWidget(scroll)

        save_button = QPushButton("Сохранить настройки")
        save_button.setProperty("variant", "primary")
        save_button.setCursor(Qt.PointingHandCursor)
        save_button.clicked.connect(self.save)
        layout.addWidget(
            PageHeader(
                "Настройки",
                "Параметры анализа, экспорта и хранения данных. Изменения применяются "
                "к новым задачам.",
                save_button,
            )
        )

        # Interface --------------------------------------------------------
        interface_card = Card()
        interface_layout = QVBoxLayout(interface_card)
        interface_layout.setContentsMargins(18, 15, 18, 15)
        interface_layout.setSpacing(11)
        interface_layout.addWidget(
            section_header(
                "Интерфейс",
                "Язык приложения. Новый язык применится после перезапуска.",
            )
        )
        language_row = QHBoxLayout()
        language_row.setSpacing(10)
        language_row.addWidget(QLabel("Язык интерфейса"))
        self.ui_language_combo = QComboBox()
        self.ui_language_combo.setObjectName("uiLanguageCombo")
        for key, label in LANGUAGES.items():
            self.ui_language_combo.addItem(label, key)
        self.ui_language_combo.setMinimumWidth(180)
        language_row.addWidget(self.ui_language_combo)
        language_row.addStretch(1)
        interface_layout.addLayout(language_row)
        layout.addWidget(interface_card)

        # Brand kit --------------------------------------------------------
        brand_card = Card()
        brand_layout = QVBoxLayout(brand_card)
        brand_layout.setContentsMargins(18, 15, 18, 15)
        brand_layout.setSpacing(11)
        brand_layout.addWidget(
            section_header(
                "Фирменный стиль",
                "Логотип, ник и акцентный цвет для видео, обложек и подписей.",
            )
        )
        logo_row = QHBoxLayout()
        logo_row.setSpacing(8)
        self.brand_logo_edit = QLineEdit()
        self.brand_logo_edit.setPlaceholderText("PNG или JPG с прозрачным фоном")
        logo_row.addWidget(self.brand_logo_edit, 1)
        logo_browse = QPushButton("Выбрать…")
        logo_browse.setCursor(Qt.PointingHandCursor)
        logo_browse.clicked.connect(self._browse_brand_logo)
        logo_row.addWidget(logo_browse)
        brand_layout.addLayout(logo_row)
        self.brand_logo_checkbox = QCheckBox("Добавлять логотип на видео")
        brand_layout.addWidget(self.brand_logo_checkbox)
        brand_grid = QGridLayout()
        brand_grid.setHorizontalSpacing(14)
        brand_grid.setVerticalSpacing(10)
        brand_grid.addWidget(QLabel("Ник или ссылка"), 0, 0)
        self.brand_handle_edit = QLineEdit()
        self.brand_handle_edit.setPlaceholderText("@mrdrear")
        brand_grid.addWidget(self.brand_handle_edit, 0, 1)
        brand_grid.addWidget(QLabel("Акцентный цвет"), 0, 2)
        self.brand_accent_edit = QLineEdit()
        self.brand_accent_edit.setPlaceholderText("#8B5CF6")
        self.brand_accent_edit.setMaxLength(7)
        brand_grid.addWidget(self.brand_accent_edit, 0, 3)
        brand_grid.addWidget(QLabel("Позиция логотипа"), 1, 0)
        self.brand_position_combo = QComboBox()
        for key, label in (
            ("top_right", "Сверху справа"),
            ("top_left", "Сверху слева"),
            ("bottom_right", "Снизу справа"),
            ("bottom_left", "Снизу слева"),
        ):
            self.brand_position_combo.addItem(label, key)
        brand_grid.addWidget(self.brand_position_combo, 1, 1)
        brand_grid.addWidget(QLabel("Прозрачность"), 1, 2)
        self.brand_opacity_spin = QDoubleSpinBox()
        self.brand_opacity_spin.setRange(0.1, 1.0)
        self.brand_opacity_spin.setSingleStep(0.05)
        self.brand_opacity_spin.setDecimals(2)
        brand_grid.addWidget(self.brand_opacity_spin, 1, 3)
        brand_grid.setColumnStretch(1, 1)
        brand_grid.setColumnStretch(3, 1)
        brand_layout.addLayout(brand_grid)
        layout.addWidget(brand_card)

        # Analysis ---------------------------------------------------------
        analysis_card = Card()
        analysis_layout = QVBoxLayout(analysis_card)
        analysis_layout.setContentsMargins(18, 15, 18, 15)
        analysis_layout.setSpacing(11)
        analysis_layout.addWidget(
            section_header(
                "Анализ",
                "Модели, язык речи и требования к клипам по умолчанию.",
            )
        )
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)

        grid.addWidget(QLabel("Модель понимания видео"), 0, 0)
        self.vlm_combo = QComboBox()
        for descriptor in self.models.list_descriptors(self.hardware):
            suffix = "" if self.models.is_installed(descriptor.id) else " · не установлена"
            self.vlm_combo.addItem(descriptor.display_name + suffix, descriptor.id)
        grid.addWidget(self.vlm_combo, 0, 1)
        grid.addWidget(QLabel("Модель Whisper"), 0, 2)
        self.whisper_combo = QComboBox()
        for key, info in WHISPER_CATALOG.items():
            suffix = "" if self.models.whisper_installed(key) else " · не установлена"
            self.whisper_combo.addItem(info["name"] + suffix, key)
        grid.addWidget(self.whisper_combo, 0, 3)

        grid.addWidget(QLabel("Язык речи"), 1, 0)
        self.language_combo = QComboBox()
        for key, label in (
            ("auto", "Определять автоматически"),
            ("ru", "Русский"),
            ("en", "English"),
            ("uk", "Українська"),
            ("de", "Deutsch"),
            ("fr", "Français"),
            ("es", "Español"),
            ("it", "Italiano"),
            ("pt", "Português"),
            ("pl", "Polski"),
            ("tr", "Türkçe"),
            ("ja", "日本語"),
            ("ko", "한국어"),
            ("zh", "中文"),
        ):
            self.language_combo.addItem(label, key)
        grid.addWidget(self.language_combo, 1, 1)
        grid.addWidget(QLabel("Устройство Whisper"), 1, 2)
        self.whisper_device_combo = QComboBox()
        for key, label in (
            ("auto", "Автоматически"),
            ("cuda", "Видеокарта (CUDA)"),
            ("cpu", "Процессор"),
        ):
            self.whisper_device_combo.addItem(label, key)
        grid.addWidget(self.whisper_device_combo, 1, 3)

        grid.addWidget(QLabel("Клипов за анализ"), 2, 0)
        self.count_spin = QSpinBox()
        self.count_spin.setRange(2, 30)
        grid.addWidget(self.count_spin, 2, 1)
        grid.addWidget(QLabel("Целевая длина"), 2, 2)
        self.preferred_spin = QSpinBox()
        self.preferred_spin.setRange(8, 120)
        self.preferred_spin.setSuffix(" с")
        grid.addWidget(self.preferred_spin, 2, 3)

        grid.addWidget(QLabel("Минимальная длина"), 3, 0)
        self.min_spin = QSpinBox()
        self.min_spin.setRange(4, 120)
        self.min_spin.setSuffix(" с")
        grid.addWidget(self.min_spin, 3, 1)
        grid.addWidget(QLabel("Максимальная длина"), 3, 2)
        self.max_spin = QSpinBox()
        self.max_spin.setRange(10, 180)
        self.max_spin.setSuffix(" с")
        grid.addWidget(self.max_spin, 3, 3)

        grid.addWidget(QLabel("Ускорение VLM"), 4, 0)
        self.llama_backend_combo = QComboBox()
        for key, label in (
            ("auto", "Автоматически (CUDA → Vulkan → CPU)"),
            ("cuda", "CUDA (NVIDIA)"),
            ("vulkan", "Vulkan (универсально)"),
            ("cpu", "Только процессор"),
        ):
            self.llama_backend_combo.addItem(label, key)
        grid.addWidget(self.llama_backend_combo, 4, 1)
        grid.addWidget(QLabel("Слои VLM на GPU"), 4, 2)
        self.llama_layers_combo = QComboBox()
        for key, label in (
            ("auto", "Автоматически (подгонка под VRAM)"),
            ("all", "Все слои"),
            ("0", "Не выгружать (CPU)"),
        ):
            self.llama_layers_combo.addItem(label, key)
        grid.addWidget(self.llama_layers_combo, 4, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        analysis_layout.addLayout(grid)

        self.gpu_status_label = QLabel("")
        self.gpu_status_label.setObjectName("tinyMuted")
        self.gpu_status_label.setWordWrap(True)
        analysis_layout.addWidget(self.gpu_status_label)

        self.vlm_checkbox = QCheckBox("Использовать Qwen3-VL для семантического отбора")
        analysis_layout.addWidget(self.vlm_checkbox)
        self.fallback_checkbox = QCheckBox(
            "Разрешить быстрый режим по звуку и картинке, если Qwen3-VL недоступна "
            "(клипы будут помечены как сигнальные)"
        )
        analysis_layout.addWidget(self.fallback_checkbox)
        self.diarization_checkbox = QCheckBox("Определять спикеров в диалогах")
        self.diarization_checkbox.setToolTip(
            "Локальная диаризация: размечает реплики как S1, S2 и помогает "
            "в интервью, подкастах и стримах."
        )
        analysis_layout.addWidget(self.diarization_checkbox)
        self.object_tracking_checkbox = QCheckBox(
            "Отслеживать объекты, если лиц нет в кадре"
        )
        self.object_tracking_checkbox.setToolTip(
            "Стабилизирует кадрирование на продуктах, питомцах и игровом HUD."
        )
        analysis_layout.addWidget(self.object_tracking_checkbox)
        layout.addWidget(analysis_card)

        # Export -----------------------------------------------------------
        export_card = Card()
        export_layout = QVBoxLayout(export_card)
        export_layout.setContentsMargins(18, 15, 18, 15)
        export_layout.setSpacing(11)
        export_layout.addWidget(
            section_header("Экспорт", "Формат по умолчанию для новых клипов.")
        )
        export_grid = QGridLayout()
        export_grid.setHorizontalSpacing(14)
        export_grid.setVerticalSpacing(10)
        export_grid.addWidget(QLabel("Платформа"), 0, 0)
        self.preset_combo = QComboBox()
        from ...core.presets import list_presets

        for preset in list_presets():
            self.preset_combo.addItem(preset.name, preset.id)
        self.preset_combo.currentIndexChanged.connect(self._preset_changed)
        export_grid.addWidget(self.preset_combo, 0, 1)
        export_grid.addWidget(QLabel("FPS"), 0, 2)
        self.fps_combo = QComboBox()
        for fps in (24, 25, 30, 50, 60):
            self.fps_combo.addItem(f"{fps} кадр/с", fps)
        export_grid.addWidget(self.fps_combo, 0, 3)

        export_grid.addWidget(QLabel("Ширина"), 1, 0)
        self.width_spin = QSpinBox()
        self.width_spin.setRange(360, 2160)
        self.width_spin.setSingleStep(2)
        export_grid.addWidget(self.width_spin, 1, 1)
        export_grid.addWidget(QLabel("Высота"), 1, 2)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(640, 3840)
        self.height_spin.setSingleStep(2)
        export_grid.addWidget(self.height_spin, 1, 3)

        export_grid.addWidget(QLabel("Кодировщик"), 2, 0)
        self.encoder_combo = QComboBox()
        for codec, label in ENCODER_CHOICES:
            self.encoder_combo.addItem(label, codec)
        self.encoder_combo.setToolTip(
            "Авто выбирает самый быстрый доступный аппаратный кодировщик и "
            "откатывается на x264, если он не работает."
        )
        export_grid.addWidget(self.encoder_combo, 2, 1, 1, 3)

        export_grid.addWidget(QLabel("Папка экспорта"), 3, 0)
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("По умолчанию: данные приложения / exports")
        export_grid.addWidget(self.output_edit, 3, 1, 1, 3)
        export_grid.setColumnStretch(1, 1)
        export_grid.setColumnStretch(3, 1)
        export_layout.addLayout(export_grid)
        self.subtitles_checkbox = QCheckBox("Добавлять субтитры по умолчанию")
        export_layout.addWidget(self.subtitles_checkbox)
        self.srt_checkbox = QCheckBox("Сохранять SRT рядом с видео")
        export_layout.addWidget(self.srt_checkbox)
        self.metadata_checkbox = QCheckBox("Сохранять описание и хештеги (.txt)")
        export_layout.addWidget(self.metadata_checkbox)
        self.normalize_checkbox = QCheckBox("Нормализовать громкость до −14 LUFS")
        export_layout.addWidget(self.normalize_checkbox)
        layout.addWidget(export_card)

        # Privacy / storage ------------------------------------------------
        storage_card = Card()
        storage_layout = QVBoxLayout(storage_card)
        storage_layout.setContentsMargins(18, 15, 18, 15)
        storage_layout.setSpacing(10)
        storage_layout.addWidget(
            section_header(
                "Данные и приватность",
                "Проекты, транскрипты и оценки хранятся только на этом компьютере.",
            )
        )
        self.storage_label = QLabel("")
        self.storage_label.setObjectName("muted")
        self.storage_label.setWordWrap(True)
        storage_layout.addWidget(self.storage_label)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        open_data = QPushButton("Открыть папку данных")
        open_data.setCursor(Qt.PointingHandCursor)
        open_data.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(data_root())))
        )
        buttons.addWidget(open_data)
        open_logs = QPushButton("Журнал приложения")
        open_logs.setCursor(Qt.PointingHandCursor)
        open_logs.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(logs_dir())))
        )
        buttons.addWidget(open_logs)
        clear_feedback = QPushButton("Сбросить персонализацию")
        clear_feedback.setCursor(Qt.PointingHandCursor)
        clear_feedback.clicked.connect(self._clear_feedback)
        buttons.addWidget(clear_feedback)
        reset = QPushButton("Сбросить настройки")
        reset.setProperty("variant", "danger")
        reset.setCursor(Qt.PointingHandCursor)
        reset.clicked.connect(self._reset_settings)
        buttons.addWidget(reset)
        buttons.addStretch(1)
        storage_layout.addLayout(buttons)
        layout.addWidget(storage_card)

        # About ------------------------------------------------------------
        about_card = Card(soft=True)
        about_layout = QHBoxLayout(about_card)
        about_layout.setContentsMargins(18, 13, 18, 13)
        about_text = QVBoxLayout()
        about_text.setSpacing(2)
        name = QLabel(f"DrearCut AI by Mr Drear · версия {__version__}")
        name.setStyleSheet("font-weight: 600; color: #F5F1FF;")
        about_text.addWidget(name)
        about_sub = QLabel(
            "Локальный анализ видео · Qwen3-VL · Whisper · llama.cpp · FFmpeg"
        )
        about_sub.setObjectName("tinyMuted")
        about_text.addWidget(about_sub)
        about_layout.addLayout(about_text, 1)
        support_button = QPushButton("♥ Поддержать проект")
        support_button.setCursor(Qt.PointingHandCursor)
        support_button.setToolTip("Открыть DonationAlerts и поддержать разработку")
        support_button.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(DONATION_URL))
        )
        about_layout.addWidget(support_button)
        about_button = QPushButton("О приложении")
        about_button.setCursor(Qt.PointingHandCursor)
        about_button.clicked.connect(lambda: show_about(self, __version__))
        about_layout.addWidget(about_button)
        layout.addWidget(about_card)
        layout.addStretch(1)

        self.load_values()

    # ------------------------------------------------------------------
    def load_values(self) -> None:
        self._loading = True
        settings = self.settings
        def set_combo(combo: QComboBox, value) -> None:
            index = combo.findData(value)
            if index >= 0:
                combo.setCurrentIndex(index)

        set_combo(self.ui_language_combo, settings.get("ui.language", "ru"))
        self.brand_logo_edit.setText(str(settings.get("brand.logo_path", "") or ""))
        self.brand_logo_checkbox.setChecked(
            bool(settings.get("brand.logo_enabled", False))
        )
        self.brand_handle_edit.setText(str(settings.get("brand.handle", "") or ""))
        self.brand_accent_edit.setText(
            str(settings.get("brand.accent", "#8B5CF6") or "#8B5CF6")
        )
        set_combo(
            self.brand_position_combo,
            str(settings.get("brand.logo_position", "top_right")),
        )
        self.brand_opacity_spin.setValue(
            float(settings.get("brand.logo_opacity", 0.85) or 0.85)
        )
        set_combo(self.vlm_combo, settings.get("analysis.vlm_model_id", "qwen3-vl-2b-q4"))
        set_combo(self.whisper_combo, settings.get("analysis.whisper_model", "small"))
        set_combo(self.language_combo, settings.get("analysis.language", "auto"))
        set_combo(self.whisper_device_combo, settings.get("models.whisper_device", "auto"))
        set_combo(self.llama_backend_combo, settings.get("models.llama_backend", "auto"))
        layers = settings.get("models.llama_gpu_layers", "auto")
        layers_key = str(layers)
        if self.llama_layers_combo.findData(layers_key) < 0:
            self.llama_layers_combo.addItem(f"{layers_key} слоёв", layers_key)
        set_combo(self.llama_layers_combo, layers_key)
        set_combo(self.preset_combo, settings.get("export.preset_id", "tiktok"))
        self.count_spin.setValue(int(settings.get("analysis.max_candidates", 10)))
        self.preferred_spin.setValue(
            int(settings.get("analysis.preferred_clip_seconds", 38))
        )
        self.min_spin.setValue(int(settings.get("analysis.min_clip_seconds", 12)))
        self.max_spin.setValue(int(settings.get("analysis.max_clip_seconds", 75)))
        self.vlm_checkbox.setChecked(bool(settings.get("analysis.analyze_with_vlm", True)))
        self.fallback_checkbox.setChecked(
            bool(settings.get("analysis.allow_signal_fallback", False))
        )
        self.diarization_checkbox.setChecked(
            bool(settings.get("analysis.diarization", True))
        )
        self.object_tracking_checkbox.setChecked(
            bool(settings.get("analysis.object_tracking", True))
        )
        self.width_spin.setValue(int(settings.get("export.width", 1080)))
        self.height_spin.setValue(int(settings.get("export.height", 1920)))
        set_combo(self.fps_combo, int(settings.get("export.fps", 30)))
        set_combo(
            self.encoder_combo,
            str(settings.get("export.video_encoder", "auto")),
        )
        self.output_edit.setText(str(settings.get("export.output_dir", "") or ""))
        self.subtitles_checkbox.setChecked(bool(settings.get("export.subtitles", True)))
        self.srt_checkbox.setChecked(bool(settings.get("export.save_srt", True)))
        self.metadata_checkbox.setChecked(
            bool(settings.get("export.save_metadata", True))
        )
        self.normalize_checkbox.setChecked(
            bool(settings.get("export.normalize_audio", True))
        )
        try:
            free = free_space_bytes(data_root())
        except Exception:
            free = 0
        stats = self.db.stats()
        self.storage_label.setText(
            f"Папка данных: {data_root()} · свободно {format_bytes(free)}. "
            f"Проектов: {stats.get('projects', 0)}, клипов: {stats.get('clips', 0)}, "
            f"экспортов: {stats.get('exports', 0)}."
        )
        self._refresh_gpu_status()
        self._loading = False

    def _refresh_gpu_status(self) -> None:
        hardware = self.hardware
        gpu = hardware.gpu_name or "видеокарта не найдена"
        if hardware.vram_total_mb:
            gpu += f" · {hardware.vram_total_mb / 1024:.1f} ГБ"
        if hardware.compute_capability:
            gpu += f" · compute {hardware.compute_capability}"
        try:
            runtimes = self.components.llama_runtime_paths()
            preferred = self.components.preferred_llama_variant() or "не установлен"
            cuda_ready = self.components.cuda_runtime_ready()
            cuda_variant = self.components.cuda_variant()
        except Exception:
            runtimes = {}
            preferred = "не установлен"
            cuda_ready = False
            cuda_variant = ""
        runtime_text = ", ".join(sorted(runtimes)) if runtimes else "не установлены"
        cuda_text = (
            f"CUDA runtime найден ({cuda_variant})"
            if cuda_ready
            else f"CUDA runtime не установлен ({cuda_variant} — опционально)"
        )
        self.gpu_status_label.setText(
            f"Видеокарта: {gpu}. Движки: {runtime_text}. Активный: {preferred}. "
            f"{cuda_text}. Whisper использует CUDA, когда доступны cuBLAS/cuDART."
        )
        lowered = (hardware.gpu_name or "").lower()
        if "amd" in lowered or "radeon" in lowered or "intel" in lowered:
            self.gpu_status_label.setText(
                self.gpu_status_label.text()
                + " AMD/Intel: распознавание речи работает на CPU в режиме beta."
            )

    def _browse_brand_logo(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Логотип бренда",
            self.brand_logo_edit.text().strip() or str(Path.home()),
            "Изображения (*.png *.jpg *.jpeg *.webp)",
        )
        if path:
            self.brand_logo_edit.setText(path)

    def _preset_changed(self) -> None:
        if self._loading:
            return
        from ...core.presets import get_preset

        preset = get_preset(str(self.preset_combo.currentData()))
        self.width_spin.setValue(preset.width)
        self.height_spin.setValue(preset.height)
        index = self.fps_combo.findData(preset.fps)
        if index >= 0:
            self.fps_combo.setCurrentIndex(index)

    def save(self) -> None:
        if self.min_spin.value() >= self.max_spin.value():
            QMessageBox.warning(
                self,
                "Проверьте длину клипов",
                "Минимальная длина должна быть меньше максимальной.",
            )
            return
        values = {
            "ui": {
                "language": str(self.ui_language_combo.currentData()),
            },
            "brand": {
                "logo_path": self.brand_logo_edit.text().strip(),
                "logo_enabled": self.brand_logo_checkbox.isChecked(),
                "handle": self.brand_handle_edit.text().strip(),
                "accent": self.brand_accent_edit.text().strip() or "#8B5CF6",
                "logo_position": str(self.brand_position_combo.currentData()),
                "logo_opacity": round(self.brand_opacity_spin.value(), 2),
            },
            "analysis": {
                "vlm_model_id": str(self.vlm_combo.currentData()),
                "whisper_model": str(self.whisper_combo.currentData()),
                "language": str(self.language_combo.currentData()),
                "max_candidates": int(self.count_spin.value()),
                "preferred_clip_seconds": float(self.preferred_spin.value()),
                "min_clip_seconds": float(self.min_spin.value()),
                "max_clip_seconds": float(self.max_spin.value()),
                "analyze_with_vlm": self.vlm_checkbox.isChecked(),
                "allow_signal_fallback": self.fallback_checkbox.isChecked(),
                "diarization": self.diarization_checkbox.isChecked(),
                "object_tracking": self.object_tracking_checkbox.isChecked(),
            },
            "models": {
                "whisper_device": str(self.whisper_device_combo.currentData()),
                "llama_backend": str(self.llama_backend_combo.currentData()),
                "llama_gpu_layers": str(self.llama_layers_combo.currentData()),
            },
            "export": {
                "preset_id": str(self.preset_combo.currentData()),
                "width": int(self.width_spin.value()),
                "height": int(self.height_spin.value()),
                "fps": int(self.fps_combo.currentData()),
                "video_encoder": str(self.encoder_combo.currentData()),
                "output_dir": self.output_edit.text().strip(),
                "subtitles": self.subtitles_checkbox.isChecked(),
                "save_srt": self.srt_checkbox.isChecked(),
                "save_metadata": self.metadata_checkbox.isChecked(),
                "normalize_audio": self.normalize_checkbox.isChecked(),
            },
        }
        try:
            self.settings.update(values)
        except Exception as exc:
            show_error(self, exc, title="Не удалось сохранить настройки")
            return
        self.settingsChanged.emit()
        self.notify.emit(
            "Настройки сохранены",
            "Изменения применятся к новым задачам анализа и экспорта.",
            "success",
        )
        self.load_values()

    def _clear_feedback(self) -> None:
        dialog = ConfirmDialog(
            "Сбросить персонализацию?",
            "Все оценки «нравится / не нравится» будут удалены. Проекты и клипы "
            "останутся на месте. Это действие нельзя отменить.",
            "Сбросить",
            danger=True,
            parent=self,
        )
        if dialog.exec() != ConfirmDialog.Accepted:
            return
        try:
            self.db.clear_feedback()
        except Exception as exc:
            show_error(self, exc, title="Не удалось очистить оценки")
            return
        self.notify.emit(
            "Персонализация сброшена",
            "Новые анализы начнутся с нейтральных предпочтений.",
            "success",
        )

    def _reset_settings(self) -> None:
        dialog = ConfirmDialog(
            "Сбросить настройки?",
            "Все параметры вернутся к значениям по умолчанию. Проекты, клипы и модели "
            "не пострадают.",
            "Сбросить",
            danger=True,
            parent=self,
        )
        if dialog.exec() != ConfirmDialog.Accepted:
            return
        for section in ("analysis", "export", "models", "paths", "power"):
            self.settings.reset_section(section)
        self.load_values()
        self.settingsChanged.emit()
        self.notify.emit("Настройки сброшены", "", "success")
