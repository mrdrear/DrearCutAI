"""Local model catalog, verified downloads and faster-whisper model storage."""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Callable, Iterable

import requests

from ..errors import ModelDownloadError, ModelNotInstalledError
from ..paths import find_whisper_models, models_dir
from .download_utils import (
    CancelledDownload,
    download_file,
    ensure_space,
    format_gib,
    sha256_file,
)
from .models import HardwareInfo, ModelDescriptor

log = logging.getLogger(__name__)

ProgressCallback = Callable[[dict], None]
HF = "https://huggingface.co"


@dataclass(frozen=True)
class ModelFile:
    remote: str
    local: str
    size: int
    sha256: str = ""


@dataclass(frozen=True)
class VlmModel:
    id: str
    name: str
    repo_id: str
    files: tuple[ModelFile, ...]
    parameters: str
    quant: str
    min_ram_gb: float
    recommended_ram_gb: float
    min_vram_gb: float
    recommended_vram_gb: float
    quality: str
    description: str
    license: str = "Apache-2.0"
    context: int = 8192

    @property
    def approximate_size(self) -> int:
        return sum(file.size for file in self.files)

    @property
    def model_file(self) -> ModelFile:
        return next(file for file in self.files if file.remote.endswith(".gguf") and "mmproj" not in file.remote.lower())

    @property
    def mmproj_file(self) -> ModelFile:
        return next(file for file in self.files if "mmproj" in file.remote.lower())

    def compatible_note(self, hardware: HardwareInfo | None) -> tuple[str, str]:
        if hardware is None:
            return "unknown", "Проверка оборудования недоступна"
        if hardware.ram_total_gb < self.min_ram_gb:
            return "too_heavy", f"Нужно минимум {self.min_ram_gb:.0f} ГБ RAM"
        if self.parameters.startswith("8") and hardware.ram_total_gb < 24:
            return "slow", "Может работать, но на этой системе будет медленно"
        if hardware.vram_total_mb and hardware.vram_total_mb / 1024 < self.min_vram_gb:
            return "partial_gpu", "Часть слоёв будет работать на CPU"
        return "compatible", "Совместимо с этим компьютером"


VLM_CATALOG: dict[str, VlmModel] = {
    "qwen3-vl-2b-q4": VlmModel(
        id="qwen3-vl-2b-q4",
        name="Qwen3-VL 2B · Q4",
        repo_id="Qwen/Qwen3-VL-2B-Instruct-GGUF",
        files=(
            ModelFile(
                "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
                "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
                1_107_409_952,
                "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae",
            ),
            ModelFile(
                "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
                "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf",
                445_053_216,
                "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82",
            ),
        ),
        parameters="2B",
        quant="Q4_K_M",
        min_ram_gb=6.0,
        recommended_ram_gb=8.0,
        min_vram_gb=2.0,
        recommended_vram_gb=3.0,
        quality="light",
        description="Быстрый выбор для 4–8 ГБ VRAM. Хорошо понимает действия в кадре и речь. Рекомендуется по умолчанию.",
    ),
    "qwen3-vl-4b-q4": VlmModel(
        id="qwen3-vl-4b-q4",
        name="Qwen3-VL 4B · Q4",
        repo_id="Qwen/Qwen3-VL-4B-Instruct-GGUF",
        files=(
            ModelFile(
                "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                2_497_281_664,
                "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a",
            ),
            ModelFile(
                "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
                "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf",
                453_974_304,
                "30ba2c7dd3127a4561b6cba9d13d0f711c91bdb38742e2f56d73c8cb596bd06d",
            ),
        ),
        parameters="4B",
        quant="Q4_K_M",
        min_ram_gb=10.0,
        recommended_ram_gb=16.0,
        min_vram_gb=4.0,
        recommended_vram_gb=6.0,
        quality="balanced",
        description="Более точное понимание контекста и юмора. На 4 ГБ VRAM работает частично на CPU.",
    ),
    "qwen3-vl-8b-q4": VlmModel(
        id="qwen3-vl-8b-q4",
        name="Qwen3-VL 8B · Q4",
        repo_id="Qwen/Qwen3-VL-8B-Instruct-GGUF",
        files=(
            ModelFile(
                "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                5_027_784_800,
                "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2",
            ),
            ModelFile(
                "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
                "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf",
                752_289_728,
                "c6ba85508d82f42590e6eb77d5340369ab6fecf107a7561d809523d8aa5f3bfd",
            ),
        ),
        parameters="8B",
        quant="Q4_K_M",
        min_ram_gb=16.0,
        recommended_ram_gb=24.0,
        min_vram_gb=8.0,
        recommended_vram_gb=12.0,
        quality="quality",
        description="Максимальное качество среди встроенных моделей. Требует мощный GPU и много RAM.",
    ),
}


WHISPER_CATALOG: dict[str, dict] = {
    "tiny": {
        "name": "Whisper Tiny",
        "repo": "Systran/faster-whisper-tiny",
        "size": 75_000_000,
        "description": "Самый быстрый, базовая точность. Для чернового анализа.",
        "license": "MIT",
    },
    "base": {
        "name": "Whisper Base",
        "repo": "Systran/faster-whisper-base",
        "size": 145_000_000,
        "description": "Быстрое распознавание с приемлемой точностью.",
        "license": "MIT",
    },
    "small": {
        "name": "Whisper Small",
        "repo": "Systran/faster-whisper-small",
        "size": 485_000_000,
        "description": "Рекомендуется для CPU и 4 ГБ VRAM. Хорошо понимает русский и английский.",
        "license": "MIT",
    },
    "medium": {
        "name": "Whisper Medium",
        "repo": "Systran/faster-whisper-medium",
        "size": 1_530_000_000,
        "description": "Выше точность, особенно на сложной речи и шуме. Заметно медленнее.",
        "license": "MIT",
    },
    "large-v3": {
        "name": "Whisper Large v3",
        "repo": "Systran/faster-whisper-large-v3",
        "size": 3_100_000_000,
        "description": "Максимальная точность. Нужен GPU и много памяти.",
        "license": "MIT",
    },
}

WHISPER_ALLOWED_SUFFIXES = {
    ".bin",
    ".json",
    ".txt",
    ".model",
    ".yaml",
    ".yml",
}


class ModelManager:
    """Install and verify GGUF vision models and CTranslate2 Whisper models."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else models_dir()
        self.vlm_root = self.root / "vlm"
        self.whisper_root = find_whisper_models()
        self.vlm_root.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.vlm_root / "installed.json"
        self._manifest: dict[str, dict] = self._load_manifest()

    # ------------------------------------------------------------------
    # Catalog / descriptions
    # ------------------------------------------------------------------
    @staticmethod
    def list_vlm() -> list[VlmModel]:
        return list(VLM_CATALOG.values())

    @staticmethod
    def get_vlm(model_id: str) -> VlmModel:
        try:
            return VLM_CATALOG[model_id]
        except KeyError as exc:
            raise ModelNotInstalledError(
                f"Модель «{model_id}» отсутствует в каталоге DrearCut AI."
            ) from exc

    def descriptor(self, model: VlmModel, hardware: HardwareInfo | None = None) -> ModelDescriptor:
        note, _ = model.compatible_note(hardware)
        installed = self.is_installed(model.id)
        return ModelDescriptor(
            id=model.id,
            display_name=model.name,
            kind="vlm",
            size_bytes=model.approximate_size,
            description=model.description,
            license=model.license,
            repo_id=model.repo_id,
            files=[
                {"name": f.local, "size": f.size, "sha256": f.sha256}
                for f in model.files
            ],
            recommended_ram_gb=model.recommended_ram_gb,
            recommended_vram_gb=model.recommended_vram_gb,
            quality=f"{model.quality.title()} · {note}",
            installed_paths=[str(p) for p in self.installed_paths(model.id)] if installed else [],
            status="installed" if installed else "not_installed",
        )

    def list_descriptors(self, hardware: HardwareInfo | None = None) -> list[ModelDescriptor]:
        return [self.descriptor(model, hardware) for model in VLM_CATALOG.values()]

    def recommend(self, hardware: HardwareInfo | None) -> tuple[str, str]:
        if hardware is None:
            return "qwen3-vl-2b-q4", "qwen3-vl-4b-q4"
        ram = hardware.ram_total_gb
        vram = hardware.vram_total_mb / 1024 if hardware.vram_total_mb else 0
        if ram >= 24 and vram >= 10:
            return "qwen3-vl-8b-q4", "qwen3-vl-4b-q4"
        if ram >= 14 and vram >= 6:
            return "qwen3-vl-4b-q4", "qwen3-vl-2b-q4"
        return "qwen3-vl-2b-q4", "qwen3-vl-4b-q4"

    # ------------------------------------------------------------------
    # Install / locate / verify
    # ------------------------------------------------------------------
    def model_dir(self, model_id: str) -> Path:
        return self.vlm_root / model_id

    def is_installed(self, model_id: str, verify_size: bool = True) -> bool:
        if model_id not in VLM_CATALOG:
            return False
        folder = self.model_dir(model_id)
        if not folder.is_dir():
            return False
        for file in VLM_CATALOG[model_id].files:
            path = folder / file.local
            if not path.is_file():
                return False
            if verify_size and path.stat().st_size != file.size:
                return False
        return True

    def installed_paths(self, model_id: str) -> tuple[Path, Path]:
        if not self.is_installed(model_id):
            raise ModelNotInstalledError(
                f"Модель {self.get_vlm(model_id).name} не установлена.",
                hint="Скачайте её в разделе «Настройки → AI и модели».",
            )
        model = self.get_vlm(model_id)
        folder = self.model_dir(model_id)
        return folder / model.model_file.local, folder / model.mmproj_file.local

    def find_any_installed(self, preferred: str = "qwen3-vl-2b-q4") -> tuple[str, Path, Path] | None:
        order = [preferred] + [key for key in VLM_CATALOG if key != preferred]
        for model_id in order:
            if self.is_installed(model_id):
                model_path, mmproj = self.installed_paths(model_id)
                return model_id, model_path, mmproj
        return None

    def install_vlm(
        self,
        model_id: str,
        progress: ProgressCallback | None = None,
        cancel: Event | None = None,
    ) -> tuple[Path, Path]:
        model = self.get_vlm(model_id)
        folder = self.model_dir(model_id)
        folder.mkdir(parents=True, exist_ok=True)
        total = model.approximate_size
        ensure_space(folder, total)
        completed_before = 0
        for file in model.files:
            if cancel is not None and cancel.is_set():
                raise CancelledDownload("Загрузка модели отменена")
            destination = folder / file.local
            if destination.is_file() and destination.stat().st_size == file.size:
                completed_before += file.size
                continue
            url = f"{HF}/{model.repo_id}/resolve/main/{file.remote}?download=true"
            label = f"Загрузка {model.name}"

            def _progress(done: int, file_total: int, speed: float, base=completed_before):
                self._emit(
                    progress,
                    "download",
                    label,
                    min(total, base + done),
                    total,
                    speed,
                    file.local,
                )

            try:
                download_file(
                    url,
                    destination,
                    expected_size=file.size,
                    expected_sha256=file.sha256,
                    progress=_progress,
                    cancel=cancel,
                )
            except CancelledDownload:
                raise
            except Exception as exc:
                log.exception("Model download failed: %s", file.remote)
                raise ModelDownloadError(
                    f"Не удалось скачать {file.local}: {exc}",
                    hint="Проверьте интернет и свободное место, затем повторите загрузку.",
                ) from exc
            completed_before += file.size
        self._manifest[model_id] = {
            "repo_id": model.repo_id,
            "installed_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
            "files": {
                file.local: {"size": file.size, "sha256": file.sha256}
                for file in model.files
            },
        }
        self._save_manifest()
        self._emit(progress, "done", "Модель установлена", total, total, 0)
        log.info("Installed VLM %s (%s)", model_id, format_gib(total))
        return self.installed_paths(model_id)

    def verify_vlm(
        self,
        model_id: str,
        progress: Callable[[float], None] | None = None,
        cancel: Event | None = None,
    ) -> bool:
        model = self.get_vlm(model_id)
        folder = self.model_dir(model_id)
        files = model.files
        total = model.approximate_size
        overall_done = 0
        for file in files:
            path = folder / file.local
            if not path.is_file() or path.stat().st_size != file.size:
                return False
            actual = sha256_file(
                path,
                cancel=cancel,
                progress=(
                    lambda value, base=overall_done: progress(
                        (base + value * file.size) / total
                    )
                    if progress
                    else None
                ),
            )
            if file.sha256 and actual.lower() != file.sha256.lower():
                log.error("Model hash mismatch for %s", path)
                return False
            overall_done += file.size
        return True

    def delete_vlm(self, model_id: str) -> None:
        folder = self.model_dir(model_id)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        self._manifest.pop(model_id, None)
        self._save_manifest()

    # ------------------------------------------------------------------
    # Whisper
    # ------------------------------------------------------------------
    def whisper_dir(self, model_name: str) -> Path:
        return self.whisper_root / model_name

    def whisper_installed(self, model_name: str) -> bool:
        folder = self.whisper_dir(model_name)
        return (folder / "model.bin").is_file() and (folder / "config.json").is_file()

    def whisper_local_path(self, model_name: str) -> str | None:
        return str(self.whisper_dir(model_name)) if self.whisper_installed(model_name) else None

    def install_whisper(
        self,
        model_name: str,
        progress: ProgressCallback | None = None,
        cancel: Event | None = None,
    ) -> Path:
        info = WHISPER_CATALOG.get(model_name)
        if not info:
            raise ModelDownloadError(f"Неизвестная модель Whisper: {model_name}")
        folder = self.whisper_dir(model_name)
        folder.mkdir(parents=True, exist_ok=True)
        ensure_space(folder, int(info["size"]))
        self._emit(progress, "metadata", "Получение списка файлов Whisper", 0, 0, 0)
        try:
            response = requests.get(
                f"{HF}/api/models/{info['repo']}/tree/main?recursive=true",
                timeout=30,
                headers={"User-Agent": "DrearCutAI/1.0"},
            )
            response.raise_for_status()
            tree = response.json()
        except Exception as exc:
            raise ModelDownloadError(
                "Не удалось получить информацию о модели Whisper.",
                hint="Проверьте подключение к интернету.",
            ) from exc
        files = [
            item
            for item in tree
            if item.get("type") == "file"
            and not item.get("path", "").startswith(".")
            and Path(item.get("path", "")).suffix.lower() in WHISPER_ALLOWED_SUFFIXES
        ]
        if not any(item["path"] == "model.bin" for item in files):
            raise ModelDownloadError("В репозитории Whisper не найден model.bin.")
        total_actual = sum(int(item.get("size") or 0) for item in files)
        total = total_actual or int(info["size"])
        done_base = 0
        for item in files:
            if cancel is not None and cancel.is_set():
                raise CancelledDownload("Загрузка Whisper отменена")
            relative = item["path"]
            destination = folder / relative
            size = int(item.get("size") or 0)
            if destination.is_file() and (not size or destination.stat().st_size == size):
                done_base += size
                continue
            url = f"{HF}/{info['repo']}/resolve/main/{relative}?download=true"
            label = f"Загрузка {info['name']}"

            def _progress(done: int, file_total: int, speed: float, base=done_base):
                self._emit(progress, "download", label, min(total, base + done), total, speed, relative)

            download_file(
                url,
                destination,
                expected_size=size,
                progress=_progress,
                cancel=cancel,
                retries=3,
            )
            done_base += size
        if not self.whisper_installed(model_name):
            raise ModelDownloadError("Файлы Whisper загружены, но модель неполная.")
        self._emit(progress, "done", "Whisper установлен", total, total, 0)
        return folder

    def delete_whisper(self, model_name: str) -> None:
        folder = self.whisper_dir(model_name)
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)

    def whisper_descriptors(self) -> list[ModelDescriptor]:
        result = []
        for key, info in WHISPER_CATALOG.items():
            installed = self.whisper_installed(key)
            result.append(
                ModelDescriptor(
                    id=key,
                    display_name=info["name"],
                    kind="whisper",
                    size_bytes=int(info["size"]),
                    description=info["description"],
                    license=info["license"],
                    repo_id=info["repo"],
                    installed_paths=[str(self.whisper_dir(key))] if installed else [],
                    status="installed" if installed else "not_installed",
                )
            )
        return result

    def installed_summary(self) -> dict:
        return {
            "vlm": [
                {"id": model.id, "name": model.name, "installed": self.is_installed(model.id)}
                for model in VLM_CATALOG.values()
            ],
            "whisper": [
                {"id": key, "name": info["name"], "installed": self.whisper_installed(key)}
                for key, info in WHISPER_CATALOG.items()
            ],
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _load_manifest(self) -> dict[str, dict]:
        try:
            if self._manifest_path.is_file():
                payload = json.loads(self._manifest_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    return payload
        except Exception:
            log.warning("Could not read model manifest", exc_info=True)
        return {}

    def _save_manifest(self) -> None:
        self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._manifest_path)

    @staticmethod
    def _emit(
        callback: ProgressCallback | None,
        phase: str,
        message: str,
        done: int,
        total: int,
        speed: float,
        detail: str = "",
    ) -> None:
        if not callback:
            return
        try:
            callback(
                {
                    "phase": phase,
                    "message": message,
                    "done": done,
                    "total": total,
                    "progress": (done / total) if total else 0.0,
                    "speed": speed,
                    "detail": detail,
                }
            )
        except Exception:
            log.debug("Model progress callback raised", exc_info=True)
