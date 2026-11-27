"""Self-contained FFmpeg and llama.cpp component installer.

The application never asks the user to install Python tools, FFmpeg or a local
model server manually.  Components are bundled in the Windows build when
possible and otherwise installed on demand into the app's managed data folder.
"""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Callable

from ..paths import (
    component_search_roots,
    find_ffmpeg,
    find_ffprobe,
    find_llama_runtime,
    managed_components_root,
    resources_dir,
)
from .download_utils import (
    CancelledDownload,
    download_file,
    ensure_space,
    format_gib,
    safe_extract_zip,
)

log = logging.getLogger(__name__)

DOWNLOAD_PROGRESS = Callable[[dict], None]


@dataclass(frozen=True)
class RuntimeVariant:
    id: str
    name: str
    url: str
    approx_size: int
    target: str
    description: str = ""
    requires: str = ""
    cudart_url: str = ""
    cudart_size: int = 0

    @property
    def download_size(self) -> int:
        return self.approx_size + self.cudart_size


LLAMA_BUILD = "b12810"
LLAMA_RELEASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}"
LLAMA_VARIANTS: dict[str, RuntimeVariant] = {
    "cpu": RuntimeVariant(
        id="cpu",
        name="CPU x64",
        url=f"{LLAMA_RELEASE}/llama-{LLAMA_BUILD}-bin-win-cpu-x64.zip",
        approx_size=25_324_700,
        target="cpu",
        description="Работает на любом компьютере. Медленнее, но самый надёжный режим.",
    ),
    "vulkan": RuntimeVariant(
        id="vulkan",
        name="Vulkan GPU",
        url=f"{LLAMA_RELEASE}/llama-{LLAMA_BUILD}-bin-win-vulkan-x64.zip",
        approx_size=39_301_547,
        target="vulkan",
        description="GPU-ускорение NVIDIA/AMD через Vulkan без установки CUDA.",
        requires="Vulkan-совместимый драйвер",
    ),
    "cuda124": RuntimeVariant(
        id="cuda124",
        name="CUDA 12.4 GPU",
        url=f"{LLAMA_RELEASE}/llama-{LLAMA_BUILD}-bin-win-cuda-12.4-x64.zip",
        approx_size=370_203_512,
        target="cuda124",
        description=(
            "Максимальная скорость на NVIDIA GTX 10/16 и RTX 20/30/40. "
            "CUDA-библиотеки также ускоряют Whisper."
        ),
        requires="NVIDIA, compute capability 6.1–8.9",
        cudart_url=f"{LLAMA_RELEASE}/cudart-llama-bin-win-cuda-12.4-x64.zip",
        cudart_size=391_443_627,
    ),
    "cuda135": RuntimeVariant(
        id="cuda135",
        name="CUDA 13.5 GPU",
        url=f"{LLAMA_RELEASE}/llama-{LLAMA_BUILD}-bin-win-cuda-13.5-x64.zip",
        approx_size=232_652_239,
        target="cuda135",
        description="Максимальная скорость на NVIDIA RTX 50 (Blackwell).",
        requires="NVIDIA RTX 50, compute capability 10.x/12.x",
        cudart_url=f"{LLAMA_RELEASE}/cudart-llama-bin-win-cuda-13.5-x64.zip",
        cudart_size=426_314_199,
    ),
}
# Kept for backwards compatibility with older callers/tests.
CUDART_URL = LLAMA_VARIANTS["cuda124"].cudart_url
CUDART_SIZE = LLAMA_VARIANTS["cuda124"].cudart_size

# CTranslate2 4.9.x is built against CUDA 12.  These files unlock the CUDA
# backend for faster-whisper; cudart is shipped with the CUDA 12.4 runtime.
CUDA12_DLLS = ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll")

FFMPEG_URL = "https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-essentials_build.zip"
FFMPEG_SIZE = 119_467_219

# Always the latest standalone build: extractor fixes for YouTube/VK are
# released often, so a frozen copy would age quickly.
YTDLP_URL = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe"
YTDLP_SIZE = 24_000_000


def _no_window_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _run_version(exe: Path, args: list[str], timeout: int = 25) -> str:
    try:
        process = subprocess.run(
            [str(exe), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            creationflags=_no_window_flags(),
            encoding="utf-8",
            errors="replace",
        )
        return (process.stdout or "").strip()
    except Exception as exc:
        log.debug("Version check failed for %s: %s", exe, exc)
        return ""


def _find_in_tree(root: Path, filename: str) -> Path | None:
    direct = root / filename
    if direct.is_file():
        return direct
    for candidate in root.rglob(filename):
        if candidate.is_file():
            return candidate
    return None


class ComponentManager:
    """Installs, validates and removes bundled runtime components."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else managed_components_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self._ytdlp_version: str | None = None

    # -- FFmpeg --------------------------------------------------------
    def ffmpeg_paths(self) -> tuple[Path, Path] | None:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            local = self.root / "ffmpeg" / "bin" / "ffmpeg.exe"
            if local.is_file():
                ffmpeg = local
        if not ffmpeg:
            return None
        ffprobe = find_ffprobe()
        if not ffprobe:
            candidate = ffmpeg.with_name("ffprobe.exe")
            if not candidate.is_file():
                candidate = _find_in_tree(ffmpeg.parent.parent, "ffprobe.exe") or candidate
            if candidate.is_file():
                ffprobe = candidate
        if not ffprobe:
            return None
        return ffmpeg, ffprobe

    def ffmpeg_ready(self) -> bool:
        paths = self.ffmpeg_paths()
        if not paths:
            return False
        version = _run_version(paths[0], ["-version"])
        return version.startswith("ffmpeg") or "ffmpeg version" in version.lower()

    def install_ffmpeg(
        self,
        progress: Callable[[dict], None] | None = None,
        cancel: Event | None = None,
    ) -> tuple[Path, Path]:
        target = self.root / "ffmpeg"
        temp = Path(tempfile.mkdtemp(prefix="ffmpeg_", dir=str(self.root)))
        archive = temp / "ffmpeg.zip"
        try:
            self._emit(progress, "download", "Загрузка FFmpeg", 0, FFMPEG_SIZE, 0)
            download_file(
                FFMPEG_URL,
                archive,
                expected_size=FFMPEG_SIZE,
                progress=lambda done, total, speed: self._emit(
                    progress, "download", "Загрузка FFmpeg", done, total, speed
                ),
                cancel=cancel,
            )
            if cancel and cancel.is_set():
                raise CancelledDownload("Установка отменена")
            self._emit(progress, "extract", "Распаковка FFmpeg", 0, 0, 0)
            extracted = temp / "extracted"
            safe_extract_zip(archive, extracted, cancel=cancel)
            ffmpeg = _find_in_tree(extracted, "ffmpeg.exe")
            ffprobe = _find_in_tree(extracted, "ffprobe.exe")
            if not ffmpeg or not ffprobe:
                raise RuntimeError("В архиве FFmpeg не найдены исполняемые файлы.")
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            bin_target = target / "bin"
            bin_target.mkdir(parents=True, exist_ok=True)
            for source in ffmpeg.parent.iterdir():
                if source.is_file():
                    shutil.copy2(source, bin_target / source.name)
            self._emit(progress, "verify", "Проверка FFmpeg", 1, 1, 0)
            version = _run_version(bin_target / "ffmpeg.exe", ["-version"])
            if "ffmpeg version" not in version.lower():
                raise RuntimeError("FFmpeg установлен, но не запускается на этом компьютере.")
            log.info("FFmpeg installed: %s", version.splitlines()[0] if version else "unknown")
            return bin_target / "ffmpeg.exe", bin_target / "ffprobe.exe"
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    # -- yt-dlp --------------------------------------------------------
    def ytdlp_path(self) -> Path | None:
        """Locate the managed video-link downloader (never a system install)."""
        env_path = os.environ.get("DREARCUT_YTDLP", "").strip()
        candidates: list[Path] = []
        if env_path:
            candidates.append(Path(env_path))
        candidates.extend(
            [
                self.root / "yt-dlp" / "yt-dlp.exe",
                resources_dir() / "bin" / "yt-dlp.exe",
            ]
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        return None

    def ytdlp_version(self) -> str:
        path = self.ytdlp_path()
        if not path:
            self._ytdlp_version = None
            return ""
        if self._ytdlp_version is None:
            output = _run_version(path, ["--version"], timeout=90)
            line = next((row.strip() for row in output.splitlines() if row.strip()), "")
            self._ytdlp_version = line
        return self._ytdlp_version

    def ytdlp_ready(self) -> bool:
        version = self.ytdlp_version()
        return bool(version) and version[0].isdigit()

    def install_ytdlp(
        self,
        progress: Callable[[dict], None] | None = None,
        cancel: Event | None = None,
    ) -> Path:
        """Install or update the standalone yt-dlp executable."""
        target_dir = self.root / "yt-dlp"
        target = target_dir / "yt-dlp.exe"
        temp = Path(tempfile.mkdtemp(prefix="ytdlp_", dir=str(self.root)))
        archive = temp / "yt-dlp.exe"
        try:
            ensure_space(temp, YTDLP_SIZE)
            self._emit(progress, "download", "Загрузка загрузчика видео", 0, YTDLP_SIZE, 0)
            download_file(
                YTDLP_URL,
                archive,
                progress=lambda done, total, speed: self._emit(
                    progress, "download", "Загрузка загрузчика видео", done, total, speed
                ),
                cancel=cancel,
            )
            if cancel and cancel.is_set():
                raise CancelledDownload("Установка отменена")
            version = _run_version(archive, ["--version"], timeout=90).strip()
            if not version or not version.splitlines()[0][:1].isdigit():
                raise RuntimeError("Загрузчик скачан, но не запускается на этом компьютере.")
            target_dir.mkdir(parents=True, exist_ok=True)
            target.unlink(missing_ok=True)
            os.replace(archive, target)
            self._ytdlp_version = version.splitlines()[0].strip()
            self._emit(progress, "verify", "Проверка загрузчика видео", 1, 1, 0)
            log.info("yt-dlp %s installed to %s", self._ytdlp_version, target)
            return target
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    # -- llama.cpp -----------------------------------------------------
    def llama_runtime_paths(self) -> dict[str, Path]:
        found: dict[str, Path] = {}
        for variant in LLAMA_VARIANTS:
            base = self.root / "llama" / variant
            exe = _find_in_tree(base, "llama-server.exe")
            if exe:
                found[variant] = exe
        # Components installed by an older build / portable bundle.
        bundled = find_llama_runtime()
        if bundled:
            parent_name = bundled.parent.name.lower()
            key = next((k for k in LLAMA_VARIANTS if k in parent_name), "bundled")
            found.setdefault(key, bundled)
        return found

    def preferred_llama_variant(self, prefer_gpu: bool = True) -> str | None:
        installed = self.llama_runtime_paths()
        if not installed:
            return None
        if prefer_gpu:
            try:
                from .hardware import cuda_variant_for, detect_hardware

                cuda = cuda_variant_for(detect_hardware())
            except Exception:
                cuda = "cuda124"
            order = [cuda, "cuda135", "cuda124", "vulkan"]
            for variant in order:
                if variant and variant in installed:
                    return variant
        if "cpu" in installed:
            return "cpu"
        return next(iter(installed))

    def cuda_variant(self) -> str:
        """Return the CUDA build that suits this machine (defaults to 12.4)."""
        try:
            from .hardware import cuda_variant_for, detect_hardware

            return cuda_variant_for(detect_hardware()) or "cuda124"
        except Exception:
            return "cuda124"

    def cuda_runtime_dir(self) -> Path | None:
        """Locate CUDA 12 DLLs needed by CTranslate2 (faster-whisper).

        The CUDA 12.4 llama.cpp package ships cuBLAS/cuBLASLt/cudart next to
        ``llama-server.exe``.  Searching managed component folders means Whisper
        becomes GPU-capable as soon as the CUDA build is installed, without a
        second large download or a system CUDA Toolkit.
        """
        candidates: list[Path] = []
        env_dir = os.environ.get("DREARCUT_CUDA_DIR", "").strip()
        if env_dir:
            candidates.append(Path(env_dir))
        for root in component_search_roots():
            for relative in (
                "llama/cuda124",
                "llama/cuda135",
                "cuda/12.4",
                "cuda/12",
                "cuda/13.5",
                "cuda/13",
            ):
                candidates.append(root / relative)
        if self.root not in component_search_roots():
            for relative in ("llama/cuda124", "llama/cuda135", "cuda/12.4"):
                candidates.append(self.root / relative)
        for exe in self.llama_runtime_paths().values():
            candidates.append(exe.parent)
        cuda_path = os.environ.get("CUDA_PATH", "").strip()
        if cuda_path:
            candidates.append(Path(cuda_path) / "bin")
        for part in os.environ.get("PATH", "").split(os.pathsep):
            if part:
                candidates.append(Path(part))

        seen: set[str] = set()
        for candidate in candidates:
            try:
                key = str(candidate.resolve()).lower()
            except OSError:
                key = str(candidate).lower()
            if key in seen:
                continue
            seen.add(key)
            try:
                if all((candidate / name).is_file() for name in CUDA12_DLLS):
                    return candidate
            except OSError:
                continue
        return None

    def cuda_runtime_ready(self) -> bool:
        return self.cuda_runtime_dir() is not None

    def llama_ready(self, variant: str | None = None) -> bool:
        paths = self.llama_runtime_paths()
        if variant:
            paths = {variant: paths[variant]} if variant in paths else {}
        return bool(paths) and all(
            "llama-server" in _run_version(exe, ["--version"], timeout=20).lower()
            or _run_version(exe, ["-h"], timeout=20)
            for exe in paths.values()
        )

    def install_llama(
        self,
        variant: str = "auto",
        progress: Callable[[dict], None] | None = None,
        cancel: Event | None = None,
        with_cpu_fallback: bool = True,
    ) -> dict[str, Path]:
        """Install a llama.cpp backend and a CPU fallback.

        ``auto`` installs Vulkan + CPU on machines where a GPU is likely usable,
        otherwise only the compact CPU runtime.  CUDA remains an explicit
        upgrade because its download is large (660–760 MB); passing ``"cuda"``
        selects the right build for the installed NVIDIA GPU.
        """
        variant = (variant or "auto").strip().lower()
        if variant in ("cuda", "cuda-auto"):
            variant = self.cuda_variant()

        choices: list[str] = []
        if variant == "auto":
            gpu_hint = self._gpu_hint()
            if gpu_hint:
                choices.append("vulkan")
            if with_cpu_fallback or not choices:
                choices.append("cpu")
        elif variant in LLAMA_VARIANTS:
            choices.append(variant)
            if with_cpu_fallback and variant != "cpu":
                choices.append("cpu")
        else:
            raise ValueError(f"Неизвестный вариант llama.cpp: {variant}")

        for choice in choices:
            spec = LLAMA_VARIANTS[choice]
            if not spec.url:
                continue
            base_target = self.root / "llama" / spec.target
            exe = _find_in_tree(base_target, "llama-server.exe")
            cudart_ready = self._cudart_present(spec, base_target)
            if exe and cudart_ready:
                log.info("llama.cpp %s already installed", choice)
                continue
            temp = Path(tempfile.mkdtemp(prefix=f"llama_{choice}_", dir=str(self.root)))
            archive = temp / "llama.zip"
            try:
                if exe is None:
                    label = f"Загрузка AI-движка ({spec.name})"
                    self._emit(progress, "download", label, 0, spec.approx_size, 0)
                    download_file(
                        spec.url,
                        archive,
                        expected_size=spec.approx_size,
                        progress=lambda done, total, speed, lab=label: self._emit(
                            progress, "download", lab, done, total, speed
                        ),
                        cancel=cancel,
                    )
                cudart: Path | None = None
                if spec.cudart_url and not cudart_ready:
                    cudart = temp / "cudart.zip"
                    label = f"Загрузка CUDA runtime ({spec.name})"
                    self._emit(progress, "download", label, 0, spec.cudart_size, 0)
                    download_file(
                        spec.cudart_url,
                        cudart,
                        expected_size=spec.cudart_size,
                        progress=lambda done, total, speed, lab=label: self._emit(
                            progress, "download", lab, done, total, speed
                        ),
                        cancel=cancel,
                    )
                if exe is None:
                    self._emit(progress, "extract", "Распаковка AI-движка", 0, 0, 0)
                    extracted = temp / "extracted"
                    safe_extract_zip(archive, extracted, cancel=cancel)
                    exe = _find_in_tree(extracted, "llama-server.exe")
                    if not exe:
                        raise RuntimeError("В архиве llama.cpp не найден llama-server.exe.")
                    # Move the directory that actually holds the binary.
                    source_root = exe.parent
                    if base_target.exists():
                        shutil.rmtree(base_target, ignore_errors=True)
                    shutil.copytree(source_root, base_target)
                if cudart is not None:
                    self._emit(progress, "extract", "Распаковка CUDA runtime", 0, 0, 0)
                    safe_extract_zip(cudart, base_target, cancel=cancel)
                version = _run_version(base_target / "llama-server.exe", ["--version"])
                if not version:
                    # Some builds write version to stderr; try help as a smoke test.
                    version = _run_version(base_target / "llama-server.exe", ["-h"], timeout=20)
                if not version:
                    raise RuntimeError("llama-server установлен, но не запускается.")
                log.info("llama.cpp %s installed to %s", choice, base_target)
            finally:
                shutil.rmtree(temp, ignore_errors=True)
        return self.llama_runtime_paths()

    @staticmethod
    def _cudart_present(spec: RuntimeVariant, target: Path) -> bool:
        """Whether a CUDA runtime was already unpacked next to llama-server."""
        if not spec.cudart_url:
            return True
        try:
            has_cublas = any(target.glob("cublas64_*.dll"))
            has_runtime = any(target.glob("cudart64_*.dll"))
            return has_cublas and has_runtime
        except OSError:
            return False


    def _gpu_hint(self) -> str:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=_no_window_flags(),
            )
            if result.returncode == 0 and result.stdout.strip():
                return "nvidia"
        except Exception:
            pass
        if platform.system() == "Windows":
            try:
                result = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        "(Get-CimInstance Win32_VideoController | Select-Object -First 1 -ExpandProperty Name)",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=8,
                    creationflags=_no_window_flags(),
                )
                name = (result.stdout or "").lower()
                if any(token in name for token in ("nvidia", "amd", "radeon", "intel")):
                    return "gpu"
            except Exception:
                pass
        return ""

    def remove_component(self, component: str) -> None:
        mapping = {
            "ffmpeg": self.root / "ffmpeg",
            "llama": self.root / "llama",
            "cpu": self.root / "llama" / "cpu",
            "vulkan": self.root / "llama" / "vulkan",
            "cuda124": self.root / "llama" / "cuda124",
            "cuda135": self.root / "llama" / "cuda135",
            "cuda": None,
            "ytdlp": self.root / "yt-dlp",
        }
        if component == "cuda":
            for name in ("cuda124", "cuda135"):
                target = self.root / "llama" / name
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
            for base in (self.root / "cuda",):
                if base.exists():
                    shutil.rmtree(base, ignore_errors=True)
        else:
            target = mapping.get(component)
            if target and target.exists():
                shutil.rmtree(target, ignore_errors=True)
        if component == "ytdlp":
            self._ytdlp_version = None

    def status(self) -> dict:
        ffmpeg_paths = self.ffmpeg_paths()
        llama = self.llama_runtime_paths()
        ytdlp = self.ytdlp_path()
        cuda_dir = self.cuda_runtime_dir()
        return {
            "ffmpeg": {
                "installed": bool(ffmpeg_paths) and self.ffmpeg_ready(),
                "path": str(ffmpeg_paths[0]) if ffmpeg_paths else "",
                "version": (
                    _run_version(ffmpeg_paths[0], ["-version"]).splitlines()[0]
                    if ffmpeg_paths
                    else ""
                ),
            },
            "llama": {
                "installed": bool(llama),
                "preferred": self.preferred_llama_variant(),
                "variants": {name: str(path) for name, path in llama.items()},
            },
            "cuda": {
                "installed": any(name.startswith("cuda") for name in llama),
                "variant": self.cuda_variant(),
                "runtime_ready": cuda_dir is not None,
                "runtime_path": str(cuda_dir) if cuda_dir else "",
            },
            "ytdlp": {
                "installed": bool(ytdlp) and self.ytdlp_ready(),
                "path": str(ytdlp) if ytdlp else "",
                "version": self.ytdlp_version() if ytdlp else "",
            },
            "free_space": format_gib(
                shutil.disk_usage(str(self.root)).free if self.root.exists() else 0
            ),
        }

    @staticmethod
    def _emit(
        callback: Callable[[dict], None] | None,
        phase: str,
        message: str,
        done: int,
        total: int,
        speed: float,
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
                }
            )
        except Exception:
            log.debug("Component progress callback raised", exc_info=True)


def component_summary() -> dict:
    manager = ComponentManager()
    return manager.status()
