"""Filesystem layout for development and the packaged Windows application."""

from __future__ import annotations

import os
import platform
import sys
import tempfile
from pathlib import Path

APP_SLUG = "DrearCutAI"
APP_TITLE = "DrearCut AI"
APP_SUBTITLE = "by Mr Drear"

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def install_root() -> Path:
    """Directory that contains the executable/bundle."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return PROJECT_ROOT


def resource_root() -> Path:
    """Directory containing read-only bundled resources (PyInstaller aware)."""
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        return Path(bundle)
    return PROJECT_ROOT


def resources_dir() -> Path:
    """Read-only package resources (icons, help assets) in source and frozen builds."""
    bundle = getattr(sys, "_MEIPASS", None)
    candidates: list[Path] = []
    if bundle:
        candidates.append(Path(bundle) / "drearcut" / "resources")
    candidates.append(PROJECT_ROOT / "drearcut" / "resources")
    candidates.append(resource_root() / "resources")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def data_root() -> Path:
    override = os.environ.get("DREARCUT_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if is_frozen():
        local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(local) / APP_SLUG
    # Keep development data beside the source tree so it is inspectable.
    return PROJECT_ROOT / "data"


def ensure_layout() -> dict[str, Path]:
    root = data_root()
    paths = {
        "data": root,
        "cache": root / "cache",
        "models": root / "models",
        "logs": root / "logs",
        "projects": root / "projects",
        "exports": root / "exports",
        "downloads": root / "downloads",
        "temp": root / "temp",
        "thumbnails": root / "cache" / "thumbnails",
        "checkpoints": root / "cache" / "checkpoints",
        "previews": root / "cache" / "previews",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def data_dir(*parts: str) -> Path:
    path = data_root().joinpath(*parts)
    return path


def cache_dir(*parts: str) -> Path:
    path = data_dir("cache").joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(*parts: str) -> Path:
    path = data_dir("models").joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    path = data_dir("logs")
    path.mkdir(parents=True, exist_ok=True)
    return path


def projects_dir() -> Path:
    path = data_dir("projects")
    path.mkdir(parents=True, exist_ok=True)
    return path


def downloads_dir() -> Path:
    """Videos imported from YouTube, VK and other services."""
    path = data_dir("downloads")
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoints_dir() -> Path:
    path = cache_dir("checkpoints")
    return path


def temp_dir() -> Path:
    preferred = data_dir("temp")
    preferred.mkdir(parents=True, exist_ok=True)
    return preferred


def managed_components_root() -> Path:
    """Writable directory for components downloaded by the user."""
    target = data_root() / "components"
    target.mkdir(parents=True, exist_ok=True)
    return target


def components_root() -> Path:
    """Find a component directory: managed data first, then bundled/install dirs."""
    candidates = [
        managed_components_root(),
        install_root() / "components",
        resource_root() / "components",
        PROJECT_ROOT / "components",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    target = managed_components_root()
    target.mkdir(parents=True, exist_ok=True)
    return target


def component_search_roots() -> list[Path]:
    roots: list[Path] = []
    for candidate in (
        managed_components_root(),
        install_root() / "components",
        resource_root() / "components",
        PROJECT_ROOT / "components",
    ):
        if candidate.is_dir() and candidate not in roots:
            roots.append(candidate)
    return roots


def find_ffmpeg() -> Path | None:
    """Find a bundled ffmpeg first, then explicit env / PATH."""
    env_path = os.environ.get("DREARCUT_FFMPEG", "").strip()
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    roots = component_search_roots() + [install_root(), resource_root() / "components"]
    for root in roots:
        candidates.extend(
            [
                root / "ffmpeg" / "bin" / "ffmpeg.exe",
                root / "ffmpeg" / "ffmpeg.exe",
                root / "ffmpeg.exe",
            ]
        )
    import shutil

    on_path = shutil.which("ffmpeg")
    if on_path:
        candidates.append(Path(on_path))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def find_ffprobe() -> Path | None:
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        sibling = ffmpeg.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if sibling.is_file():
            return sibling
    env_path = os.environ.get("DREARCUT_FFPROBE", "").strip()
    if env_path and Path(env_path).is_file():
        return Path(env_path).resolve()
    import shutil

    on_path = shutil.which("ffprobe")
    return Path(on_path).resolve() if on_path else None


def find_whisper_models() -> Path:
    path = models_dir("whisper")
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_llama_runtime() -> Path | None:
    env_path = os.environ.get("DREARCUT_LLAMA_DIR", "").strip()
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    for root in component_search_roots():
        candidates.extend(
            [
                root / "llama",
                root / "llama-cpp",
                root / "runtime" / "llama",
                root,
            ]
        )
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    for candidate in candidates:
        direct = candidate / exe_name
        if direct.is_file():
            return direct.resolve()
        # Managed installs keep binaries one level below: llama/vulkan/ or
        # llama/cpu/.  Do not recurse into the whole source/install tree.
        for nested in sorted(candidate.glob(f"*/{exe_name}")):
            if nested.is_file():
                return nested.resolve()
    return None


def platform_description() -> str:
    return f"{platform.system()} {platform.release()} ({platform.machine()})"


def preferred_temp_dir(prefix: str = "drearcut_") -> Path:
    base = temp_dir()
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base))
