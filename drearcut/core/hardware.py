"""Hardware discovery and local-model recommendations for DrearCut AI.

The module is intentionally dependency-light: ``psutil`` is used when it is
installed, but every important probe has a standard-library fallback.  On
Windows the CPU name comes from the registry, RAM from ``psutil`` or
``GlobalMemoryStatusEx`` and the GPU from ``nvidia-smi`` with a WMI/PowerShell
fallback.  All external commands are bounded by a short timeout and never go
through a shell, so a missing or broken vendor tool cannot block the UI.

Detection results are cached because probing WMI/nvidia-smi is comparatively
expensive and the desktop UI may ask for hardware information repeatedly.
"""

from __future__ import annotations

import copy
import csv
import ctypes
import io
import json
import locale
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .models import HardwareInfo

try:  # Optional, but very common in the target environment.
    import psutil  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - absence of psutil is supported
    psutil = None  # type: ignore[assignment]


__all__ = [
    "clear_cache",
    "detect_hardware",
    "recommend_models",
    "get_memory_status",
    "can_run_model",
    "cuda_variant_for",
    "parse_compute_capability",
]

GIB = 1024 ** 3
MIB = 1024 ** 2

COMMAND_TIMEOUT = 5.0
PROFILE_LIGHT = "light"
PROFILE_BALANCED = "balanced"
PROFILE_QUALITY = "quality"
PROFILES = (PROFILE_LIGHT, PROFILE_BALANCED, PROFILE_QUALITY)

# Q4_K_M-class models.  Identifiers follow the naming style used by settings.
VLM_2B = "qwen3-vl-2b-q4"
VLM_4B = "qwen3-vl-4b-q4"
VLM_8B = "qwen3-vl-8b-q4"
VLM_BY_TIER = {"2b": VLM_2B, "4b": VLM_4B, "8b": VLM_8B}
VLM_TIER_ORDER = ("2b", "4b", "8b")

# Minimum total memory needed to consider a tier at all.  CPU-only inference
# is possible for every tier, hence the moderately conservative RAM values.
VLM_MIN_RAM_GB = {"2b": 6.0, "4b": 10.0, "8b": 16.0}
# VRAM needed for a comfortable, fully offloaded run (including KV cache).
VLM_MIN_VRAM_GB = {"2b": 2.5, "4b": 4.5, "8b": 8.0}
VLM_FULL_VRAM_GB = {"2b": 3.5, "4b": 5.2, "8b": 7.8}
# Approximate transformer depth, used only to turn a VRAM ratio into a layer
# count.  llama.cpp clamps n_gpu_layers above the model depth, so using 99 for
# a "partial" recommendation would silently become full offload.
VLM_APPROX_LAYERS = {"2b": 28, "4b": 36, "8b": 36}
# Extra headroom before a tier becomes the *default* rather than the
# "maximum quality that still fits" choice.
VLM_DEFAULT_VRAM_HEADROOM_GB = {"2b": 0.0, "4b": 1.0, "8b": 1.5}

WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3")
MIN_USABLE_GPU_VRAM_MB = 512

_cache_lock = threading.RLock()
_hardware_cache: HardwareInfo | None = None


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(_as_float(value, float(default)))
    except (TypeError, ValueError, OverflowError):
        return default


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).replace("\x00", " ").split()).strip()


def _short_error(value: Any, limit: int = 180) -> str:
    text = _clean_text(value)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _dedupe_notes(notes: Sequence[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for note in notes:
        text = _clean_text(note)
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result


def _fmt_num(value: float) -> str:
    """Format a number for Russian UI strings without a trailing ``.0``."""
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


def _layers_word(count: int) -> str:
    if count % 100 in (11, 12, 13, 14):
        return "слоёв"
    last = count % 10
    if last == 1:
        return "слой"
    if last in (2, 3, 4):
        return "слоя"
    return "слоёв"


def _decode_output(raw: bytes | str | None) -> str:
    """Decode vendor-tool output robustly (including UTF-16 PowerShell)."""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.replace("\x00", "").strip()
    if not raw:
        return ""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw[:200]:
        try:
            return raw.decode("utf-16", errors="replace").strip("\ufeff").strip()
        except Exception:
            pass
    encodings = ["utf-8-sig", locale.getpreferredencoding(False), "cp1252", "latin-1"]
    for encoding in encodings:
        if not encoding:
            continue
        try:
            return raw.decode(encoding, errors="replace").strip("\ufeff").strip()
        except (LookupError, UnicodeError):
            continue
    return raw.decode("utf-8", errors="replace").strip()


def _creation_flags() -> int:
    if os.name != "nt":
        return 0
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))


@dataclass
class _CommandResult:
    success: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None
    timed_out: bool = False


def _run_capture(args: Sequence[str], timeout: float = COMMAND_TIMEOUT) -> _CommandResult:
    """Run a command without a shell, with a timeout and no console window."""
    command = [str(part) for part in args]
    if not command:
        return _CommandResult(False, stderr="empty command")
    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(0.1, min(float(timeout), COMMAND_TIMEOUT)),
            check=False,
            shell=False,
            creationflags=_creation_flags(),
        )
    except subprocess.TimeoutExpired as exc:
        return _CommandResult(
            False,
            stdout=_decode_output(exc.stdout),
            stderr=_short_error(
                _decode_output(exc.stderr)
                or f"timeout after {float(timeout):g} seconds"
            ),
            timed_out=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return _CommandResult(False, stderr=_short_error(str(exc)))
    return _CommandResult(
        completed.returncode == 0,
        stdout=_decode_output(completed.stdout),
        stderr=_decode_output(completed.stderr),
        returncode=completed.returncode,
    )


def _coerce_hardware(
    hardware: HardwareInfo | Mapping[str, Any] | None,
) -> HardwareInfo:
    if isinstance(hardware, HardwareInfo):
        return hardware
    if isinstance(hardware, Mapping):
        try:
            return HardwareInfo.from_dict(hardware)
        except Exception:
            return detect_hardware()
    return detect_hardware()


def clear_cache() -> None:
    """Forget the cached :class:`HardwareInfo` (mainly for tests/settings)."""
    global _hardware_cache
    with _cache_lock:
        _hardware_cache = None


def detect_hardware(force: bool = False) -> HardwareInfo:
    """Return cached hardware information, probing the system only when needed.

    A mutable result is never shared between callers: the cache keeps its own
    copy, so UI code cannot accidentally corrupt later reads.
    """
    global _hardware_cache
    with _cache_lock:
        if not force and _hardware_cache is not None:
            return copy.deepcopy(_hardware_cache)
        try:
            info = _collect_hardware()
        except Exception as exc:  # never let inventory crash application startup
            info = HardwareInfo(
                os_name=_generic_os_name(),
                python_version=platform.python_version(),
                recommended_profile=PROFILE_LIGHT,
            )
            info.notes = [
                f"Не удалось выполнить полную инвентаризацию оборудования: {_short_error(exc)}"
            ]
        _hardware_cache = copy.deepcopy(info)
        return info


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------


def _windows_cpu_name() -> str:
    if os.name != "nt":
        return ""
    try:
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
        return _clean_text(value)
    except Exception:
        return ""


def _non_windows_cpu_name() -> str:
    candidate = _clean_text(platform.processor())
    if not candidate and sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if ":" not in line:
                        continue
                    key, value = line.split(":", 1)
                    if key.strip().lower() in {"model name", "hardware", "processor"}:
                        candidate = _clean_text(value)
                        if candidate:
                            break
        except OSError:
            pass
    if not candidate:
        candidate = _clean_text(platform.uname().processor)
    if not candidate:
        candidate = _clean_text(platform.machine())
    return candidate


def _logical_cpu_count() -> int:
    value = os.cpu_count()
    if value and value > 0:
        return int(value)
    if psutil is not None:
        try:
            value = psutil.cpu_count(logical=True)
            if value and value > 0:
                return int(value)
        except Exception:
            pass
    return 0


def _windows_physical_cores() -> int:
    """Count physical cores through GetLogicalProcessorInformationEx."""
    if os.name != "nt":
        return 0
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        function = kernel32.GetLogicalProcessorInformationEx
        function.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ulong),
        ]
        function.restype = ctypes.c_int

        length = ctypes.c_ulong(0)
        # The first call is expected to fail with ERROR_INSUFFICIENT_BUFFER.
        function(0, None, ctypes.byref(length))
        if length.value <= 0:
            return 0
        buffer = ctypes.create_string_buffer(length.value)
        if not function(0, ctypes.cast(buffer, ctypes.c_void_p), ctypes.byref(length)):
            return 0

        data = buffer.raw[: length.value]
        cores = 0
        position = 0
        # Each record starts with Relationship (DWORD) and Size (DWORD).
        while position + 8 <= len(data):
            relationship = int.from_bytes(data[position : position + 4], "little")
            record_size = int.from_bytes(data[position + 4 : position + 8], "little")
            if record_size < 8 or position + record_size > len(data):
                break
            if relationship == 0:  # RelationProcessorCore
                cores += 1
            position += record_size
        return cores
    except Exception:
        return 0


def _physical_cpu_count() -> int:
    if psutil is not None:
        try:
            value = psutil.cpu_count(logical=False)
            if value and value > 0:
                return int(value)
        except Exception:
            pass
    return _windows_physical_cores()


def _detect_cpu() -> tuple[str, int, int, list[str]]:
    notes: list[str] = []
    name = _windows_cpu_name() if os.name == "nt" else _non_windows_cpu_name()
    if not name:
        name = _clean_text(platform.uname().processor)
    threads = _logical_cpu_count()
    cores = _physical_cpu_count()
    if cores and threads and cores > threads:
        cores = threads
    if not name:
        notes.append("Не удалось определить модель процессора.")
    if cores <= 0:
        notes.append("Не удалось определить количество физических ядер процессора.")
    if threads <= 0:
        notes.append("Не удалось определить количество логических потоков процессора.")
    return name, max(0, cores), max(0, threads), notes


# ---------------------------------------------------------------------------
# RAM
# ---------------------------------------------------------------------------


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _round_ram(total: float, available: float) -> tuple[float, float]:
    total = max(0.0, total)
    available = max(0.0, min(available, total)) if total > 0 else 0.0
    return round(total, 2), round(available, 2)


def _windows_memory() -> tuple[float, float]:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    function = kernel32.GlobalMemoryStatusEx
    function.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
    function.restype = ctypes.c_int
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not function(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    total = float(status.ullTotalPhys) / GIB
    available = float(status.ullAvailPhys) / GIB
    return total, available


def _read_meminfo() -> dict[str, int]:
    values: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="ascii", errors="replace") as handle:
            for line in handle:
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                match = re.search(r"\d+", rest)
                if match:
                    values[key.strip()] = int(match.group(0))
    except OSError:
        pass
    return values


def _posix_memory() -> tuple[float, float]:
    total = 0.0
    available = 0.0
    if sys.platform.startswith("linux"):
        values = _read_meminfo()
        if values:
            total = float(values.get("MemTotal", 0)) / (1024 ** 2)
            available_kb = values.get("MemAvailable")
            if available_kb is None:
                available_kb = (
                    values.get("MemFree", 0)
                    + values.get("Buffers", 0)
                    + values.get("Cached", 0)
                )
            available = float(available_kb) / (1024 ** 2)
    if total <= 0:
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            page_count = int(os.sysconf("SC_PHYS_PAGES"))
            total = (page_size * page_count) / GIB
        except (AttributeError, ValueError, OSError):
            total = 0.0
    return total, available


def _read_ram() -> tuple[float, float, str, str]:
    """Return ``(total_gb, available_gb, source, error)`` without raising."""
    last_error = ""
    if psutil is not None:
        try:
            memory = psutil.virtual_memory()
            total = float(memory.total) / GIB
            available = float(memory.available) / GIB
            if total > 0:
                total, available = _round_ram(total, available)
                return total, available, "psutil", ""
            last_error = "psutil вернул нулевой объём памяти"
        except Exception as exc:
            last_error = f"psutil: {_short_error(exc)}"

    if os.name == "nt":
        try:
            total, available = _windows_memory()
            if total > 0:
                total, available = _round_ram(total, available)
                return total, available, "win32", ""
            last_error = "GlobalMemoryStatusEx вернул нулевой объём памяти"
        except Exception as exc:
            last_error = f"GlobalMemoryStatusEx: {_short_error(exc)}"
    else:
        try:
            total, available = _posix_memory()
            if total > 0:
                total, available = _round_ram(total, available)
                return total, available, "posix", ""
            last_error = "системный API не вернул объём памяти"
        except Exception as exc:
            last_error = f"posix memory: {_short_error(exc)}"
    return 0.0, 0.0, "unavailable", last_error


# ---------------------------------------------------------------------------
# Operating system
# ---------------------------------------------------------------------------


def _generic_os_name() -> str:
    system = _clean_text(platform.system()) or _clean_text(sys.platform)
    release = _clean_text(platform.release())
    machine = _clean_text(platform.machine())
    pieces = [part for part in (system, release) if part]
    name = " ".join(pieces)
    if machine:
        name = f"{name} ({machine})" if name else machine
    if not name:
        name = _clean_text(platform.platform())
    return name


def _windows_display_name() -> str:
    if os.name != "nt":
        return ""
    try:
        import winreg

        path = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion"
        access = winreg.KEY_READ | getattr(winreg, "KEY_WOW64_64KEY", 0)
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path, 0, access) as key:
            def value(name: str) -> str:
                try:
                    raw, _ = winreg.QueryValueEx(key, name)
                except OSError:
                    return ""
                return _clean_text(raw)

            product = value("ProductName")
            display_version = value("DisplayVersion") or value("ReleaseId")
            build_text = value("CurrentBuildNumber") or value("CurrentBuild")
            ubr = value("UBR")
    except Exception:
        return ""

    try:
        build = int(build_text)
    except (TypeError, ValueError):
        build = 0
    if build >= 22000 and product.lower().startswith("windows 10"):
        product = "Windows 11" + product[len("Windows 10") :]
    if not product:
        return ""
    pieces = [product]
    if display_version:
        pieces.append(display_version)
    if build_text:
        build_label = build_text
        if ubr:
            build_label = f"{build_label}.{ubr}"
        pieces.append(f"(сборка {build_label})")
    return " ".join(pieces)


def _detect_os_name() -> tuple[str, str]:
    if os.name == "nt":
        name = _windows_display_name()
        if name:
            return name, ""
        fallback = _generic_os_name()
        if fallback:
            return fallback, "Не удалось прочитать подробную версию Windows из реестра."
        return "", "Не удалось определить версию Windows."
    name = _generic_os_name()
    if not name:
        return "", "Не удалось определить версию операционной системы."
    return name, ""


# ---------------------------------------------------------------------------
# Hardware profile
# ---------------------------------------------------------------------------


def _recommend_profile(
    ram_total_gb: float, vram_total_mb: int, gpu_name: str = ""
) -> str:
    """Return the coarse profile defined by the product requirements.

    ``light``   — less than 8 GB RAM or no usable GPU.
    ``balanced`` — 8–16 GB RAM or no more than 4 GB VRAM.
    ``quality`` — at least 16 GB RAM and at least 8 GB VRAM.
    """
    ram = max(0.0, _as_float(ram_total_gb))
    vram_mb = max(0, _as_int(vram_total_mb))
    # A detected VRAM size is already proof of a usable GPU; the name is kept
    # in the model for display but must not be required by callers.
    has_gpu = vram_mb >= MIN_USABLE_GPU_VRAM_MB
    if ram < 8.0 or not has_gpu:
        return PROFILE_LIGHT
    if ram >= 16.0 and vram_mb >= 8 * 1024:
        return PROFILE_QUALITY
    return PROFILE_BALANCED


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


@dataclass
class _GpuInfo:
    name: str = ""
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    driver_version: str = ""
    cuda_available: bool = False
    compute_capability: str = ""
    source: str = ""
    notes: list[str] = field(default_factory=list)


def _looks_like_nvidia(name: str) -> bool:
    return bool(
        re.search(r"\b(nvidia|geforce|quadro|tesla|rtx)\b", name or "", re.IGNORECASE)
    )


_COMPUTE_PATTERN = re.compile(r"(\d+)\s*[.,]\s*(\d+)")


def parse_compute_capability(value: Any) -> tuple[int, int]:
    """Parse ``"7.5"`` / ``"8,6"`` into ``(major, minor)``; unknown is ``(0, 0)``."""
    match = _COMPUTE_PATTERN.search(_clean_text(value))
    if not match:
        return 0, 0
    return int(match.group(1)), int(match.group(2))


def _looks_like_blackwell(name: str) -> bool:
    lower = (name or "").lower()
    if "blackwell" in lower:
        return True
    # Consumer RTX 50 series (5050–5090).  Ada "RTX 5000" workstations do not
    # match this pattern and stay on the CUDA 12.4 build.
    return bool(re.search(r"\brtx\s*50(?:50|60|70|80|90)\b", lower))


def cuda_variant_for(
    hardware: HardwareInfo | Mapping[str, Any] | None = None,
) -> str | None:
    """Return the managed CUDA build that matches the installed NVIDIA GPU.

    CUDA 12.4 covers compute capability 6.1–8.9 (GTX 10/16, RTX 20/30/40)
    while Blackwell (RTX 50, compute 10.x/12.x) needs the CUDA 13.5 build.
    ``None`` means CUDA is not a sensible choice; Vulkan/CPU remain available.
    """
    info = _coerce_hardware(hardware)
    vram_mb = max(0, _as_int(info.vram_total_mb))
    if vram_mb and vram_mb < MIN_USABLE_GPU_VRAM_MB:
        return None
    if not (info.cuda_available or _looks_like_nvidia(info.gpu_name)):
        return None
    major, minor = parse_compute_capability(info.compute_capability)
    if major:
        if (major, minor) >= (10, 0):
            return "cuda135"
        if (major, minor) >= (6, 1):
            return "cuda124"
        return None
    return "cuda135" if _looks_like_blackwell(info.gpu_name) else "cuda124"


def _find_nvidia_smi() -> str:
    try:
        found = shutil.which("nvidia-smi")
    except Exception:
        found = None
    if found and os.path.isfile(found):
        return found

    candidates: list[str] = []
    if os.name == "nt":
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        candidates.extend(
            [
                os.path.join(system_root, "System32", "nvidia-smi.exe"),
                os.path.join(
                    program_files, "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"
                ),
            ]
        )
    else:
        candidates.extend(
            [
                "/usr/bin/nvidia-smi",
                "/usr/local/bin/nvidia-smi",
                "/usr/local/nvidia/bin/nvidia-smi",
            ]
        )
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return ""


def _parse_memory_mb(value: Any) -> int:
    text = _clean_text(value).replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return 0
    return max(0, int(round(float(match.group(0)))))


def _parse_nvidia_smi_csv(text: str) -> list[dict[str, Any]]:
    """Parse ``nvidia-smi --format=csv,noheader,nounits`` output."""
    rows: list[dict[str, Any]] = []
    if isinstance(text, bytes):
        text = _decode_output(text)
    if not text:
        return rows
    try:
        reader = csv.reader(io.StringIO(text))
        for raw_row in reader:
            row = [_clean_text(cell) for cell in raw_row]
            if len(row) < 2:
                continue
            name = row[0]
            if not name or name.lower() in {"name", "gpu_name"}:
                continue
            total_mb = _parse_memory_mb(row[1])
            free_mb = _parse_memory_mb(row[2]) if len(row) > 2 else 0
            driver = row[3] if len(row) > 3 else ""
            capability = row[4] if len(row) > 4 else ""
            if capability.lower() in {"n/a", "[n/a]", "n/a]"}:
                capability = ""
            rows.append(
                {
                    "name": name,
                    "vram_total_mb": total_mb,
                    "vram_free_mb": min(free_mb, total_mb) if total_mb else 0,
                    "driver_version": driver,
                    "compute_capability": capability,
                }
            )
    except (csv.Error, ValueError):
        pass
    return rows


def _query_nvidia_smi() -> _GpuInfo:
    executable = _find_nvidia_smi()
    if not executable:
        return _GpuInfo()

    base = "name,memory.total,memory.free,driver_version"
    first = _run_capture(
        [
            executable,
            f"--query-gpu={base},compute_cap",
            "--format=csv,noheader,nounits",
        ],
        timeout=COMMAND_TIMEOUT,
    )
    result = first
    if not first.success and not first.timed_out:
        # Older drivers do not know the compute_cap field; retry the basics.
        result = _run_capture(
            [
                executable,
                f"--query-gpu={base}",
                "--format=csv,noheader,nounits",
            ],
            timeout=COMMAND_TIMEOUT,
        )
    if not result.success:
        if result.timed_out:
            detail = "nvidia-smi не ответил за 5 секунд."
        else:
            reason = _short_error(result.stderr) or f"код {result.returncode}"
            detail = f"nvidia-smi не вернул данные: {reason}"
        return _GpuInfo(notes=[detail])

    rows = _parse_nvidia_smi_csv(result.stdout)
    if not rows:
        return _GpuInfo(notes=["nvidia-smi не сообщил сведения о видеокарте."])

    best = max(
        rows,
        key=lambda row: (
            _as_int(row.get("vram_total_mb")),
            _looks_like_nvidia(_clean_text(row.get("name"))),
        ),
    )
    name = _clean_text(best.get("name"))
    total_mb = max(0, _as_int(best.get("vram_total_mb")))
    free_mb = max(0, min(_as_int(best.get("vram_free_mb")), total_mb or 0))
    capability = _clean_text(best.get("compute_capability"))
    notes: list[str] = []
    if len(rows) > 1:
        notes.append(
            f"Обнаружено видеокарт: {len(rows)}; используется {name}."
        )
    if capability:
        notes.append(f"CUDA compute capability: {capability}.")
    return _GpuInfo(
        name=name,
        vram_total_mb=total_mb,
        vram_free_mb=free_mb,
        driver_version=_clean_text(best.get("driver_version")),
        cuda_available=bool(name) and total_mb > 0,
        compute_capability=capability,
        source="nvidia-smi",
        notes=notes,
    )


_WMI_GPU_SCRIPT = (
    "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
    "$ErrorActionPreference = 'Stop'; "
    "Get-CimInstance Win32_VideoController | "
    "Select-Object Name,AdapterRAM,DriverVersion | "
    "ConvertTo-Json -Compress"
)


def _load_json_loose(text: str) -> Any:
    if isinstance(text, bytes):
        text = _decode_output(text)
    text = (text or "").strip().lstrip("\ufeff")
    if not text:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass
    starts = [index for index in (text.find("["), text.find("{")) if index >= 0]
    if not starts:
        return None
    start = min(starts)
    end = max(text.rfind("]"), text.rfind("}"))
    if end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return None


def _parse_wmi_gpu_json(text: str) -> list[dict[str, Any]]:
    payload = _load_json_loose(text)
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        return []
    rows: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, Mapping):
            continue
        name = _clean_text(item.get("Name") or item.get("name"))
        if not name:
            continue
        lower_name = name.lower()
        if lower_name.startswith("microsoft basic") or lower_name.startswith(
            "microsoft remote"
        ):
            continue
        adapter_ram = _as_int(item.get("AdapterRAM") or item.get("adapterRAM"))
        if adapter_ram < 0:
            # WMI exposes AdapterRAM as a signed 32-bit value; large cards wrap.
            adapter_ram += 2 ** 32
        vram_mb = max(0, int(round(adapter_ram / MIB))) if adapter_ram > 0 else 0
        rows.append(
            {
                "name": name,
                "vram_total_mb": vram_mb,
                "driver_version": _clean_text(
                    item.get("DriverVersion") or item.get("driverVersion")
                ),
            }
        )
    return rows


def _query_wmi_gpu() -> _GpuInfo:
    if os.name != "nt":
        return _GpuInfo()
    executable = (
        shutil.which("powershell.exe")
        or shutil.which("powershell")
        or shutil.which("pwsh")
        or "powershell.exe"
    )
    result = _run_capture(
        [
            executable,
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            _WMI_GPU_SCRIPT,
        ],
        timeout=COMMAND_TIMEOUT,
    )
    if not result.success:
        reason = _short_error(result.stderr) or f"код {result.returncode}"
        return _GpuInfo(notes=[f"Не удалось получить сведения о GPU через WMI: {reason}"])

    rows = _parse_wmi_gpu_json(result.stdout)
    if not rows:
        return _GpuInfo(notes=["WMI не вернул сведения о видеокарте."])

    best = max(
        rows,
        key=lambda row: (
            _as_int(row.get("vram_total_mb")),
            _looks_like_nvidia(_clean_text(row.get("name"))),
        ),
    )
    name = _clean_text(best.get("name"))
    total_mb = max(0, _as_int(best.get("vram_total_mb")))
    cuda = _looks_like_nvidia(name)
    notes: list[str] = []
    if len(rows) > 1:
        notes.append(f"Обнаружено видеокарт: {len(rows)}; используется {name}.")
    if cuda:
        notes.append(
            "CUDA определена приблизительно через WMI: nvidia-smi недоступен."
        )
    if total_mb > 0:
        notes.append(
            "Объём VRAM получен через WMI и может быть неточным для карт с объёмом более 4 ГБ."
        )
    return _GpuInfo(
        name=name,
        vram_total_mb=total_mb,
        vram_free_mb=0,
        driver_version=_clean_text(best.get("driver_version")),
        cuda_available=cuda and total_mb > 0,
        source="wmi",
        notes=notes,
    )


def _finalize_gpu(gpu: _GpuInfo) -> _GpuInfo:
    gpu.name = _clean_text(gpu.name)
    gpu.vram_total_mb = max(0, _as_int(gpu.vram_total_mb))
    gpu.vram_free_mb = max(0, _as_int(gpu.vram_free_mb))
    if gpu.vram_total_mb and gpu.vram_free_mb > gpu.vram_total_mb:
        gpu.vram_free_mb = gpu.vram_total_mb
    gpu.driver_version = _clean_text(gpu.driver_version)
    gpu.compute_capability = _clean_text(gpu.compute_capability)
    if gpu.driver_version.lower() in {"n/a", "[n/a]", "unknown"}:
        gpu.driver_version = ""
    if gpu.compute_capability.lower() in {"n/a", "[n/a]", "unknown"}:
        gpu.compute_capability = ""
    if gpu.name and gpu.vram_total_mb <= 0:
        gpu.notes.append("Не удалось определить объём видеопамяти GPU.")
    gpu.notes = _dedupe_notes(gpu.notes)
    return gpu


def _detect_gpu() -> _GpuInfo:
    nvidia = _query_nvidia_smi()
    notes = list(nvidia.notes)
    if nvidia.name:
        return _finalize_gpu(nvidia)

    if os.name == "nt":
        wmi = _query_wmi_gpu()
        notes.extend(wmi.notes)
        if wmi.name:
            wmi.notes = notes
            return _finalize_gpu(wmi)

    notes.append("Дискретная GPU не обнаружена; вычисления будут выполняться на CPU.")
    return _finalize_gpu(_GpuInfo(notes=notes))


# ---------------------------------------------------------------------------
# Detection assembly
# ---------------------------------------------------------------------------


def _collect_hardware() -> HardwareInfo:
    notes: list[str] = []

    cpu_name, cpu_cores, cpu_threads, cpu_notes = _detect_cpu()
    notes.extend(cpu_notes)

    ram_total, ram_available, _ram_source, ram_error = _read_ram()
    if ram_total <= 0:
        detail = f" ({ram_error})" if ram_error else ""
        notes.append(f"Не удалось определить объём оперативной памяти{detail}.")
    elif ram_available <= 0:
        notes.append("Не удалось определить доступный объём оперативной памяти.")

    gpu = _detect_gpu()
    notes.extend(gpu.notes)

    os_name, os_note = _detect_os_name()
    if os_note:
        notes.append(os_note)

    profile = _recommend_profile(ram_total, gpu.vram_total_mb, gpu.name)
    info = HardwareInfo(
        cpu_name=cpu_name,
        cpu_cores=cpu_cores,
        cpu_threads=cpu_threads,
        ram_total_gb=ram_total,
        ram_available_gb=ram_available,
        gpu_name=gpu.name,
        vram_total_mb=gpu.vram_total_mb,
        vram_free_mb=gpu.vram_free_mb,
        cuda_available=gpu.cuda_available,
        compute_capability=gpu.compute_capability,
        driver_version=gpu.driver_version,
        os_name=os_name,
        python_version=platform.python_version(),
        recommended_profile=profile,
        notes=_dedupe_notes(notes),
    )
    return info


# ---------------------------------------------------------------------------
# Model recommendations
# ---------------------------------------------------------------------------


def _vlm_tier(model_id: str) -> str:
    lower = (model_id or "").lower()
    for tier in reversed(VLM_TIER_ORDER):
        if tier in lower or VLM_BY_TIER[tier].lower() == lower:
            return tier
    return "2b"


def _select_vlm_models(
    ram_gb: float, vram_gb: float, cuda_usable: bool
) -> tuple[str, str]:
    """Return ``(default_vlm, quality_vlm)`` for the available memory.

    CPU-only systems stay on the 2B model: a 4B/8B VLM on CPU is too slow for
    practical video analysis even when the RAM technically fits it.
    """
    if not cuda_usable:
        return VLM_2B, VLM_2B

    quality_tier = "2b"
    for tier in VLM_TIER_ORDER:
        if (
            ram_gb >= VLM_MIN_RAM_GB[tier]
            and vram_gb >= VLM_MIN_VRAM_GB[tier]
        ):
            quality_tier = tier

    default_tier = "2b"
    for tier in VLM_TIER_ORDER:
        required_vram = (
            VLM_MIN_VRAM_GB[tier] + VLM_DEFAULT_VRAM_HEADROOM_GB[tier]
        )
        if ram_gb >= VLM_MIN_RAM_GB[tier] and vram_gb >= required_vram:
            default_tier = tier
    if VLM_TIER_ORDER.index(default_tier) > VLM_TIER_ORDER.index(quality_tier):
        default_tier = quality_tier
    return VLM_BY_TIER[default_tier], VLM_BY_TIER[quality_tier]


def _recommend_whisper(
    ram_gb: float, vram_gb: float, cuda_usable: bool
) -> tuple[str, str, str]:
    if cuda_usable and vram_gb >= 2.5:
        if vram_gb >= 7.5:
            model = "medium"
        elif vram_gb >= 3.5:
            model = "small"
        else:
            model = "base"
        return model, "cuda", "float16"

    if ram_gb >= 8.0:
        model = "small"
    elif ram_gb >= 5.5:
        model = "base"
    else:
        model = "tiny"
    return model, "cpu", "int8"


def _estimate_llama_ngl(model_id: str, vram_gb: float, cuda_usable: bool) -> int:
    """Estimate ``llama.cpp`` GPU layers; 99 is the "all layers" sentinel."""
    if not cuda_usable or vram_gb < VLM_MIN_VRAM_GB["2b"]:
        return 0
    tier = _vlm_tier(model_id)
    full_vram = VLM_FULL_VRAM_GB[tier]
    if vram_gb >= full_vram + 0.75:
        return 99
    usable = max(0.0, vram_gb - 0.8)  # reserve some VRAM for context/overhead
    ratio = usable / full_vram if full_vram else 0.0
    layers = VLM_APPROX_LAYERS[tier]
    # Keep at least 25% of the model on CPU, otherwise this is not really a
    # partial-offload recommendation.
    partial = int(round(ratio * layers))
    return max(1, min(int(round(layers * 0.75)), partial))


def _recommend_context(ram_gb: float, vram_gb: float, cuda_usable: bool) -> int:
    if not cuda_usable or vram_gb < 4.5:
        return 4096
    if ram_gb >= 24.0 and vram_gb >= 10.0:
        return 16384
    return 8192


def _recommend_sample_fps(ram_gb: float, vram_gb: float, cuda_usable: bool) -> float:
    if not cuda_usable or ram_gb < 8.0:
        return 0.5
    if ram_gb >= 16.0 and vram_gb >= 8.0:
        return 1.5
    return 1.0


def _build_explanation(
    hardware: HardwareInfo,
    profile: str,
    default_vlm: str,
    quality_vlm: str,
    whisper_model: str,
    whisper_device: str,
    whisper_compute: str,
    llama_ngl: int,
    context: int,
    sample_fps: float,
    ram_gb: float,
    vram_gb: float,
    cuda_usable: bool,
) -> str:
    parts: list[str] = []
    if profile == PROFILE_QUALITY:
        parts.append(
            f"Профиль «quality»: {_fmt_num(ram_gb)} ГБ ОЗУ и "
            f"{_fmt_num(vram_gb)} ГБ видеопамяти достаточно для качественного анализа."
        )
    elif profile == PROFILE_BALANCED:
        parts.append(
            f"Профиль «balanced»: {_fmt_num(ram_gb)} ГБ ОЗУ и "
            f"{_fmt_num(vram_gb)} ГБ видеопамяти — разумный баланс скорости и качества."
        )
    else:
        reason = (
            "без дискретной GPU анализ идёт на CPU"
            if vram_gb <= 0
            else "доступной памяти немного"
        )
        parts.append(
            f"Профиль «light»: {reason} "
            f"({_fmt_num(ram_gb)} ГБ ОЗУ, {_fmt_num(vram_gb)} ГБ VRAM)."
        )

    if hardware.gpu_name:
        gpu_text = hardware.gpu_name
        if vram_gb > 0:
            gpu_text += f" ({_fmt_num(vram_gb)} ГБ VRAM)"
        parts.append(f"GPU: {gpu_text}.")
        cuda_variant = cuda_variant_for(hardware)
        if cuda_variant:
            label = "CUDA 13.5" if cuda_variant == "cuda135" else "CUDA 12.4"
            parts.append(
                f"Для этой видеокарты доступна сборка llama.cpp с {label} — "
                "она ускоряет Qwen3-VL и Whisper; Vulkan работает без неё."
            )
    else:
        parts.append("Дискретная GPU не обнаружена.")

    if llama_ngl >= 99:
        parts.append("VLM полностью размещается в видеопамяти.")
    elif llama_ngl > 0:
        parts.append(
            f"В видеопамять выгружается {llama_ngl} "
            f"{_layers_word(llama_ngl)} VLM, остальные слои считаются на CPU."
        )
    elif cuda_usable:
        parts.append("Видеопамяти недостаточно для выгрузки слоёв VLM — расчёт на CPU.")
    else:
        parts.append("CUDA не подтверждена — VLM и Whisper работают на CPU.")

    parts.append(f"По умолчанию выбран {default_vlm}.")
    if quality_vlm != default_vlm:
        parts.append(
            f"Для максимального качества доступна {quality_vlm}, "
            "но ей потребуется больше видеопамяти."
        )
    else:
        parts.append("Более тяжёлая VLM не рекомендуется для этого оборудования.")

    parts.append(
        f"Whisper: {whisper_model} ({whisper_device}, {whisper_compute}), "
        f"контекст {context} токенов, частота анализа {sample_fps:g} кадр/с."
    )

    if ram_gb < VLM_MIN_RAM_GB["2b"]:
        parts.append(
            f"Внимание: {_fmt_num(ram_gb)} ГБ ОЗУ меньше минимальных "
            f"{_fmt_num(VLM_MIN_RAM_GB['2b'])} ГБ для модели 2B."
        )
    if cuda_usable and vram_gb <= 4.5:
        parts.append(
            f"При {_fmt_num(vram_gb)} ГБ VRAM часть слоёв останется на CPU; "
            "закройте игры и браузер перед анализом."
        )
    if hardware.ram_available_gb and hardware.ram_available_gb < 2.0:
        parts.append("Сейчас свободно меньше 2 ГБ ОЗУ — закройте лишние приложения.")
    if ram_gb <= 0:
        parts.append("Объём ОЗУ определить не удалось, поэтому рекомендации предварительные.")
    return " ".join(parts)


def recommend_models(
    hardware: HardwareInfo | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return VLM/Whisper settings appropriate for ``hardware``.

    The returned mapping intentionally contains exactly the keys consumed by
    the settings/model UI; it does not depend on the model manager.
    """
    info = _coerce_hardware(hardware)
    ram_gb = max(0.0, _as_float(info.ram_total_gb))
    vram_mb = max(0, _as_int(info.vram_total_mb))
    vram_gb = vram_mb / 1024.0
    cuda_usable = (
        bool(info.cuda_available)
        or _looks_like_nvidia(info.gpu_name)
        # Callers may pass only a VRAM size (hardware snapshots/tests).  With
        # no vendor name, treat a usable amount of VRAM as the best hint.
        or (vram_mb > 0 and not _clean_text(info.gpu_name))
    ) and vram_gb >= VLM_MIN_VRAM_GB["2b"]

    default_vlm, quality_vlm = _select_vlm_models(ram_gb, vram_gb, cuda_usable)
    whisper_model, whisper_device, whisper_compute = _recommend_whisper(
        ram_gb, vram_gb, cuda_usable
    )
    llama_ngl = _estimate_llama_ngl(default_vlm, vram_gb, cuda_usable)
    context = _recommend_context(ram_gb, vram_gb, cuda_usable)
    sample_fps = _recommend_sample_fps(ram_gb, vram_gb, cuda_usable)
    profile = _recommend_profile(ram_gb, vram_mb, info.gpu_name)
    explanation = _build_explanation(
        info,
        profile,
        default_vlm,
        quality_vlm,
        whisper_model,
        whisper_device,
        whisper_compute,
        llama_ngl,
        context,
        sample_fps,
        ram_gb,
        vram_gb,
        cuda_usable,
    )
    return {
        "default_vlm": default_vlm,
        "quality_vlm": quality_vlm,
        "whisper_model": whisper_model,
        "whisper_device": whisper_device,
        "whisper_compute": whisper_compute,
        "llama_ngl": llama_ngl,
        "context": context,
        "sample_fps": sample_fps,
        "explanation": explanation,
    }


# ---------------------------------------------------------------------------
# Current memory status and fit checks
# ---------------------------------------------------------------------------


def _percent(used: float, total: float) -> float:
    if total <= 0:
        return 0.0
    return round(max(0.0, min(100.0, used / total * 100.0)), 1)


def get_memory_status() -> dict[str, Any]:
    """Return current RAM/VRAM usage, using only safe read-only probes.

    When a value cannot be measured it is returned as ``0`` together with a
    source marker; the function never raises and never invents readings.
    """
    ram_total, ram_available, ram_source, _ram_error = _read_ram()
    ram_total = max(0.0, _as_float(ram_total))
    ram_available = max(0.0, min(_as_float(ram_available), ram_total))
    ram_used = max(0.0, ram_total - ram_available)

    gpu = _query_nvidia_smi()
    vram_total = max(0, _as_int(gpu.vram_total_mb))
    vram_free = max(0, _as_int(gpu.vram_free_mb))
    if vram_total:
        vram_free = min(vram_free, vram_total)
    else:
        vram_free = 0
    vram_used = max(0, vram_total - vram_free)

    return {
        "ram_total_gb": round(ram_total, 2),
        "ram_available_gb": round(ram_available, 2),
        "ram_used_gb": round(ram_used, 2),
        "ram_percent": _percent(ram_used, ram_total),
        "vram_total_mb": vram_total,
        "vram_free_mb": vram_free,
        "vram_used_mb": vram_used,
        "vram_percent": _percent(vram_used, vram_total),
        "gpu_name": gpu.name,
        "ram_source": ram_source,
        "vram_source": gpu.source or "unavailable",
    }


def can_run_model(
    required_ram_gb: float,
    required_vram_gb: float,
    hardware: HardwareInfo | Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """Check whether the machine has enough total memory for a model.

    The VRAM requirement is treated as a hard requirement.  When only VRAM is
    insufficient, callers can still offer the CPU/partial-offload variant, but
    this function deliberately reports ``False`` instead of promising a
    configuration the user did not ask about.
    """
    info = _coerce_hardware(hardware)
    ram_needed = max(0.0, _as_float(required_ram_gb))
    vram_needed = max(0.0, _as_float(required_vram_gb))
    ram_total = max(0.0, _as_float(info.ram_total_gb))
    vram_total = max(0, _as_int(info.vram_total_mb))
    vram_total_gb = vram_total / 1024.0

    if ram_needed <= 0 and vram_needed <= 0:
        return True, "Модель не предъявляет особых требований к памяти."

    if ram_total <= 0:
        return (
            False,
            "Не удалось определить объём оперативной памяти — "
            "запуск модели нельзя подтвердить.",
        )
    if ram_needed > ram_total + 1e-6:
        return (
            False,
            f"Недостаточно ОЗУ: требуется {_fmt_num(ram_needed)} ГБ, "
            f"доступно {_fmt_num(ram_total)} ГБ.",
        )

    if vram_needed > 0:
        if vram_total <= 0:
            return (
                False,
                f"Видеокарта не обнаружена, а модели требуется "
                f"{_fmt_num(vram_needed)} ГБ видеопамяти.",
            )
        if vram_needed > vram_total_gb + 1e-6:
            return (
                False,
                f"Недостаточно видеопамяти: требуется {_fmt_num(vram_needed)} ГБ, "
                f"доступно {_fmt_num(vram_total_gb)} ГБ.",
            )

    message = (
        f"Достаточно памяти: ОЗУ {_fmt_num(ram_total)} ГБ "
        f"(нужно {_fmt_num(ram_needed)}), VRAM {_fmt_num(vram_total_gb)} ГБ "
        f"(нужно {_fmt_num(vram_needed)})."
    )
    available_ram = max(0.0, _as_float(info.ram_available_gb))
    if available_ram > 0 and available_ram < ram_needed:
        message += (
            f" Сейчас свободно {_fmt_num(available_ram)} ГБ ОЗУ — "
            "закройте лишние приложения."
        )
    if vram_needed > 0 and not info.cuda_available:
        message += " CUDA не подтверждена; возможен CPU-режим с меньшей скоростью."
    return True, message

