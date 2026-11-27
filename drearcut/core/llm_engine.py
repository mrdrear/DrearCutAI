"""Managed llama.cpp server runtime and OpenAI-compatible vision client.

The user never starts a server manually.  DrearCut launches a private
``llama-server`` on localhost, waits for model load, offloads a safe number of
layers when a GPU backend is available, falls back to CPU on failure and
terminates the child process when the application exits.
"""

from __future__ import annotations

import atexit
import base64
import json
import logging
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import requests

from ..config import get_settings
from ..errors import LlamaRuntimeError, ModelNotInstalledError
from ..paths import data_dir, find_llama_runtime, logs_dir
from .components import ComponentManager
from .models import HardwareInfo
from .model_manager import ModelManager

log = logging.getLogger(__name__)


def _no_window_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _backend_name(variant: str) -> str:
    lower = (variant or "").lower()
    if lower.startswith("cuda"):
        return "CUDA"
    if "vulkan" in lower:
        return "Vulkan"
    return "CPU"


def _is_nvidia_hardware(hardware: HardwareInfo | None) -> bool:
    if hardware is None:
        return False
    if hardware.cuda_available:
        return True
    name = (hardware.gpu_name or "").lower()
    return any(token in name for token in ("nvidia", "geforce", "rtx", "quadro", "tesla"))


def _server_args(
    *,
    exe: Path,
    model_path: Path,
    mmproj_path: Path,
    port: int,
    context: int,
    threads: int,
    ngl: int | str,
) -> list[str]:
    """Build llama-server arguments; GPU runs let llama.cpp fit layers itself."""
    args = [
        str(exe),
        "--model",
        str(model_path),
        "--mmproj",
        str(mmproj_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(context),
        "--parallel",
        "1",
        "--threads",
        str(threads),
        "--gpu-layers",
        str(ngl),
    ]
    if str(ngl).strip().lower() in ("0", ""):
        # Pure CPU: the projector cannot be offloaded and warmup only adds time.
        args.extend(["--no-mmproj-offload", "--no-warmup"])
    else:
        # Fit automatically reduces layers/context when VRAM is tight instead
        # of failing the whole GPU start.  512 MiB stays free for the desktop.
        args.extend(["--fit", "on", "--fit-target", "512"])
        # Vulkan reports device/offload details only at debug verbosity; this
        # keeps the GPU status accurate without spamming per-token output.
        args.extend(["--verbosity", "4"])
    # --jinja ensures the model's native Qwen chat template is used.
    args.append("--jinja")
    return args


_OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.I)
_DEVICE_RE = re.compile(
    r"using device\s+([A-Za-z0-9_.-]+)(?:\s+\(([^)]*)\))?", re.I
)


def _parse_gpu_log(text: str, variant: str = "") -> tuple[int, int, str]:
    """Return ``(offloaded_layers, total_layers, device)`` from a server log."""
    offloaded = 0
    total = 0
    device = ""
    match = _OFFLOAD_RE.search(text or "")
    if match:
        offloaded = int(match.group(1))
        total = int(match.group(2))
    device_match = _DEVICE_RE.search(text or "")
    if device_match:
        device = device_match.group(1)
        if device_match.group(2):
            device = f"{device} · {device_match.group(2).strip()}"
    if not device:
        device = _backend_name(variant)
    return offloaded, total, device



def _image_data_uri(path: str | Path) -> str:
    path = Path(path)
    data = path.read_bytes()
    suffix = path.suffix.lower()
    mime = {
        ".png": "image/png",
        ".webp": "image/webp",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".bmp": "image/bmp",
    }.get(suffix, "image/jpeg")
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def parse_json_response(text: str) -> Any:
    """Extract a JSON array/object from a local model response."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Пустой ответ модели")
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Locate the first balanced JSON structure outside of prose.
    starts = [idx for idx in (cleaned.find("["), cleaned.find("{")) if idx >= 0]
    if not starts:
        raise ValueError("В ответе модели нет JSON")
    start = min(starts)
    opening = cleaned[start]
    closing = "]" if opening == "[" else "}"
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(cleaned)):
        char = cleaned[idx]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                candidate = cleaned[start : idx + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    # Remove trailing commas, a common small-model mistake.
                    import re

                    repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
                    return json.loads(repaired)
    raise ValueError("Не удалось разобрать JSON от модели")


class LlamaEngine:
    """Singleton-like lazily started local inference server."""

    def __init__(self, component_manager: ComponentManager | None = None):
        self.components = component_manager or ComponentManager()
        self.model_manager = ModelManager()
        self._lock = threading.RLock()
        self._process: subprocess.Popen | None = None
        self._port: int = 0
        self._model_id = ""
        self._runtime_variant = ""
        self._runtime_exe = Path()
        self._log_handle = None
        self._started_at = 0.0
        self._last_error = ""
        self._requested_ngl: int | str = 0
        self._gpu_layers_offloaded = 0
        self._gpu_layers_total = 0
        self._device_name = ""
        self._server_log = logs_dir() / "llama-server.log"
        self._client = requests.Session()
        self._hardware: HardwareInfo | None = None
        atexit.register(self.shutdown)

    # ------------------------------------------------------------------
    # Process lifecycle
    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return bool(self._process and self._process.poll() is None and self._port)

    @property
    def port(self) -> int:
        return self._port

    @property
    def model_id(self) -> str:
        return self._model_id

    def detect_hardware(self) -> HardwareInfo | None:
        if self._hardware is not None:
            return self._hardware
        try:
            from .hardware import detect_hardware

            self._hardware = detect_hardware()
        except Exception:
            log.debug("Hardware detection unavailable", exc_info=True)
        return self._hardware

    def _select_runtime(self) -> tuple[str, Path]:
        paths = self.components.llama_runtime_paths()
        if not paths:
            bundled = find_llama_runtime()
            if not bundled:
                raise LlamaRuntimeError(
                    "AI-движок llama.cpp не установлен.",
                    hint="Установите встроенный AI-движок в настройках DrearCut AI.",
                )
            return "bundled", bundled
        hardware = self.detect_hardware()
        backend = str(get_settings().get("models.llama_backend", "auto")).lower()
        cuda_variants = self._cuda_variants(hardware)

        if backend == "cpu":
            if "cpu" in paths:
                return "cpu", paths["cpu"]
            # No CPU package: run the installed GPU build with zero layers.
            variant = next(iter(paths))
            return variant, paths[variant]

        if backend == "cuda":
            for variant in cuda_variants:
                if variant in paths:
                    return variant, paths[variant]
            log.warning("CUDA backend requested but not installed; using automatic fallback")

        if backend == "vulkan" and "vulkan" in paths:
            return "vulkan", paths["vulkan"]

        for variant in cuda_variants:
            if variant in paths:
                return variant, paths[variant]
        if "vulkan" in paths:
            return "vulkan", paths["vulkan"]
        if "cpu" in paths:
            return "cpu", paths["cpu"]
        variant = next(iter(paths))
        return variant, paths[variant]

    def _cuda_variants(self, hardware: HardwareInfo | None) -> list[str]:
        """Ordered CUDA builds compatible with the detected NVIDIA GPU."""
        if hardware is not None and hardware.gpu_name and not _is_nvidia_hardware(hardware):
            return []
        try:
            from .hardware import cuda_variant_for, parse_compute_capability

            preferred = cuda_variant_for(hardware)
            major, minor = parse_compute_capability(
                hardware.compute_capability if hardware else ""
            )
        except Exception:
            preferred = None
            major = minor = 0
        if (major, minor) >= (10, 0):
            return ["cuda135"]
        if major and (major, minor) < (7, 5):
            # CUDA 13 dropped pre-Turing GPUs (GTX 10 series is compute 6.x).
            return ["cuda124"]
        ordered: list[str] = []
        for name in (preferred, "cuda124", "cuda135"):
            if name and name not in ordered:
                ordered.append(name)
        return ordered

    def _resolve_ngl(self, variant: str, force_cpu: bool = False) -> int | str:
        if force_cpu or variant == "cpu":
            return 0
        value = get_settings().get("models.llama_gpu_layers", "auto")
        if isinstance(value, bool):
            return "auto"
        if isinstance(value, int):
            return max(0, value)
        text = str(value or "auto").strip().lower()
        if text in ("", "auto", "all"):
            return text or "auto"
        if text in ("0", "none", "cpu", "off", "false"):
            return 0
        try:
            return max(0, int(float(text)))
        except (TypeError, ValueError):
            return "auto"

    def _fallback_variants(
        self, primary: str, hardware: HardwareInfo | None
    ) -> list[str]:
        backend = str(get_settings().get("models.llama_backend", "auto")).lower()
        if backend == "cpu":
            return []
        names: list[str] = []
        if primary.startswith("cuda"):
            names.extend(name for name in self._cuda_variants(hardware) if name != primary)
            names.append("vulkan")
        elif "vulkan" in primary:
            names.extend(self._cuda_variants(hardware))
        names.append("cpu")
        ordered: list[str] = []
        for name in names:
            if name != primary and name not in ordered:
                ordered.append(name)
        return ordered


    def ensure_started(self, model_id: str | None = None, timeout: float = 300.0) -> None:
        with self._lock:
            settings = get_settings()
            model_id = model_id or str(settings.get("analysis.vlm_model_id", "qwen3-vl-2b-q4"))
            if self.running and self._model_id == model_id:
                return
            self.stop()
            if not model_id:
                raise ModelNotInstalledError("Не выбрана визуальная AI-модель.")
            model_path, mmproj_path = self.model_manager.installed_paths(model_id)
            runtime_variant, runtime_exe = self._select_runtime()
            hardware = self.detect_hardware()
            backend = str(settings.get("models.llama_backend", "auto")).lower()
            force_cpu = backend == "cpu"
            primary_ngl = self._resolve_ngl(runtime_variant, force_cpu)
            paths = self.components.llama_runtime_paths()

            attempts: list[tuple[str, Path, int | str]] = []
            seen: set[tuple[str, str]] = set()

            def add_attempt(variant: str, ngl: int | str) -> None:
                if variant == runtime_variant:
                    exe = runtime_exe
                elif variant in paths:
                    exe = paths[variant]
                else:
                    return
                key = (variant, str(ngl))
                if key in seen:
                    return
                seen.add(key)
                attempts.append((variant, exe, ngl))

            add_attempt(runtime_variant, primary_ngl)
            if primary_ngl not in (0, "0") and str(primary_ngl).lower() != "auto":
                # "all" / a fixed count can overflow VRAM; retry with fit.
                add_attempt(runtime_variant, "auto")
            if not force_cpu:
                for variant in self._fallback_variants(runtime_variant, hardware):
                    ngl = self._resolve_ngl(variant)
                    if ngl not in (0, "0") and str(ngl).lower() != "auto":
                        ngl = "auto"
                    add_attempt(variant, ngl)

            last_exc: Exception | None = None
            for idx, (variant, exe, ngl) in enumerate(attempts):
                try:
                    self._launch(
                        exe=exe,
                        model_id=model_id,
                        model_path=model_path,
                        mmproj_path=mmproj_path,
                        ngl=ngl,
                        timeout=timeout,
                        variant=variant,
                    )
                    if idx > 0:
                        log.warning(
                            "llama.cpp started using fallback backend: %s (ngl=%s)",
                            variant,
                            ngl,
                        )
                    return
                except Exception as exc:
                    last_exc = exc
                    self._last_error = str(exc)
                    self.stop()
                    log.warning(
                        "llama.cpp attempt %s (%s/%s) failed: %s",
                        idx + 1,
                        variant,
                        ngl,
                        exc,
                    )
            hint = (
                "Установите Vulkan/CPU-движок в разделе «AI и модели» "
                "или освободите видеопамять."
            )
            raise LlamaRuntimeError(
                "Локальный AI-движок не смог загрузить модель.",
                hint=hint,
                details=str(last_exc or self._last_error),
            )


    def _launch(
        self,
        *,
        exe: Path,
        model_id: str,
        model_path: Path,
        mmproj_path: Path,
        ngl: int | str,
        timeout: float,
        variant: str,
    ) -> None:
        settings = get_settings()
        port = _free_port()
        threads = int(settings.get("models.llama_threads", 0) or 0)
        if threads <= 0:
            try:
                threads = max(2, (os.cpu_count() or 4) - 1)
            except Exception:
                threads = 4
        context = int(settings.get("models.llama_context", 8192) or 8192)
        if str(ngl).strip().lower() in ("0", ""):
            context = min(context, 8192)
        args = _server_args(
            exe=exe,
            model_path=model_path,
            mmproj_path=mmproj_path,
            port=port,
            context=context,
            threads=threads,
            ngl=ngl,
        )
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["LLAMA_LOG_COLORS"] = "0"
        self._server_log.parent.mkdir(parents=True, exist_ok=True)
        try:
            log_offset = self._server_log.stat().st_size
        except OSError:
            log_offset = 0
        self._log_handle = open(self._server_log, "a", encoding="utf-8", buffering=1)
        self._log_handle.write(
            f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start {variant} ngl={ngl} =====\n"
        )
        self._log_handle.flush()
        log.info("Starting llama-server: variant=%s ngl=%s port=%s", variant, ngl, port)
        process = subprocess.Popen(
            args,
            cwd=str(exe.parent),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            creationflags=_no_window_flags(),
            env=env,
        )
        self._process = process
        self._port = port
        self._model_id = model_id
        self._runtime_variant = variant
        self._runtime_exe = exe
        self._started_at = time.monotonic()
        self._requested_ngl = ngl
        self._gpu_layers_offloaded = 0
        self._gpu_layers_total = 0
        self._device_name = ""
        deadline = time.monotonic() + timeout
        last_health = ""
        while time.monotonic() < deadline:
            if process.poll() is not None:
                tail = self._read_log_since(log_offset) or self._read_log_tail(60)
                raise LlamaRuntimeError(
                    "AI-движок завершился при загрузке модели.",
                    details=tail[-8000:],
                )
            try:
                response = self._client.get(
                    f"http://127.0.0.1:{port}/health", timeout=2.0
                )
                if response.status_code == 200:
                    payload = response.json() if response.content else {}
                    if str(payload.get("status", "ok")).lower() in ("ok", "ready"):
                        offloaded, total, device = _parse_gpu_log(
                            self._read_log_since(log_offset), variant
                        )
                        self._gpu_layers_offloaded = offloaded
                        self._gpu_layers_total = total
                        self._device_name = device
                        log.info(
                            "llama-server ready in %.1f s (backend=%s, ngl=%s, "
                            "offloaded=%s/%s, device=%s)",
                            time.monotonic() - self._started_at,
                            _backend_name(variant),
                            ngl,
                            offloaded,
                            total or "?",
                            device,
                        )
                        if offloaded <= 0 and _backend_name(variant) != "CPU":
                            log.warning(
                                "llama.cpp reported no GPU layers; check the server log %s",
                                self._server_log,
                            )
                        return
                last_health = f"{response.status_code}: {response.text[:160]}"
            except requests.RequestException:
                pass
            time.sleep(0.65)
        tail = self._read_log_since(log_offset) or self._read_log_tail(60)
        raise LlamaRuntimeError(
            "Модель не загрузилась за отведённое время.",
            details=(last_health + "\n" + tail[-8000:]).strip(),
        )

    def stop(self) -> None:
        with self._lock:
            process = self._process
            self._process = None
            if process is not None and process.poll() is None:
                log.info("Stopping llama-server pid=%s", process.pid)
                try:
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=12,
                            creationflags=_no_window_flags(),
                        )
                    else:
                        process.terminate()
                except Exception:
                    log.debug("Clean process termination failed", exc_info=True)
                try:
                    process.wait(timeout=10)
                except Exception:
                    try:
                        process.kill()
                    except Exception:
                        pass
            self._port = 0
            if self._log_handle is not None:
                try:
                    self._log_handle.flush()
                    self._log_handle.close()
                except Exception:
                    pass
                self._log_handle = None

    def shutdown(self) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def health(self) -> dict:
        if not self.running:
            return {"running": False, "model_id": self._model_id}
        try:
            response = self._client.get(
                f"http://127.0.0.1:{self._port}/health", timeout=2.5
            )
            return {
                "running": response.status_code == 200,
                "model_id": self._model_id,
                "runtime": self._runtime_variant,
                "backend": _backend_name(self._runtime_variant),
                "gpu_layers_offloaded": self._gpu_layers_offloaded,
                "gpu_layers_total": self._gpu_layers_total,
                "device": self._device_name,
                "port": self._port,
                "uptime": round(time.monotonic() - self._started_at, 1),
                "raw": response.json() if response.content else {},
            }
        except Exception as exc:
            return {"running": False, "model_id": self._model_id, "error": str(exc)}

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        images: Sequence[str | Path] = (),
        max_tokens: int = 1200,
        temperature: float = 0.2,
        timeout: float = 600.0,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        if not self.running:
            raise LlamaRuntimeError("AI-движок не запущен.")
        payload_messages: list[dict[str, Any]] = []
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                content_parts: list[dict[str, Any]] = []
                if images and message.get("role") == "user":
                    for image in images:
                        content_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": _image_data_uri(image)},
                            }
                        )
                content_parts.append({"type": "text", "text": content})
                payload_messages.append({"role": message.get("role", "user"), "content": content_parts})
            else:
                payload_messages.append(dict(message))
        payload: dict[str, Any] = {
            "model": self._model_id,
            "messages": payload_messages,
            "max_tokens": max(32, int(max_tokens)),
            "temperature": max(0.0, min(1.5, float(temperature))),
            "top_p": 0.92,
            "repeat_penalty": 1.05,
            "stream": False,
            "cache_prompt": True,
        }
        if response_format:
            payload["response_format"] = response_format
        try:
            response = self._client.post(
                f"http://127.0.0.1:{self._port}/v1/chat/completions",
                json=payload,
                timeout=(10.0, timeout),
            )
        except requests.RequestException as exc:
            raise LlamaRuntimeError(
                "Связь с локальным AI-движком прервалась.", details=str(exc)
            ) from exc
        if response.status_code >= 400:
            text = response.text[:1000]
            if "image" in text.lower() and "not supported" in text.lower():
                raise LlamaRuntimeError(
                    "Эта сборка AI-движка не поддерживает изображения.",
                    hint="Переустановите AI-движок в настройках DrearCut AI.",
                    details=text,
                )
            raise LlamaRuntimeError(
                f"AI-движок вернул ошибку HTTP {response.status_code}.", details=text
            )
        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice.get("message") or {}
            content = message.get("content") or ""
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            return str(content).strip()
        except Exception as exc:
            raise LlamaRuntimeError(
                "Не удалось прочитать ответ AI-движка.",
                details=response.text[:1000],
            ) from exc

    def chat_json(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        images: Sequence[str | Path] = (),
        max_tokens: int = 1200,
        temperature: float = 0.2,
        timeout: float = 600.0,
    ) -> Any:
        text = self.chat(
            messages,
            images=images,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
        )
        return parse_json_response(text)

    def _read_log_tail(self, lines: int = 80) -> str:
        try:
            if not self._server_log.is_file():
                return ""
            with self._server_log.open("r", encoding="utf-8", errors="replace") as handle:
                content = handle.readlines()
            return "".join(content[-lines:]).strip()
        except Exception:
            return ""

    def _read_log_since(self, offset: int, limit: int = 64_000) -> str:
        """Read the current server session's log (from ``offset``)."""
        try:
            if not self._server_log.is_file():
                return ""
            with self._server_log.open("r", encoding="utf-8", errors="replace") as handle:
                handle.seek(max(0, offset))
                return handle.read(limit).strip()
        except Exception:
            return ""

    def status(self) -> dict:
        hardware = self._hardware
        return {
            "running": self.running,
            "model_id": self._model_id,
            "runtime_variant": self._runtime_variant,
            "backend": _backend_name(self._runtime_variant),
            "requested_ngl": self._requested_ngl,
            "gpu_layers_offloaded": self._gpu_layers_offloaded,
            "gpu_layers_total": self._gpu_layers_total,
            "gpu_active": self._gpu_layers_offloaded > 0,
            "device": self._device_name,
            "gpu_name": hardware.gpu_name if hardware else "",
            "vram_free_mb": hardware.vram_free_mb if hardware else 0,
            "port": self._port,
            "last_error": self._last_error,
            "log": str(self._server_log),
        }


_engine: LlamaEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> LlamaEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = LlamaEngine()
        return _engine


def shutdown_engine() -> None:
    global _engine
    with _engine_lock:
        if _engine is not None:
            _engine.shutdown()
            _engine = None
