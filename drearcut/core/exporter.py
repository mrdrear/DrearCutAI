"""Vertical clip rendering with face-tracked crop, subtitles and audio."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np

from ..config import get_settings
from ..errors import ExportError, ProjectError
from ..paths import data_root, find_ffmpeg, temp_dir
from .crop import CropPlan, build_crop_plan, fit_rect
from .database import Database
from .encoders import resolve_encoder, video_encoder_args
from .media import MediaService
from .models import (
    AnalysisBundle,
    ClipRecord,
    ExportOptions,
    ExportRecord,
    FrameSample,
    MediaInfo,
    ProjectRecord,
    TranscriptionResult,
    clamp,
    clip_count_text,
    clip_hashtags,
    utc_now,
)
from .presets import get_preset
from .cleanup import cleanup_config_from_json, plan_clip_cleanup, remap_cues
from .content import (
    OverlayPlan,
    build_overlay_ass,
    load_logo,
    make_cover,
    overlay_logo,
    replace_with_mixed,
    streamer_frame,
    variant_hook_texts,
)
from .tracking import detect_facecam_region
from .subtitle_track import load_clip_cues, shift_cues
from .vision import VisualAnalyzer

log = logging.getLogger(__name__)

ProgressCallback = Callable[[dict], None]


def _no_window_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def safe_filename(name: str, max_length: int = 74) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", name or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    if not cleaned:
        cleaned = "clip"
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if cleaned.upper() in reserved:
        cleaned = f"_{cleaned}"
    return cleaned[:max_length].rstrip(" .")


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    for index in range(2, 999):
        candidate = path.with_name(f"{stem}_{index}{suffix}")
        if not candidate.exists():
            return candidate
    return path.with_name(f"{stem}_{int(time.time())}{suffix}")


@dataclass
class ExportResult:
    files: list[Path]
    export_id: str = ""
    warnings: list[str] | None = None


class ExportService:
    def __init__(
        self,
        db: Database,
        media: MediaService | None = None,
        vision: VisualAnalyzer | None = None,
    ):
        self.db = db
        self.media = media or MediaService()
        self.vision = vision or VisualAnalyzer(self.media)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def output_directory(self, project: ProjectRecord | None = None) -> Path:
        configured = str(get_settings().get("export.output_dir", "") or "").strip()
        if configured:
            return Path(configured).expanduser().resolve()
        base = data_root() / "exports"
        if project:
            base = base / safe_filename(project.display_name, 60)
        base.mkdir(parents=True, exist_ok=True)
        return base

    def export_clips(
        self,
        project: ProjectRecord,
        clips: Sequence[ClipRecord],
        options: ExportOptions,
        *,
        progress: ProgressCallback | None = None,
        cancel: Event | None = None,
        pause: Event | None = None,
    ) -> ExportResult:
        if not clips:
            raise ExportError("Не выбрано ни одного клипа для экспорта.")
        source = Path(project.source_path)
        if not source.is_file():
            raise ProjectError(
                "Исходное видео не найдено. Найдите файл проекта перед экспортом."
            )
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            from ..errors import FFmpegNotFoundError

            raise FFmpegNotFoundError()
        preset = get_preset(options.preset_id)
        output_dir = Path(options.output_dir) if options.output_dir else self.output_directory(project)
        output_dir.mkdir(parents=True, exist_ok=True)
        bundle = self._load_bundle(project)
        record = ExportRecord(
            project_id=project.id,
            clip_ids=[clip.id for clip in clips],
            preset_id=preset.id,
            resolution=f"{options.width}×{options.height}",
            output_dir=str(output_dir),
            status="running",
            created_at=utc_now(),
        )
        self.db.create_export(record)
        files: list[Path] = []
        warnings: list[str] = []
        encoder_codec, encoder_note = resolve_encoder(
            options.video_encoder, ffmpeg
        )
        if encoder_note:
            warnings.append(encoder_note)
        log.info(
            "Export video encoder: %s (requested %s)",
            encoder_codec,
            options.video_encoder,
        )
        try:
            variant_count = max(1, min(3, int(options.variant_count or 1)))
            total_jobs = max(1, len(clips) * variant_count)
            job_index = 0
            for index, clip in enumerate(clips):
                for variant_index in range(variant_count):
                    self._wait(pause, cancel)
                    base = job_index / total_jobs
                    span = 1.0 / total_jobs

                    def clip_progress(
                        fraction: float,
                        message: str,
                        base_value=base,
                        span_value=span,
                        idx=index,
                        job=job_index,
                    ):
                        fraction = clamp(float(fraction), 0.0, 1.0)
                        overall = base_value + span_value * fraction
                        self.db.update_export(
                            record.id, progress=round(overall, 4), status="running"
                        )
                        if progress:
                            progress(
                                {
                                    "stage": "export",
                                    "progress": overall,
                                    "clip_index": idx,
                                    "clip_count": len(clips),
                                    "job_index": job,
                                    "job_count": total_jobs,
                                    "message": message,
                                    "file": str(files[-1]) if files else "",
                                }
                            )

                    path = self._export_one(
                        project,
                        clip,
                        bundle,
                        options,
                        preset,
                        output_dir,
                        index,
                        clip_progress,
                        cancel,
                        pause,
                        encoder_codec=encoder_codec,
                        variant_index=variant_index,
                        variant_count=variant_count,
                    )
                    files.append(path)
                    clip.preview_path = str(path)
                    self.db.update_clip(clip)
                    job_index += 1
                    self.db.update_export(
                        record.id,
                        progress=round(job_index / total_jobs, 4),
                        files=[str(p) for p in files],
                    )
            self.db.update_export(
                record.id,
                status="done",
                progress=1.0,
                files=[str(p) for p in files],
                finished_at=utc_now(),
            )
            if progress:
                progress(
                    {
                        "stage": "export_done",
                        "progress": 1.0,
                        "message": f"Экспортировано: {clip_count_text(len(files))}",
                        "file": str(files[-1]) if files else "",
                    }
                )
            return ExportResult(files=files, export_id=record.id, warnings=warnings)
        except (InterruptedError, KeyboardInterrupt):
            self.db.update_export(
                record.id,
                status="cancelled",
                error="Экспорт отменён пользователем",
                files=[str(p) for p in files],
                finished_at=utc_now(),
            )
            raise
        except Exception as exc:
            log.exception("Export failed")
            self.db.update_export(
                record.id,
                status="error",
                error=str(exc)[:1000],
                files=[str(p) for p in files],
                finished_at=utc_now(),
            )
            if isinstance(exc, ExportError):
                raise
            raise ExportError(
                "Не удалось экспортировать клип.",
                hint="Проверьте свободное место и попробуйте снова.",
                details=str(exc),
            ) from exc

    def render_preview(
        self,
        project: ProjectRecord,
        clip: ClipRecord,
        options: ExportOptions | None = None,
        *,
        progress: ProgressCallback | None = None,
        cancel: Event | None = None,
    ) -> Path:
        """Render a compact vertical preview for the player/editor."""
        bundle = self._load_bundle(project)
        options = options or ExportOptions(preset_id=project.preset_id)
        preview_dir = data_root() / "cache" / "previews" / project.id
        preview_dir.mkdir(parents=True, exist_ok=True)
        target = preview_dir / f"{clip.id}_preview.mp4"
        preview_options = ExportOptions(
            preset_id=options.preset_id,
            width=540,
            height=960,
            fps=min(30, options.fps),
            video_bitrate="3M",
            video_encoder="libx264",
            audio_bitrate="128k",
            crop_mode=clip.crop_mode or options.crop_mode,
            subtitles=options.subtitles,
            subtitle_style=options.subtitle_style,
            subtitle_position=options.subtitle_position,
            normalize_audio=options.normalize_audio,
            output_dir=str(preview_dir),
            filename_template=target.stem,
            make_thumbnail=False,
        )
        preset = get_preset(preview_options.preset_id)

        def _preview_progress(fraction: float, message: str):
            if progress:
                progress({"progress": fraction, "message": message, "stage": "preview"})

        result = self._export_one(
            project,
            clip,
            bundle,
            preview_options,
            preset,
            preview_dir,
            0,
            _preview_progress,
            cancel,
            Event(),
            exact_output=target,
            quiet=True,
        )
        clip.preview_path = str(result)
        self.db.update_clip(clip)
        return result

    # ------------------------------------------------------------------
    # Single clip rendering
    # ------------------------------------------------------------------
    def _export_one(
        self,
        project: ProjectRecord,
        clip: ClipRecord,
        bundle: AnalysisBundle,
        options: ExportOptions,
        preset,
        output_dir: Path,
        index: int,
        progress: Callable[[float, str], None] | None,
        cancel: Event | None,
        pause: Event | None,
        *,
        exact_output: Path | None = None,
        quiet: bool = False,
        encoder_codec: str = "libx264",
        variant_index: int = 0,
        variant_count: int = 1,
    ) -> Path:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            from ..errors import FFmpegNotFoundError

            raise FFmpegNotFoundError()
        source = Path(project.source_path)
        start = max(0.0, min(clip.start, max(0.0, bundle.media.duration - 0.5)))
        end = min(bundle.media.duration, max(start + 1.0, clip.end))
        duration = max(0.5, end - start)
        source_duration = duration
        media_has_audio = bool(bundle.media.has_audio)
        music_path = Path(options.music_path) if options.music_path else None
        music_available = bool(music_path and music_path.is_file())
        silent_for_music = music_available and not media_has_audio
        has_audio = media_has_audio or silent_for_music
        variant_count = max(1, int(variant_count or 1))
        variant_index = max(0, min(variant_count - 1, int(variant_index or 0)))
        cleanup_plan = plan_clip_cleanup(
            bundle.transcription,
            bundle.audio.events,
            start,
            end,
            cleanup_config_from_json(clip.cleanup_json),
        )
        keep_spans = (
            cleanup_plan.keep_spans
            if cleanup_plan is not None and cleanup_plan.has_cuts
            else []
        )
        filler_ranges = cleanup_plan.filler_ranges if keep_spans else []
        width = int(options.width)
        height = int(options.height)
        width += width % 2
        height += height % 2
        fps = max(15, min(60, int(options.fps or preset.fps)))
        temp = Path(tempfile.mkdtemp(prefix="drearcut_export_", dir=str(temp_dir())))
        output = exact_output or self._resolve_output_path(
            output_dir, project, clip, options, index, variant_index
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        if exact_output and output.exists():
            output.unlink(missing_ok=True)
        process: subprocess.Popen | None = None
        capture: cv2.VideoCapture | None = None
        cover_frame: np.ndarray | None = None
        try:
            self._check_cancel(cancel)
            self._wait(pause, cancel)
            if progress:
                progress(0.01, "Подготовка кадров клипа")
            work_source = source
            work_start = start
            work_end = end
            if keep_spans:
                if progress:
                    progress(0.02, "Удаление пауз и слов-паразитов")
                clip_video = temp / "cleanup_clip.mp4"
                self._extract_cleanup_clip(
                    ffmpeg,
                    source,
                    start,
                    duration,
                    keep_spans,
                    has_audio,
                    clip_video,
                    cancel,
                )
                duration = max(0.5, cleanup_plan.effective_duration)
                work_source = clip_video
                work_start = 0.0
                work_end = duration
            else:
                clip_video = temp / "source_clip.mp4"
                self._extract_clip(
                    ffmpeg, source, start, duration, clip_video, cancel
                )
            capture = cv2.VideoCapture(str(clip_video))
            if not capture.isOpened():
                raise ExportError("Не удалось открыть подготовленный фрагмент видео.")
            source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
            if source_width <= 1 or source_height <= 1:
                raise ExportError("Видеофрагмент не содержит корректного видеокадра.")

            if progress:
                progress(0.04, "Анализ композиции и лиц")
            crop_mode = clip.crop_mode if clip.crop_mode in ("auto", "center", "fit_blur", "blur") else options.crop_mode
            if options.crop_mode in ("fit_blur", "blur") and clip.crop_mode == "auto":
                crop_mode = "fit_blur"
            if clip.crop_mode in ("manual", "static"):
                crop_mode = "center"
            crop_samples: list[FrameSample] = []
            if crop_mode not in ("fit_blur", "blur") and options.crop_mode != "fit_blur":
                try:
                    crop_samples = self.vision.generate_crop_samples(
                        work_source,
                        work_start,
                        work_end,
                        sample_fps=3.0,
                        cancel=cancel,
                        object_tracking=bool(
                            get_settings().get("analysis.object_tracking", True)
                        ),
                    )
                except Exception:
                    log.debug("Crop sampling failed; using static centre", exc_info=True)
            plan = build_crop_plan(
                crop_samples,
                duration,
                source_width,
                source_height,
                width,
                height,
                mode="fit_blur" if crop_mode in ("fit_blur", "blur") else crop_mode,
                manual_center=clip.crop_center,
                zoom=clip.crop_zoom,
            )
            if plan.mode == "fit_blur":
                crop_mode = "fit_blur"
            else:
                crop_mode = plan.mode

            overlay_plan = self._overlay_plan(
                clip,
                options,
                width,
                height,
                duration,
                variant_index,
                variant_count,
            )
            overlay_file = build_overlay_ass(
                temp / "overlays.ass", overlay_plan, duration
            )
            logo = (
                load_logo(options.logo_path, int(width * 0.20))
                if options.logo_enabled and options.logo_path
                else None
            )
            streamer_region = None
            if options.streamer_layout:
                streamer_region = detect_facecam_region(crop_samples)
                if streamer_region is None:
                    log.warning(
                        "Streamer layout requested but no stable corner facecam was found"
                    )

            subtitle_file = None
            edited_cues = shift_cues(
                load_clip_cues(clip.subtitle_path), 0.0, source_duration
            )
            if keep_spans:
                edited_cues = remap_cues(edited_cues, keep_spans)
            cues_present = bool(
                options.subtitles
                and (edited_cues or bundle.transcription.segments)
            )
            if cues_present:
                if progress:
                    progress(0.06, "Создание субтитров")
                if edited_cues:
                    subtitle_file = self._make_cues_subtitles(
                        temp, edited_cues, options, crop_samples, duration
                    )
                else:
                    subtitle_file = self._make_subtitles(
                        temp,
                        bundle.transcription,
                        clip,
                        options,
                        crop_samples,
                        keep_spans=keep_spans,
                        skip_ranges=filler_ranges,
                        clip_duration=duration,
                    )
                if subtitle_file is None:
                    cues_present = False

            total_frames = max(1, int(math.ceil(duration * fps)))
            command = [
                str(ffmpeg),
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
                "-ss",
                f"{work_start:.3f}",
                "-t",
                f"{duration:.3f}",
                "-i",
                str(work_source),
            ]
            if silent_for_music:
                command += [
                    "-f",
                    "lavfi",
                    "-t",
                    f"{duration:.3f}",
                    "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=48000",
                ]
            command += ["-map", "0:v:0"]
            if has_audio:
                audio_map = "2:a:0" if silent_for_music else "1:a:0"
                command += ["-map", audio_map]
            filters = []
            if cues_present and subtitle_file:
                filters.append(f"ass={subtitle_file.name}")
            if overlay_file:
                filters.append(f"ass={overlay_file.name}")
            fade_out_start = max(0.01, duration - 0.10)
            filters.append(f"fade=t=in:st=0:d=0.06")
            filters.append(f"fade=t=out:st={fade_out_start:.3f}:d=0.10")
            command += ["-vf", ",".join(filters)]
            if has_audio:
                audio_filter = "aresample=async=1:first_pts=0"
                if options.normalize_audio and not silent_for_music:
                    audio_filter = "loudnorm=I=-14:LRA=11:TP=-1.5," + audio_filter
                command += ["-af", audio_filter, "-c:a", "aac", "-b:a", options.audio_bitrate, "-ar", "48000", "-ac", "2"]
            command += video_encoder_args(
                encoder_codec, video_bitrate=options.video_bitrate
            )
            command += [
                "-r",
                str(fps),
                "-t",
                f"{duration:.3f}",
                "-movflags",
                "+faststart",
                str(output),
            ]
            encoding_log = temp / "ffmpeg_encode.log"
            with encoding_log.open("w", encoding="utf-8", errors="replace") as err_handle:
                process = subprocess.Popen(
                    command,
                    cwd=str(temp),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=err_handle,
                    creationflags=_no_window_flags(),
                )
                assert process.stdin is not None
                frame_index = 0
                target_time = 0.0
                last_progress = 0.0
                last_frame = None
                source_frame_index = 0
                while True:
                    self._check_cancel(cancel)
                    self._wait(pause, cancel)
                    if frame_index >= total_frames:
                        break
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        if last_frame is None:
                            break
                        # Hold the final frame for the remaining few target ticks.
                        while frame_index < total_frames:
                            out = self._render_frame(
                                last_frame,
                                plan,
                                crop_mode,
                                width,
                                height,
                                time_seconds=duration,
                                logo=logo,
                                logo_position=options.logo_position,
                                logo_opacity=options.logo_opacity,
                                streamer_region=streamer_region,
                                streamer_accent=options.accent_color,
                            )
                            process.stdin.write(out.tobytes())
                            frame_index += 1
                        break
                    last_frame = frame
                    if cover_frame is None:
                        cover_frame = frame.copy()
                    source_time = source_frame_index / max(1.0, source_fps)
                    source_frame_index += 1
                    if source_time + 1.0 / max(1.0, source_fps) < target_time:
                        continue
                    out = self._render_frame(
                        last_frame,
                        plan,
                        crop_mode,
                        width,
                        height,
                        time_seconds=target_time,
                        logo=logo,
                        logo_position=options.logo_position,
                        logo_opacity=options.logo_opacity,
                        streamer_region=streamer_region,
                        streamer_accent=options.accent_color,
                    )
                    try:
                        process.stdin.write(out.tobytes())
                    except (BrokenPipeError, OSError) as exc:
                        break
                    frame_index += 1
                    target_time = frame_index / fps
                    now = time.monotonic()
                    if progress and (now - last_progress > 0.2 or frame_index >= total_frames):
                        fraction = 0.07 + 0.88 * frame_index / max(1, total_frames)
                        progress(min(0.955, fraction), "Рендеринг вертикального видео")
                        last_progress = now
                try:
                    process.stdin.close()
                except Exception:
                    pass
                returncode = process.wait(timeout=max(90, int(duration * 4)))
                process = None
            if returncode != 0:
                tail = _read_tail(encoding_log)
                raise ExportError(
                    "FFmpeg не смог закодировать клип.",
                    hint="Попробуйте отключить субтитры или выбрать другой пресет.",
                    details=tail,
                )
            if not output.is_file() or output.stat().st_size < 1024:
                raise ExportError("Файл экспорта не создан.")
            if progress:
                progress(0.98, "Проверка готового файла")
            self._verify_output(output)
            if music_available:
                if progress:
                    progress(0.985, "Сведение фоновой музыки")
                try:
                    replace_with_mixed(
                        output,
                        music_path,
                        volume=options.music_volume,
                        ducking=options.music_ducking,
                        audio_bitrate=options.audio_bitrate,
                    )
                except Exception as exc:
                    log.warning("Music mixing failed: %s", exc, exc_info=True)
                    raise ExportError(
                        "Не удалось добавить фоновую музыку.",
                        hint="Проверьте, что файл музыки не повреждён, или отключите музыку.",
                        details=str(exc),
                    ) from exc
                self._verify_output(output)
            if options.make_cover:
                try:
                    if cover_frame is not None:
                        self._write_cover(
                            output, cover_frame, clip, overlay_plan, options
                        )
                except Exception:
                    log.warning("Cover image generation failed", exc_info=True)
            if options.save_srt and (edited_cues or bundle.transcription.segments):
                self._write_srt_sidecar(
                    output,
                    bundle.transcription,
                    clip,
                    options,
                    crop_samples,
                    edited_cues=edited_cues,
                    keep_spans=keep_spans,
                    skip_ranges=filler_ranges,
                )
            if options.save_metadata:
                self._write_metadata_sidecar(output, clip)
            if not quiet:
                log.info(
                    "Exported clip '%s' (%.1fs) -> %s [%s, encoder=%s, subtitles=%s]",
                    clip.title,
                    duration,
                    output,
                    crop_mode,
                    encoder_codec,
                    cues_present,
                )
            if progress:
                progress(1.0, "Клип готов")
            return output
        except Exception:
            if process is not None:
                try:
                    process.kill()
                except Exception:
                    pass
            output.unlink(missing_ok=True)
            raise
        finally:
            if capture is not None:
                capture.release()
            if process is not None:
                try:
                    process.kill()
                except Exception:
                    pass
            shutil.rmtree(temp, ignore_errors=True)

    def _render_frame(
        self,
        frame: np.ndarray,
        plan: CropPlan,
        crop_mode: str,
        target_w: int,
        target_h: int,
        *,
        time_seconds: float,
        logo: np.ndarray | None = None,
        logo_position: str = "top_right",
        logo_opacity: float = 0.85,
        streamer_region=None,
        streamer_accent: str = "#8B5CF6",
    ) -> np.ndarray:
        if streamer_region is not None:
            result = streamer_frame(
                frame,
                streamer_region,
                target_w,
                target_h,
                accent=streamer_accent,
            )
            if logo is not None:
                overlay_logo(
                    result,
                    logo,
                    position=logo_position,
                    opacity=logo_opacity,
                )
            return result
        source_h, source_w = frame.shape[:2]
        if crop_mode == "fit_blur":
            background = _cover_resize(frame, target_w, target_h)
            background = cv2.GaussianBlur(background, (0, 0), sigmaX=28, sigmaY=28)
            background = cv2.convertScaleAbs(background, alpha=0.42, beta=0)
            x, y, fw, fh = fit_rect(source_w, source_h, target_w, target_h, "contain")
            foreground = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_LANCZOS4)
            canvas = background
            canvas[y : y + fh, x : x + fw] = foreground
            result = canvas
        else:
            crop_w, crop_h = plan.base_crop
            cx, cy = plan.centre_at(time_seconds)
            cw = max(2, min(source_w, int(round(crop_w))))
            ch = max(2, min(source_h, int(round(crop_h))))
            if cw > source_w:
                cw = source_w
            if ch > source_h:
                ch = source_h
            x0 = int(round(cx * source_w - cw / 2.0))
            y0 = int(round(cy * source_h - ch / 2.0))
            x0 = max(0, min(source_w - cw, x0))
            y0 = max(0, min(source_h - ch, y0))
            cropped = frame[y0 : y0 + ch, x0 : x0 + cw]
            if cropped.size == 0:
                cropped = frame
            result = cv2.resize(
                cropped, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4
            )
        if logo is not None:
            overlay_logo(
                result,
                logo,
                position=logo_position,
                opacity=logo_opacity,
            )
        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _extract_clip(
        self,
        ffmpeg: Path,
        source: Path,
        start: float,
        duration: float,
        target: Path,
        cancel: Event | None,
    ) -> None:
        self._check_cancel(cancel)
        command = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(source),
            "-t",
            f"{duration:.3f}",
            "-an",
            "-sn",
            "-dn",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            str(target),
        ]
        log_file = target.with_suffix(".log")
        with log_file.open("w", encoding="utf-8", errors="replace") as err:
            try:
                process = subprocess.run(
                    command,
                    stdout=subprocess.DEVNULL,
                    stderr=err,
                    timeout=max(60, int(duration * 2.5 + 40)),
                    creationflags=_no_window_flags(),
                )
            except subprocess.TimeoutExpired as exc:
                raise ExportError("Подготовка фрагмента заняла слишком много времени.") from exc
        if process.returncode != 0 or not target.is_file():
            raise ExportError(
                "Не удалось вырезать фрагмент из исходного видео.",
                details=_read_tail(log_file),
            )
        log_file.unlink(missing_ok=True)

    def _extract_cleanup_clip(
        self,
        ffmpeg: Path,
        source: Path,
        start: float,
        duration: float,
        keep_spans: Sequence[tuple[float, float]],
        has_audio: bool,
        target: Path,
        cancel: Event | None,
    ) -> None:
        """Build a tightened clip from the kept clip-relative ranges."""
        self._check_cancel(cancel)
        spans = [
            (max(0.0, float(s)), min(float(duration), float(e)))
            for s, e in keep_spans
            if float(e) - float(s) >= 0.05
        ]
        if not spans:
            raise ExportError("Не удалось подготовить диапазоны чистки клипа.")
        filters: list[str] = []
        for index, (span_start, span_end) in enumerate(spans):
            filters.append(
                f"[0:v]trim=start={span_start:.3f}:end={span_end:.3f},"
                f"setpts=PTS-STARTPTS[v{index}]"
            )
            if has_audio:
                filters.append(
                    f"[0:a]atrim=start={span_start:.3f}:end={span_end:.3f},"
                    f"asetpts=PTS-STARTPTS[a{index}]"
                )
        if has_audio:
            inputs = "".join(f"[v{i}][a{i}]" for i in range(len(spans)))
            filters.append(
                f"{inputs}concat=n={len(spans)}:v=1:a=1[v][a]"
            )
            maps = [
                "-map",
                "[v]",
                "-map",
                "[a]",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
        else:
            inputs = "".join(f"[v{i}]" for i in range(len(spans)))
            filters.append(f"{inputs}concat=n={len(spans)}:v=1:a=0[v]")
            maps = ["-map", "[v]"]
        command = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(source),
            "-filter_complex",
            ";".join(filters),
            *maps,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-sn",
            "-dn",
            "-movflags",
            "+faststart",
            str(target),
        ]
        log_file = target.with_suffix(".log")
        with log_file.open("w", encoding="utf-8", errors="replace") as err:
            try:
                process = subprocess.run(
                    command,
                    stdout=subprocess.DEVNULL,
                    stderr=err,
                    timeout=max(120, int(duration * 4.0 + 60)),
                    creationflags=_no_window_flags(),
                )
            except subprocess.TimeoutExpired as exc:
                raise ExportError(
                    "Чистка клипа заняла слишком много времени."
                ) from exc
        if process.returncode != 0 or not target.is_file():
            raise ExportError(
                "Не удалось удалить паузы из клипа.",
                hint="Отключите чистку клипа и повторите экспорт.",
                details=_read_tail(log_file),
            )
        log_file.unlink(missing_ok=True)

    @staticmethod
    def _overlay_plan(
        clip: ClipRecord,
        options: ExportOptions,
        width: int,
        height: int,
        duration: float,
        variant_index: int,
        variant_count: int,
    ) -> OverlayPlan:
        hook = ""
        if options.hook_enabled:
            hook = str(options.hook_text or "").strip()
            if not hook:
                variants = variant_hook_texts(clip, max(1, variant_count))
                hook = variants[min(variant_index, len(variants) - 1)]
            if not hook:
                hook = str(clip.title or "").strip()
        cta = (
            str(options.cta_text or "").strip()
            if options.cta_enabled
            else ""
        )
        return OverlayPlan(
            width=max(360, int(width)),
            height=max(640, int(height)),
            hook_text=hook,
            hook_duration=max(0.0, min(float(duration), float(options.hook_duration or 0))),
            cta_text=cta,
            cta_duration=max(0.0, min(float(duration), float(options.cta_duration or 0))),
            handle=str(options.brand_handle or "").strip(),
            accent=str(options.accent_color or "#8B5CF6"),
        )

    @staticmethod
    def _subtitle_render_options(options: ExportOptions):
        from .subtitles import SubtitleRenderOptions

        margin = 150 if options.subtitle_position != "top" else 130
        return SubtitleRenderOptions(
            width=max(360, options.width),
            height=max(640, options.height),
            style=options.subtitle_style,
            position=options.subtitle_position,
            margin_v=margin,
            karaoke=True,
            highlight_keywords=True,
            speaker_labels=bool(options.speaker_labels),
        )

    def _make_subtitles(
        self,
        temp: Path,
        transcription: TranscriptionResult,
        clip: ClipRecord,
        options: ExportOptions,
        crop_samples: Sequence[FrameSample],
        *,
        keep_spans: Sequence[tuple[float, float]] = (),
        skip_ranges: Sequence[tuple[float, float]] = (),
        clip_duration: float | None = None,
    ) -> Path | None:
        try:
            from .subtitles import build_cues, choose_position, render_ass

            subtitle_options = self._subtitle_render_options(options)
            cues = build_cues(
                transcription,
                clip.start,
                clip.end,
                subtitle_options,
                skip_ranges=skip_ranges,
            )
            if keep_spans:
                cues = remap_cues(cues, keep_spans)
            if not cues:
                return None
            duration = (
                float(clip_duration)
                if clip_duration is not None
                else max(0.5, clip.duration_from_bounds)
            )
            position = choose_position(
                cues,
                list(crop_samples),
                subtitle_options,
                0.0,
                duration,
            )
            target = temp / "subtitles.ass"
            render_ass(cues, target, subtitle_options, position=position)
            if not target.is_file() or target.stat().st_size < 50:
                return None
            return target
        except Exception as exc:
            log.warning("Subtitle generation failed: %s", exc, exc_info=True)
            raise ExportError(
                "Не удалось создать субтитры для клипа.",
                hint="Отключите субтитры для этого экспорта или проверьте транскрипт.",
                details=str(exc),
            ) from exc

    def _make_cues_subtitles(
        self,
        temp: Path,
        cues: Sequence,
        options: ExportOptions,
        crop_samples: Sequence[FrameSample],
        clip_duration: float,
    ) -> Path | None:
        """Render an edited clip-relative track with the current style."""
        try:
            from .subtitles import choose_position, render_ass

            subtitle_options = self._subtitle_render_options(options)
            position = choose_position(
                cues,
                list(crop_samples),
                subtitle_options,
                0.0,
                clip_duration,
            )
            target = temp / "subtitles.ass"
            render_ass(cues, target, subtitle_options, position=position)
            if not target.is_file() or target.stat().st_size < 50:
                return None
            return target
        except Exception as exc:
            log.warning("Edited subtitle rendering failed: %s", exc, exc_info=True)
            raise ExportError(
                "Не удалось подготовить отредактированные субтитры.",
                hint="Проверьте текст и время реплик в редакторе субтитров.",
                details=str(exc),
            ) from exc

    @staticmethod
    def _write_metadata_sidecar(video: Path, clip: ClipRecord) -> None:
        """Write title, description and hashtags next to the video."""
        try:
            title = (clip.title or "").strip() or "Без названия"
            summary = (clip.summary or "").strip()
            hashtags = clip_hashtags(clip)
            lines = [title]
            if summary:
                lines += ["", summary]
            if hashtags:
                lines += ["", " ".join(hashtags)]
            target = video.with_suffix(".txt")
            target.write_text("\n".join(lines) + "\n", encoding="utf-8")
            log.info("Saved metadata sidecar: %s", target)
        except Exception as exc:
            log.warning(
                "Could not save metadata sidecar: %s", exc, exc_info=True
            )

    @staticmethod
    def _write_srt_sidecar(
        video: Path,
        transcription: TranscriptionResult,
        clip: ClipRecord,
        options: ExportOptions,
        crop_samples: Sequence[FrameSample],
        edited_cues: Sequence | None = None,
        *,
        keep_spans: Sequence[tuple[float, float]] = (),
        skip_ranges: Sequence[tuple[float, float]] = (),
    ) -> None:
        """Write an SRT next to the video without failing the main export."""
        try:
            from .subtitles import build_cues, render_srt

            target = video.with_suffix(".srt")
            include_speakers = bool(options.speaker_labels)
            if edited_cues:
                render_srt(
                    edited_cues,
                    target,
                    include_speakers=include_speakers,
                )
            else:
                subtitle_options = ExportService._subtitle_render_options(options)
                cues = build_cues(
                    transcription,
                    clip.start,
                    clip.end,
                    subtitle_options,
                    skip_ranges=skip_ranges,
                )
                if keep_spans:
                    cues = remap_cues(cues, keep_spans)
                render_srt(cues, target, include_speakers=include_speakers)
            log.info("Saved SRT sidecar: %s", target)
        except Exception as exc:
            log.warning("Could not save SRT sidecar: %s", exc, exc_info=True)

    @staticmethod
    def _write_cover(
        video: Path,
        frame: np.ndarray,
        clip: ClipRecord,
        overlay_plan: OverlayPlan,
        options: ExportOptions,
    ) -> None:
        target = video.with_name(video.stem + "_cover.jpg")
        make_cover(
            frame,
            target,
            title=overlay_plan.hook_text or clip.title or "DrearCut AI",
            handle=options.brand_handle,
            accent=options.accent_color,
            logo_path=options.logo_path if options.logo_enabled else "",
            width=options.width,
            height=options.height,
        )
        log.info("Saved cover image: %s", target)

    def _load_bundle(self, project: ProjectRecord) -> AnalysisBundle:
        if not project.analysis_json:
            raise ProjectError("В проекте нет результатов анализа.")
        try:
            return AnalysisBundle.from_dict(json.loads(project.analysis_json))
        except Exception as exc:
            raise ProjectError("Сохранённый анализ проекта повреждён.") from exc

    def _resolve_output_path(
        self,
        output_dir: Path,
        project: ProjectRecord,
        clip: ClipRecord,
        options: ExportOptions,
        index: int,
        variant_index: int = 0,
    ) -> Path:
        template = options.filename_template or "{index:02d}_{title}"
        title = safe_filename(clip.title or "clip")
        try:
            base = template.format(
                index=index + 1,
                title=title,
                score=clip.total_score,
                duration=int(round(clip.duration)),
                project=safe_filename(project.display_name),
                variant=variant_index + 1,
            )
        except Exception:
            base = f"{index + 1:02d}_{title}"
        if variant_index > 0 and "{variant" not in template:
            base = f"{base}_v{variant_index + 1}"
        base = safe_filename(base, 90)
        if not base.lower().endswith(".mp4"):
            base += ".mp4"
        return unique_path(output_dir / base)

    def _verify_output(self, output: Path) -> None:
        try:
            capture = cv2.VideoCapture(str(output))
            opened = capture.isOpened()
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()
            if not opened or width < 100 or height < 100 or frames < 2:
                raise ExportError("Готовый файл не прошёл проверку.")
        except ExportError:
            raise
        except Exception as exc:
            raise ExportError("Не удалось проверить готовый файл.", details=str(exc)) from exc

    def _wait(self, pause: Event | None, cancel: Event | None) -> None:
        while pause is not None and pause.is_set():
            self._check_cancel(cancel)
            time.sleep(0.15)
        self._check_cancel(cancel)

    @staticmethod
    def _check_cancel(cancel: Event | None) -> None:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Экспорт отменён")


def _read_tail(path: Path, lines: int = 50) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return "".join(handle.readlines()[-lines:]).strip()
    except Exception:
        return ""


def _cover_resize(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = max(width / max(1, w), height / max(1, h))
    nw = max(2, int(round(w * scale)))
    nh = max(2, int(round(h * scale)))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    x0 = max(0, (nw - width) // 2)
    y0 = max(0, (nh - height) // 2)
    return resized[y0 : y0 + height, x0 : x0 + width]


def parse_bitrate(bitrate: str) -> int:
    match = re.match(r"(\d+(?:\.\d+)?)([MkK]?)", str(bitrate or "8M"))
    if not match:
        return 8_000_000
    value = float(match.group(1))
    unit = match.group(2).upper()
    return int(value * (1_000_000 if unit == "M" else 1_000 if unit == "K" else 1))
