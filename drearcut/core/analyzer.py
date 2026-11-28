"""End-to-end local video analysis pipeline.

Stages:
1. Validate/probe the video and extract a thumbnail.
2. Extract audio and detect acoustic events.
3. Transcribe speech with faster-whisper, including word timestamps.
4. Scan the entire video visually (scene cuts, motion, faces, saliency).
5. Build signal-aware candidate windows across the whole timeline.
6. Let Qwen3-VL inspect the most promising windows (frames + timestamped
   transcript) and refine boundaries/semantics.
7. Snap boundaries to sentences/scene cuts, de-duplicate, rank with the local
   preference profile, create thumbnails and persist.

All expensive stages are checkpointed, cancellable, pausable, and never use
pre-baked clips or random ratings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, Callable, Iterable, Sequence

from ..config import get_settings
from ..errors import (
    CancelledError,
    DrearCutError,
    MediaError,
    ModelNotInstalledError,
    ProjectError,
)
from ..paths import cache_dir, checkpoints_dir, temp_dir
from .audio_analysis import analyze_audio
from .database import Database
from .feedback import PreferenceProfile, build_profile, rank_candidates, rerank_records
from .llm_engine import LlamaEngine, get_engine
from .media import MediaService
from .model_manager import ModelManager, WHISPER_CATALOG
from .models import (
    AnalysisBundle,
    AudioEvent,
    AudioTimeline,
    CandidateMoment,
    ClipCandidate,
    ClipRecord,
    ClipRecord as ClipRecordType,
    MediaInfo,
    ProjectRecord,
    SceneBoundary,
    TranscriptSegment,
    TranscriptionResult,
    VisualTimeline,
    clamp,
    clip_count_text,
    format_duration,
    segment_text_for_range,
    utc_now,
)
from .presets import get_preset
from .transcription import TranscriptionService
from .vision import VisualAnalyzer, visual_salience

log = logging.getLogger(__name__)

ProgressEvent = dict[str, Any]
ProgressCallback = Callable[[ProgressEvent], None]


class AnalysisCancelled(DrearCutError):
    title = "Анализ отменён"
    user_message = "Анализ остановлен. Промежуточные результаты сохранены."


@dataclass
class AnalysisOptions:
    use_vlm: bool = True
    force: bool = False
    allow_signal_fallback: bool = False
    model_id: str = ""
    whisper_model: str = ""
    language: str = "auto"
    max_windows: int = 12
    min_clip_seconds: float = 10.0
    max_clip_seconds: float = 75.0
    preferred_seconds: float = 38.0


class AnalysisPipeline:
    """Runs the complete analysis for one project in a background thread."""

    STAGES = [
        ("probe", "Проверка видео"),
        ("audio", "Извлечение и анализ звука"),
        ("transcribe", "Распознавание речи"),
        ("visual", "Визуальный анализ"),
        ("candidates", "Поиск потенциальных моментов"),
        ("semantic", "Понимание контекста · Qwen3-VL"),
        ("finalize", "Финальный отбор и монтаж"),
    ]

    def __init__(
        self,
        db: Database,
        *,
        media: MediaService | None = None,
        models: ModelManager | None = None,
        vision: VisualAnalyzer | None = None,
        engine: LlamaEngine | None = None,
        progress: ProgressCallback | None = None,
    ):
        self.db = db
        self.media = media or MediaService()
        self.models = models or ModelManager()
        self.vision = vision or VisualAnalyzer(self.media)
        self.engine = engine
        self.progress_callback = progress
        self._cancel: Event | None = None
        self._pause: Event | None = None
        self._project_id = ""
        self._last_db_update = 0.0
        self._current_progress = 0.0
        self._current_stage = ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze(
        self,
        project_id: str,
        *,
        options: AnalysisOptions | None = None,
        cancel: Event | None = None,
        pause: Event | None = None,
    ) -> AnalysisBundle:
        settings = get_settings()
        options = options or self._options_from_settings(settings)
        self._cancel = cancel or Event()
        self._pause = pause or Event()
        self._project_id = project_id
        project = self.db.get_project(project_id)
        if not project:
            raise ProjectError("Проект не найден.")
        if project.media_missing:
            raise ProjectError(
                "Исходное видео не найдено. Возможно, файл перемещён или удалён.",
                hint="Найдите файл заново в карточке проекта.",
            )
        if options.force:
            self.db.clear_checkpoints(project_id)
        self._set_project_status("analyzing", 0.0, "Проверка видео")
        try:
            bundle = self._run(project, options, settings)
            return bundle
        except (AnalysisCancelled, CancelledError, InterruptedError) as exc:
            log.info("Analysis cancelled for %s", project_id)
            self._set_project_status("paused", self._current_progress, self._current_stage)
            if isinstance(exc, AnalysisCancelled):
                raise
            raise AnalysisCancelled() from exc
        except DrearCutError as exc:
            log.error("Analysis failed for %s: %s", project_id, exc, exc_info=True)
            self._set_project_status("error", self._current_progress, self._current_stage, exc.message)
            raise
        except Exception as exc:
            log.exception("Analysis failed unexpectedly for %s", project_id)
            self._set_project_status(
                "error",
                self._current_progress,
                self._current_stage,
                "Обработка видео не завершена.",
            )
            raise

    # ------------------------------------------------------------------
    # Pipeline
    # ------------------------------------------------------------------
    def _run(
        self,
        project: ProjectRecord,
        options: AnalysisOptions,
        settings,
    ) -> AnalysisBundle:
        source = Path(project.source_path)
        self._emit("probe", 0.005, "Проверка видеофайла")
        if not source.is_file():
            raise MediaError("Видеофайл не найден по сохранённому пути.")
        try:
            media_info = self.media.probe(source)
        except DrearCutError:
            raise
        except Exception as exc:
            raise MediaError("Видеофайл повреждён или имеет неподдерживаемый формат.") from exc
        signature = self._source_signature(source, media_info)
        self.db.update_project_fields(
            project.id,
            duration=media_info.duration,
            width=media_info.width,
            height=media_info.height,
            fps=media_info.fps,
            has_audio=media_info.has_audio,
            name=project.name or source.stem,
        )
        project = self.db.get_project(project.id) or project
        cache_key = self._cache_descriptor(project.id, signature, options, settings)
        self.db.save_checkpoint(project.id, "_meta", cache_key)

        thumbnail = self._make_project_thumbnail(project, media_info, source)
        if thumbnail:
            project.thumbnail_path = thumbnail
            self.db.update_project_fields(project.id, thumbnail_path=thumbnail)

        # Fail before hours of processing if required models/components are absent.
        if options.use_vlm:
            preferred = options.model_id or str(settings.get("analysis.vlm_model_id", "qwen3-vl-2b-q4"))
            if not self.models.is_installed(preferred):
                any_model = self.models.find_any_installed(preferred)
                if not any_model:
                    model = self.models.get_vlm(preferred)
                    raise ModelNotInstalledError(
                        f"Модель {model.name} не установлена.",
                        hint=(
                            f"Скачайте её в «Настройки → AI и модели» "
                            f"({model.approximate_size / (1024 ** 3):.1f} ГБ)."
                        ),
                    )
                preferred = any_model[0]
            options.model_id = preferred
        if media_info.has_audio:
            whisper_name = options.whisper_model or str(settings.get("analysis.whisper_model", "small"))
            if not self.models.whisper_installed(whisper_name):
                info = WHISPER_CATALOG.get(whisper_name, {})
                raise ModelNotInstalledError(
                    f"Модель {info.get('name', 'Whisper')} не установлена.",
                    hint="Скачайте её в «Настройки → AI и модели».",
                )
            options.whisper_model = whisper_name

        # ---- audio -----------------------------------------------------
        self._gate("audio", 0.04, "Извлечение аудиодорожки")
        audio_path: Path | None = None
        audio_timeline = AudioTimeline(notes=["Видео без аудиодорожки — звуковой анализ пропущен."])
        if media_info.has_audio:
            audio_path = checkpoints_dir() / project.id / "analysis_audio.wav"
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            if not audio_path.is_file() or audio_path.stat().st_size < 1000:
                try:
                    self.media.extract_audio(source, audio_path)
                except Exception as exc:
                    raise MediaError("Не удалось извлечь аудиодорожку из видео.") from exc
            audio_checkpoint = self._load_checkpoint("audio", cache_key)
            if audio_checkpoint:
                audio_timeline = AudioTimeline.from_dict(audio_checkpoint)
                self._emit("audio", 0.10, "Звук уже проанализирован", persist=False)
            else:
                self._gate("audio", 0.05, "Анализ громкости и звуковых событий")
                audio_timeline = analyze_audio(
                    audio_path,
                    duration=media_info.duration,
                    progress=lambda fraction, message="": self._emit(
                        "audio",
                        0.04 + 0.06 * float(fraction),
                        "Анализ звука",
                        persist=False,
                    ),
                    cancel=self._cancel,
                )
                self._save_checkpoint("audio", cache_key, audio_timeline.to_dict())

        # ---- transcription --------------------------------------------
        transcript = TranscriptionResult(duration=media_info.duration)
        if media_info.has_audio and audio_path:
            self._gate("transcribe", 0.10, "Загрузка распознавания речи")
            transcript_checkpoint = self._load_checkpoint("transcribe", cache_key)
            if transcript_checkpoint:
                transcript = TranscriptionResult.from_dict(transcript_checkpoint)
                self._emit("transcribe", 0.38, "Транскрипт восстановлен из кэша", persist=False)
            else:
                service = TranscriptionService(self.models)
                last_emit = 0.0

                def transcribe_progress(fraction: float, message: str) -> None:
                    nonlocal last_emit
                    now = time.monotonic()
                    if now - last_emit > 0.25 or fraction >= 1.0:
                        self._emit(
                            "transcribe",
                            0.10 + 0.28 * max(0.0, min(1.0, fraction)),
                            message,
                            persist=False,
                        )
                        last_emit = now

                transcript = service.transcribe(
                    audio_path,
                    duration=media_info.duration,
                    model_name=options.whisper_model,
                    language=options.language,
                    progress=transcribe_progress,
                    cancel=self._cancel,
                )
                self._save_checkpoint("transcribe", cache_key, transcript.to_dict())
            if (
                audio_path
                and transcript.segments
                and settings.get("analysis.diarization", True)
                and not any(segment.speaker for segment in transcript.segments)
            ):
                self._emit(
                    "transcribe",
                    0.38,
                    "Определение спикеров",
                    persist=False,
                )
                try:
                    from .diarization import diarize_transcription

                    transcript = diarize_transcription(audio_path, transcript)
                    self._save_checkpoint(
                        "transcribe", cache_key, transcript.to_dict()
                    )
                except Exception:
                    log.warning("Speaker diarization failed", exc_info=True)
        self._gate("transcribe", 0.38, "Речь обработана")

        # ---- vision ----------------------------------------------------
        self._gate("visual", 0.40, "Визуальный анализ всего видео")
        visual_checkpoint = self._load_checkpoint("visual", cache_key)
        if visual_checkpoint:
            visual = VisualTimeline.from_dict(visual_checkpoint)
            self._emit("visual", 0.66, "Визуальные данные восстановлены из кэша", persist=False)
        else:
            visual = self.vision.analyze(
                source,
                duration=media_info.duration,
                sample_fps=float(settings.get("analysis.video_sample_fps", 2.0)),
                progress=lambda fraction, message="": self._emit(
                    "visual",
                    0.40 + 0.26 * max(0.0, min(1.0, fraction)),
                    message or "Визуальный анализ",
                    persist=False,
                ),
                cancel=self._cancel,
            )
            self._save_checkpoint("visual", cache_key, visual.to_dict())

        bundle = AnalysisBundle(
            media=media_info,
            transcription=transcript,
            audio=audio_timeline,
            visual=visual,
        )

        # ---- candidate windows ----------------------------------------
        self._gate("candidates", 0.68, "Поиск моментов по всему видео")
        candidates = build_candidate_windows(bundle, options, settings)
        bundle.candidates = candidates
        if not candidates:
            bundle.warnings.append(
                "Не найдено достаточно выразительных моментов. Попробуйте увеличить чувствительность или выбрать другую модель."
            )
        self._save_checkpoint("candidates", cache_key, [candidate.to_dict() for candidate in candidates])
        self._emit("candidates", 0.71, f"Найдено {len(candidates)} окон-кандидатов", persist=False)

        # ---- semantic analysis ----------------------------------------
        preferences: PreferenceProfile = build_profile(self.db.list_feedback())
        clips: list[ClipCandidate] = []
        semantic_errors: list[str] = []
        if candidates and options.use_vlm:
            engine = self.engine or get_engine()
            self._gate(
                "semantic",
                0.73,
                "Запуск локальной модели Qwen3-VL (первый запуск может занять время)",
            )
            engine.ensure_started(options.model_id)
            self._save_checkpoint(
                "engine",
                cache_key,
                {"model_id": options.model_id, "runtime": engine.status()},
            )
            frame_dir = cache_dir("keyframes", project.id)
            frame_dir.mkdir(parents=True, exist_ok=True)
            windows = candidates[: max(1, int(options.max_windows))]
            loop_start = 0.73
            loop_span = 0.23
            partial_key = "semantic_partial"
            partial = self._load_checkpoint(partial_key, cache_key) or {}
            partial_results: list[dict[str, Any]] = list(partial.get("results", []))
            processed_indices = set(int(i) for i in partial.get("processed", []))
            # Restore already-paid-for semantic decisions after interruption.
            for result in partial_results:
                clip_data = result.get("clip")
                if isinstance(clip_data, dict):
                    try:
                        restored = ClipCandidate.from_dict(clip_data)
                        restored.source = "qwen3-vl"
                        restored.model = options.model_id
                        clips.append(restored)
                    except Exception:
                        log.debug("Could not restore partial clip", exc_info=True)
            for idx, window in enumerate(windows):
                self._gate(
                    "semantic",
                    loop_start + loop_span * idx / max(1, len(windows)),
                    f"Qwen3-VL: окно {idx + 1}/{len(windows)}",
                )
                if idx in processed_indices:
                    continue
                try:
                    frames = self._select_window_frames(window, source, frame_dir)
                    refined = self._analyze_window_with_vlm(
                        engine, bundle, options, window, frames, idx
                    )
                    if refined:
                        refined.source = "qwen3-vl"
                        refined.model = options.model_id
                        refined.normalise_scores()
                        clips.append(refined)
                    partial_results.append(
                        {
                            "window_index": idx,
                            "window": window.to_dict(),
                            "clip": refined.to_dict() if refined else None,
                        }
                    )
                    processed_indices.add(idx)
                except (AnalysisCancelled, CancelledError, InterruptedError):
                    raise
                except Exception as exc:
                    log.warning("VLM window %s failed: %s", idx, exc, exc_info=True)
                    semantic_errors.append(str(exc)[:400])
                    processed_indices.add(idx)
                    partial_results.append(
                        {
                            "window_index": idx,
                            "window": window.to_dict(),
                            "clip": None,
                            "error": str(exc)[:400],
                        }
                    )
                self._save_checkpoint(
                    partial_key,
                    cache_key,
                    {"results": partial_results, "processed": sorted(processed_indices)},
                )
                self._emit(
                    "semantic",
                    loop_start + loop_span * (idx + 1) / max(1, len(windows)),
                    f"Qwen3-VL проверила {idx + 1} из {len(windows)} окон",
                    persist=False,
                )
            if semantic_errors:
                bundle.warnings.append(
                    "Часть окон не удалось проверить визуальной моделью: "
                    + semantic_errors[0]
                )
            if not clips and semantic_errors:
                raise DrearCutError(
                    "Не удалось получить семантический результат от Qwen3-VL.",
                    hint="Проверьте AI-движок и повторите анализ. Уже обработанные этапы сохранены.",
                    details="\n".join(semantic_errors[:3]),
                )

        # ---- signal-only clips (explicit mode or configured fallback) ---
        if not clips and candidates and (
            not options.use_vlm or options.allow_signal_fallback
        ):
            clips = self._clips_from_signal(candidates, bundle, options)
            bundle.warnings.append(
                "Использован быстрый режим без семантической проверки: оценки основаны на речи, звуке и картинке."
            )
        elif not clips and candidates and options.use_vlm:
            bundle.warnings.append(
                "Qwen3-VL не подтвердила ни одного фрагмента как достаточно сильного. Результат не подменялся сигнальными клипами."
            )

        # ---- finalise ------------------------------------------------
        self._gate("finalize", 0.96, "Уточнение границ и удаление дублей")
        clips = self._finalise_clips(clips, bundle, options)
        clips = rank_candidates(clips, None)[: max(1, options.max_windows)]
        records: list[ClipRecord] = []
        for idx, candidate in enumerate(clips):
            record = self.db.build_clip_record(project.id, candidate, ordinal=idx)
            record.thumbnail_path = self._make_clip_thumbnail(
                project.id, source, candidate, idx
            )
            record.transcript = candidate.transcript or segment_text_for_range(
                transcript.segments, candidate.start, candidate.end
            )
            records.append(record)
        # Apply the transparent local preference correction exactly once and
        # keep bundle.clips in the same order as the persisted records.
        records = rerank_records(records, preferences)
        clips = [self._candidate_from_record(record) for record in records]
        bundle.clips = clips
        bundle.engine_mode = "qwen3-vl" if options.use_vlm and clips else "signal"
        bundle.model = options.model_id if options.use_vlm else ""
        self.db.save_analysis(project.id, bundle, records, status="ready")
        self._emit("done", 1.0, f"Готово · {clip_count_text(len(records))}", persist=False)
        log.info(
            "Analysis complete for %s: %d clips (engine=%s, warnings=%d)",
            project.id,
            len(records),
            bundle.engine_mode,
            len(bundle.warnings),
        )
        return bundle

    # ------------------------------------------------------------------
    # Candidate creation
    # ------------------------------------------------------------------
    def _clips_from_signal(
        self,
        candidates: Sequence[CandidateMoment],
        bundle: AnalysisBundle,
        options: AnalysisOptions,
    ) -> list[ClipCandidate]:
        preset = get_preset(str(get_settings().get("export.preset_id", "tiktok")))
        clips: list[ClipCandidate] = []
        for moment in candidates:
            transcript = segment_text_for_range(
                bundle.transcription.segments, moment.start, moment.end
            )
            title = _signal_title(transcript, moment.reason)
            duration = max(0.1, moment.end - moment.start)
            emotion = clamp(moment.score * 8.2, 0.0, 10.0)
            surprise = clamp(_motion_score(bundle.visual, moment.start, moment.end) * 8.5, 0, 10)
            interest = clamp(3.5 + moment.score * 5.5, 0, 10)
            context_score = clamp(
                _context_score(bundle.transcription.segments, moment.start, moment.end), 0, 10
            )
            clip = ClipCandidate(
                start=moment.start,
                end=moment.end,
                title=title,
                summary=(transcript[:260] if transcript else "Фрагмент с высокой аудиовизуальной активностью."),
                explanation=(
                    "Фрагмент выбран по реальной динамике речи, звука и визуальной активности. "
                    "Семантическая модель не применялась, поэтому оценивайте такой клип как черновой."
                ),
                category=_guess_category(transcript),
                tags=[moment.reason] if moment.reason else [],
                emotion=emotion,
                surprise=surprise,
                interest=interest,
                context_score=context_score,
                transcript=transcript,
                source="signal",
                warnings=["Быстрый режим без Qwen3-VL"],
            )
            clip.normalise_scores()
            clips.append(clip)
        return clips

    def _finalise_clips(
        self,
        clips: Sequence[ClipCandidate],
        bundle: AnalysisBundle,
        options: AnalysisOptions,
    ) -> list[ClipCandidate]:
        duration = bundle.media.duration
        cleaned: list[ClipCandidate] = []
        for clip in clips:
            start = clamp(float(clip.start), 0.0, max(0.0, duration - 1.0))
            end = clamp(float(clip.end), start + 1.0, duration)
            if end - start < 3.0:
                continue
            if end - start > options.max_clip_seconds:
                end = start + options.max_clip_seconds
            if end - start < options.min_clip_seconds:
                end = min(duration, start + options.min_clip_seconds)
            start, end = _snap_to_context(
                start,
                end,
                bundle.transcription.segments,
                bundle.visual.scenes,
                bundle.audio.events,
                duration,
                options.min_clip_seconds,
                options.max_clip_seconds,
            )
            clip.start = round(max(0.0, start), 3)
            clip.end = round(min(duration, end), 3)
            clip.transcript = segment_text_for_range(
                bundle.transcription.segments, clip.start, clip.end
            )
            if not clip.title.strip():
                clip.title = _signal_title(clip.transcript, clip.category)
            if not clip.summary:
                clip.summary = clip.transcript[:220] or "Выразительный фрагмент видео."
            if not clip.explanation:
                clip.explanation = (
                    "Фрагмент выбран по совокупности речи, реакции и визуальной активности."
                )
            clip.normalise_scores()
            cleaned.append(clip)
        cleaned.sort(key=lambda c: (c.total_score, c.interest, -c.start), reverse=True)
        selected: list[ClipCandidate] = []
        for candidate in cleaned:
            duplicate = False
            for existing in selected:
                overlap = _overlap_ratio(
                    candidate.start, candidate.end, existing.start, existing.end
                )
                if overlap >= 0.43 or (
                    abs(candidate.start - existing.start) < 4.0
                    and overlap >= 0.25
                ):
                    duplicate = True
                    break
            if not duplicate:
                selected.append(candidate)
        return selected

    # ------------------------------------------------------------------
    # VLM prompt
    # ------------------------------------------------------------------
    def _analyze_window_with_vlm(
        self,
        engine: LlamaEngine,
        bundle: AnalysisBundle,
        options: AnalysisOptions,
        window: CandidateMoment,
        frames: Sequence[Path],
        index: int,
    ) -> ClipCandidate | None:
        duration = bundle.media.duration
        context_start = max(0.0, window.start - 28.0)
        context_end = min(duration, window.end + 22.0)
        context_lines = _transcript_brief(
            bundle.transcription.segments, context_start, context_end, limit_chars=5200
        )
        audio_brief = _audio_brief(bundle.audio.events, window.start - 8, window.end + 8)
        visual_brief = _visual_brief(bundle.visual, window.start, window.end)
        target_min = max(5.0, options.min_clip_seconds)
        target_max = max(target_min, min(options.max_clip_seconds, 90.0))
        frame_times = [
            round(_frame_time_for(window, frame, idx, len(frames)), 2)
            for idx, frame in enumerate(frames)
        ]
        system = (
            "Ты — старший режиссёр коротких видео и монтажёр вирусного контента. "
            "Ты анализируешь реальные кадры и расшифровку речи. Не выдумывай события, "
            "которых нет в данных. Твоя задача — найти один самостоятельный, понятный "
            "и завершённый фрагмент, который можно смотреть без остального видео. "
            "Отвечай ТОЛЬКО валидным JSON без markdown."
        )
        user = f"""Проанализируй окно длинного видео и прими решение.

Видео: {bundle.media.duration:.1f} с, {bundle.media.width}×{bundle.media.height}.
Окно-кандидат по сигналам: {window.start:.2f}–{window.end:.2f} с.
Почему окно привлекло внимание: {window.reason or 'аудиовизуальная активность'}.
Платформа: TikTok/Reels/Shorts. Целевая длина: {target_min:.0f}–{target_max:.0f} секунд.

Расшифровка речи (абсолютные таймкоды в секундах):
{context_lines or '(речь отсутствует)'}

Звуковые события рядом:
{audio_brief or '(нет выраженных событий)'}

Визуальная активность:
{visual_brief or '(нет данных)'}

Кадры приложены: {', '.join(f't={t:.1f} с' for t in frame_times) if frames else 'нет'}.

Найди лучший момент. Границы start/end должны быть АБСОЛЮТНЫМИ секундами исходного видео, а не смещением внутри окна. 
Начало должно включать необходимый контекст, конец — завершать мысль, шутку, реакцию или действие. Не обрывай фразу посередине. 
Если в окне нет цельного интересного момента, верни {{"keep": false}}.
Не обещай вирусность. Оценивай относительную привлекательность.

Верни JSON:
{{
  "keep": true,
  "start": {max(0.0, window.start - 6.0):.2f},
  "end": {min(duration, window.end):.2f},
  "title": "короткое название до 48 символов на языке речи",
  "summary": "что происходит, 1–2 факта",
  "explanation": "почему клип интересен и какой контекст в него включён",
  "category": "funny|surprise|reaction|dialogue|gameplay|emotional|other",
  "tags": ["2-5 коротких тегов"],
  "emotion": 0.0,
  "surprise": 0.0,
  "interest": 0.0,
  "context": 0.0
}}
Оценки от 0 до 10. Отвечай только JSON."""
        message = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        raw = engine.chat(
            message,
            images=frames[:3],
            max_tokens=900,
            temperature=0.15,
            timeout=600,
        )
        try:
            payload = engine_json_loads(raw)
        except Exception:
            # One cheaper retry without images, asking to repair JSON only.
            repair = engine.chat(
                [
                    {"role": "system", "content": "Исправь ответ в валидный JSON. Не добавляй текст."},
                    {
                        "role": "user",
                        "content": "Верни тот же результат как валидный JSON. Исходный ответ:\n" + raw[:4000],
                    },
                ],
                max_tokens=900,
                temperature=0.0,
                timeout=300,
            )
            payload = engine_json_loads(repair)
        if isinstance(payload, list):
            payload = payload[0] if payload else {}
        if not isinstance(payload, dict) or payload.get("keep") is False:
            return None
        clip_payload = payload.get("clip") if isinstance(payload.get("clip"), dict) else payload
        if isinstance(payload.get("clips"), list) and payload["clips"]:
            clip_payload = payload["clips"][0]
        start = _safe_float(clip_payload.get("start"), window.start)
        end = _safe_float(clip_payload.get("end"), window.end)
        # Reject wild hallucinated boundaries, then clamp to a safe surrounding area.
        if start < 0 or end <= start or start > duration:
            return None
        allowed_start = max(0.0, window.start - 10.0)
        allowed_end = min(duration, window.end + 10.0)
        start = clamp(start, allowed_start, allowed_end - 1.0)
        end = clamp(end, start + 2.0, allowed_end)
        if end - start < max(5.0, options.min_clip_seconds * 0.55):
            end = min(allowed_end, start + options.min_clip_seconds)
        scores = {}
        for name in ("emotion", "surprise", "interest", "context"):
            value = _safe_float(clip_payload.get(name), -1.0)
            if value < 0:
                scores[name] = None
            elif value <= 1.0:
                scores[name] = clamp(value * 10.0, 0.0, 10.0)
            else:
                scores[name] = clamp(value, 0.0, 10.0)
        signal_score = clamp(window.score * 10.0, 0.0, 10.0)
        clip = ClipCandidate(
            start=start,
            end=end,
            title=str(clip_payload.get("title") or "").strip()[:90],
            summary=str(clip_payload.get("summary") or "").strip()[:500],
            explanation=str(clip_payload.get("explanation") or "").strip()[:900],
            category=_normalise_category(str(clip_payload.get("category") or "")),
            tags=[str(t)[:40] for t in (clip_payload.get("tags") or [])][:6],
            emotion=clamp(scores["emotion"] if scores["emotion"] is not None else signal_score * 0.75, 0, 10),
            surprise=clamp(scores["surprise"] if scores["surprise"] is not None else signal_score * 0.65, 0, 10),
            interest=clamp(scores["interest"] if scores["interest"] is not None else signal_score, 0, 10),
            context_score=clamp(scores["context"] if scores["context"] is not None else 6.0, 0, 10),
            transcript=segment_text_for_range(
                bundle.transcription.segments, start, end
            ),
            source="qwen3-vl",
            model=options.model_id,
        )
        if not clip.summary:
            clip.summary = clip.transcript[:220] or "Интересный фрагмент видео."
        if not clip.explanation:
            clip.explanation = (
                "Qwen3-VL выбрала фрагмент по содержанию речи и кадрам: "
                + (clip.summary or "выразительный момент.")
            )
        clip.normalise_scores()
        return clip

    def _select_window_frames(
        self, window: CandidateMoment, source: Path, frame_dir: Path
    ) -> list[Path]:
        duration = max(0.5, window.end - window.start)
        if window.frame_times:
            times = [
                clamp(t, window.start, window.end)
                for t in window.frame_times[:3]
            ]
        else:
            times = [
                window.start + duration * 0.18,
                window.start + duration * 0.55,
                window.end - duration * 0.12,
            ]
        # Unique timestamps, at least 0.6 s apart.
        unique: list[float] = []
        for t in times:
            if not any(abs(t - existing) < 0.6 for existing in unique):
                unique.append(t)
        frames: list[Path] = []
        for idx, at in enumerate(unique):
            destination = frame_dir / f"window_{int(window.start*1000):09d}_{idx}.jpg"
            try:
                self.media.extract_frame(source, at, destination, width=720)
                if destination.is_file():
                    frames.append(destination)
            except Exception:
                log.warning("Could not extract VLM frame at %.1fs", at, exc_info=True)
        if not frames:
            # Fallback to OpenCV extraction can still provide first-frame detail.
            frames = self.vision.extract_keyframes(
                source, unique, frame_dir, width=720, cancel=self._cancel
            )
        return frames

    # ------------------------------------------------------------------
    # Checkpoints / progress
    # ------------------------------------------------------------------
    def _options_from_settings(self, settings) -> AnalysisOptions:
        return AnalysisOptions(
            use_vlm=bool(settings.get("analysis.analyze_with_vlm", True)),
            allow_signal_fallback=bool(settings.get("analysis.allow_signal_fallback", False)),
            model_id=str(settings.get("analysis.vlm_model_id", "qwen3-vl-2b-q4")),
            whisper_model=str(settings.get("analysis.whisper_model", "small")),
            language=str(settings.get("analysis.language", "auto")),
            max_windows=int(settings.get("analysis.max_candidates", 10)),
            min_clip_seconds=float(settings.get("analysis.min_clip_seconds", 10)),
            max_clip_seconds=float(settings.get("analysis.max_clip_seconds", 75)),
            preferred_seconds=float(settings.get("analysis.preferred_clip_seconds", 38)),
        )

    def _make_project_thumbnail(
        self, project: ProjectRecord, media: MediaInfo, source: Path
    ) -> str:
        if project.thumbnail_path and Path(project.thumbnail_path).is_file():
            return project.thumbnail_path
        target = cache_dir("thumbnails") / f"{project.id}.jpg"
        at = min(max(1.0, media.duration * 0.08), max(1.0, media.duration - 1.0))
        try:
            self.media.extract_frame(source, at, target, width=640)
            return str(target) if target.is_file() else ""
        except Exception:
            log.debug("Project thumbnail extraction failed", exc_info=True)
            return ""

    @staticmethod
    def _candidate_from_record(record: ClipRecord) -> ClipCandidate:
        return ClipCandidate(
            start=record.start,
            end=record.end,
            title=record.title,
            summary=record.summary,
            explanation=record.explanation,
            category=record.category,
            tags=list(record.tags),
            emotion=record.emotion,
            surprise=record.surprise,
            interest=record.interest,
            context_score=record.context_score,
            virality_relative=record.total_score,
            total_score=record.total_score,
            transcript=record.transcript,
            source="qwen3-vl" if record.analysis_model else "signal",
            model=record.analysis_model,
        )

    def _make_clip_thumbnail(
        self, project_id: str, source: Path, clip: ClipCandidate, index: int
    ) -> str:
        target = cache_dir("thumbnails", project_id) / f"clip_{index:02d}.jpg"
        at = max(clip.start, clip.start + (clip.end - clip.start) * 0.45)
        try:
            self.media.extract_frame(source, at, target, width=640)
            return str(target) if target.is_file() else ""
        except Exception:
            log.debug("Clip thumbnail extraction failed", exc_info=True)
            return ""

    def _gate(self, stage: str, progress: float, message: str) -> None:
        self._check_cancelled()
        while self._pause is not None and self._pause.is_set():
            self._check_cancelled()
            time.sleep(0.15)
        self._emit(stage, progress, message)

    def _check_cancelled(self) -> None:
        if self._cancel is not None and self._cancel.is_set():
            raise AnalysisCancelled()

    def _emit(
        self, stage: str, progress: float, message: str, persist: bool = True
    ) -> None:
        progress = clamp(progress, 0.0, 1.0)
        self._current_progress = progress
        self._current_stage = message
        if self.progress_callback:
            try:
                self.progress_callback(
                    {
                        "stage": stage,
                        "progress": progress,
                        "message": message,
                        "elapsed": 0.0,
                    }
                )
            except Exception:
                log.debug("Progress callback failed", exc_info=True)
        now = time.monotonic()
        if persist and (now - self._last_db_update > 0.8 or progress >= 1.0):
            self._last_db_update = now
            self._set_project_status("analyzing", progress, message, persist=True)

    def _set_project_status(
        self,
        status: str,
        progress: float,
        message: str,
        error: str = "",
        persist: bool = True,
    ) -> None:
        if not self._project_id:
            return
        try:
            self.db.update_project_fields(
                self._project_id,
                status=status,
                progress=round(progress, 4),
                stage=message,
                error=error,
            )
        except Exception:
            log.debug("Could not persist project status", exc_info=True)

    def _source_signature(self, path: Path, media: MediaInfo) -> str:
        try:
            stat = path.stat()
            raw = f"{path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}|{media.duration:.3f}|{media.width}x{media.height}"
        except OSError:
            raw = f"{path}|{media.duration:.3f}"
        return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:20]

    def _cache_descriptor(
        self, project_id: str, signature: str, options: AnalysisOptions, settings
    ) -> dict[str, Any]:
        payload = {
            "version": 3,
            "signature": signature,
            "project_id": project_id,
            "whisper_model": options.whisper_model,
            "language": options.language,
            "video_sample_fps": settings.get("analysis.video_sample_fps", 2.0),
            "vlm_model": options.model_id,
        }
        return payload

    def _stage_signature(self, cache_key: dict[str, Any], stage: str) -> str:
        relevant = {
            "signature": cache_key.get("signature"),
            "version": cache_key.get("version"),
        }
        if stage == "transcribe":
            relevant["whisper_model"] = cache_key.get("whisper_model")
            relevant["language"] = cache_key.get("language")
        elif stage in ("visual",):
            relevant["video_sample_fps"] = cache_key.get("video_sample_fps")
        elif stage in ("semantic", "semantic_partial", "engine"):
            relevant["vlm_model"] = cache_key.get("vlm_model")
        return hashlib.sha256(
            json.dumps(relevant, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

    def _load_checkpoint(self, stage: str, cache_key: dict[str, Any]) -> Any | None:
        payload = self.db.load_checkpoint(self._project_id, stage)
        if not payload or not isinstance(payload, dict):
            return None
        expected = self._stage_signature(cache_key, stage)
        if stage == "_meta":
            return payload
        if payload.get("_signature") != expected:
            return None
        if stage in ("audio", "transcribe", "visual", "engine"):
            return payload.get("data")
        if stage == "candidates":
            return payload.get("data")
        if stage == "semantic_partial":
            return payload.get("data")
        return payload.get("data")

    def _save_checkpoint(self, stage: str, cache_key: dict[str, Any], data: Any) -> None:
        payload = {"_signature": self._stage_signature(cache_key, stage), "data": data}
        try:
            self.db.save_checkpoint(self._project_id, stage, payload)
        except Exception:
            log.warning("Could not save checkpoint %s", stage, exc_info=True)


# ---------------------------------------------------------------------------
# Candidate window builder
# ---------------------------------------------------------------------------

_CUE_WORDS = {
    # Russian
    "блин",
    "вау",
    "ого",
    "ничего себе",
    "что",
    "как",
    "зачем",
    "почему",
    "смотри",
    "смотрите",
    "стоп",
    "погоди",
    "серьёзно",
    "серьезно",
    "не может быть",
    "жесть",
    "кошмар",
    "смешно",
    "лол",
    "хаха",
    "ахах",
    "ору",
    "сдох",
    "победа",
    "проиграл",
    "провал",
    "финиш",
    "наконец",
    "вот это",
    "да ладно",
    "реально",
    "больно",
    "страшно",
    "безумно",
    "гениально",
    "тупо",
    "сломал",
    "умер",
    "предал",
    # English
    "wow",
    "omg",
    "what",
    "wait",
    "no way",
    "holy",
    "damn",
    "shit",
    "wtf",
    "bro",
    "seriously",
    "look",
    "stop",
    "haha",
    "lol",
    "funny",
    "insane",
    "crazy",
    "clutch",
    "fail",
    "win",
    "lost",
    "died",
    "yesss",
    "finally",
    "unbelievable",
    "noooo",
    "why",
    "how",
}

_EMOTION_HINTS = {
    "смеш": "funny",
    "шутк": "funny",
    "хаха": "funny",
    "laugh": "funny",
    "funny": "funny",
    "joke": "funny",
    "wow": "surprise",
    "ого": "surprise",
    "не может быть": "surprise",
    "surprise": "surprise",
    "shock": "surprise",
    "реакц": "reaction",
    "reaction": "reaction",
    "побед": "gameplay",
    "game": "gameplay",
    "финиш": "gameplay",
    "казалось": "emotional",
    "груст": "emotional",
    "плач": "emotional",
    "love": "emotional",
}


def build_candidate_windows(
    bundle: AnalysisBundle,
    options: AnalysisOptions,
    settings,
) -> list[CandidateMoment]:
    """Scan the entire timeline and return promising windows for semantic review."""
    segments = sorted(bundle.transcription.segments, key=lambda s: s.start)
    duration = max(
        bundle.media.duration,
        segments[-1].end if segments else 0.0,
        bundle.visual.analyzed_seconds,
    )
    if duration <= 0:
        return []
    target = max(
        max(5.0, options.min_clip_seconds),
        min(options.max_clip_seconds, options.preferred_seconds),
    )
    target = float(target)
    # Acoustic events (except silences) and visual activity are normalized once.
    audio_events = [e for e in bundle.audio.events if e.kind not in ("silence", "pause")]
    visual_by_time = bundle.visual.samples
    scored_segments: list[tuple[TranscriptSegment, float, dict[str, float]]] = []
    for segment in segments:
        lexical = _lexical_score(segment.text)
        audio = _event_strength(audio_events, segment.start, segment.end)
        visual = visual_salience(visual_by_time, segment.start, segment.end)
        dynamic = min(1.0, len(segment.text.split()) / 28.0) * 0.12
        score = 0.52 * lexical + 0.24 * audio + 0.18 * visual + dynamic
        scored_segments.append((segment, clamp(score, 0, 1), {"audio": audio, "visual": visual}))

    anchors: list[tuple[float, float, str, TranscriptSegment | None]] = []
    # Pick local peaks across the whole video rather than a fixed prefix.
    for segment, score, features in scored_segments:
        if score >= 0.28:
            sources = ["речь"]
            if features["audio"] > 0.3:
                sources.append("звук")
            if features["visual"] > 0.3:
                sources.append("визуал")
            anchors.append((segment.start, score, "+".join(sources), segment))
    for event in audio_events:
        strength = clamp(event.strength, 0.0, 1.0)
        if strength < 0.55:
            continue
        point = (event.start + event.end) / 2.0
        anchor_segment = _nearest_segment(segments, point)
        anchors.append((point, 0.25 + strength * 0.65, event.label or event.kind, anchor_segment))
    # Visual peaks add coverage for action/gameplay with little talking.
    visual_peaks = sorted(
        visual_by_time,
        key=lambda s: s.motion * 0.75 + min(1.0, len(s.faces) / 2.0) * 0.25,
        reverse=True,
    )
    for sample in visual_peaks[: max(6, int(duration / 120) + 4)]:
        if sample.motion > 0.22 or sample.faces:
            anchor_segment = _nearest_segment(segments, sample.time)
            anchors.append(
                (
                    sample.time,
                    0.24 + min(0.45, sample.motion * 0.8),
                    "визуальная активность",
                    anchor_segment,
                )
            )

    if not anchors and segments:
        # Real fallback: highest-information transcript chunks (never random).
        for segment, score, features in sorted(scored_segments, key=lambda x: x[1], reverse=True)[:6]:
            anchors.append((segment.start, score, "речь", segment))
    if not anchors:
        return []

    anchors.sort(key=lambda item: item[1], reverse=True)
    intervals: list[CandidateMoment] = []
    min_gap = max(8.0, target * 0.55)
    for anchor_time, score, source, anchor_segment in anchors:
        if len(intervals) >= max(18, options.max_windows * 2):
            break
        if any(abs(anchor_time - existing.start) < min_gap for existing in intervals):
            continue
        start, end, frame_times = _window_around(
            anchor_time,
            anchor_segment,
            segments,
            bundle.visual.scenes,
            bundle.audio.events,
            duration,
            target,
            options,
        )
        if end - start < max(3.0, options.min_clip_seconds * 0.5):
            continue
        if duration - end < 0.5:
            end = duration
        if any(_overlap_ratio(start, end, item.start, item.end) > 0.62 for item in intervals):
            continue
        intervals.append(
            CandidateMoment(
                start=round(start, 3),
                end=round(end, 3),
                score=round(clamp(score, 0, 1), 4),
                sources=source.split("+"),
                reason=_reason_for(source, anchor_segment),
                frame_times=[round(t, 3) for t in frame_times],
            )
        )
    intervals.sort(key=lambda m: (m.score, -(m.end - m.start)), reverse=True)
    # Timeline diversity: avoid all top windows clustering in one region.
    diverse: list[CandidateMoment] = []
    bucket_count = max(1, int(math.ceil(duration / 300.0)))
    for moment in intervals:
        bucket = int(moment.start // 300.0)
        if bucket_count > 1 and any(
            int(existing.start // 300.0) == bucket for existing in diverse
        ):
            # Keep at most 2-3 strong windows per five-minute region.
            if sum(1 for e in diverse if int(e.start // 300.0) == bucket) >= 2:
                continue
        diverse.append(moment)
        if len(diverse) >= max(6, options.max_windows + 4):
            break
    return diverse


def _window_around(
    anchor_time: float,
    anchor_segment: TranscriptSegment | None,
    segments: Sequence[TranscriptSegment],
    scenes: Sequence[SceneBoundary],
    audio_events: Sequence[AudioEvent],
    duration: float,
    target: float,
    options: AnalysisOptions,
) -> tuple[float, float, list[float]]:
    lead = max(3.0, min(12.0, target * 0.24))
    tail = max(1.2, min(6.0, target * 0.10))
    if anchor_segment:
        start = max(0.0, anchor_segment.start - lead)
        # Include the previous sentence if it is a natural setup.
        previous = _previous_segment(segments, anchor_segment)
        if previous and anchor_segment.start - previous.end < 2.8 and anchor_segment.start - previous.start < 18.0:
            start = min(start, max(0.0, previous.start - 0.25))
        end = min(duration, start + target)
        # End on a sentence boundary after the anchor's payoff.
        candidates = [
            seg.end
            for seg in segments
            if start + options.min_clip_seconds * 0.8 <= seg.end <= min(duration, start + target + 4.0)
        ]
        if candidates:
            end = max(candidates)
        end = min(duration, max(end, anchor_segment.end + tail))
        if end - start > options.max_clip_seconds:
            end = start + options.max_clip_seconds
    else:
        start = max(0.0, anchor_time - lead)
        end = min(duration, start + target)
    start = _snap_to_scene(start, scenes, tolerance=1.3)
    end = _snap_to_end(end, scenes, tolerance=1.5)
    if end - start < options.min_clip_seconds:
        end = min(duration, start + options.min_clip_seconds)
    if end - start > options.max_clip_seconds:
        end = start + options.max_clip_seconds
    # Pick a climax near the loudest onset if available.
    climax = anchor_time
    nearby = [
        e
        for e in audio_events
        if start <= e.start <= end and e.kind not in ("silence", "pause")
    ]
    if nearby:
        loudest = max(nearby, key=lambda e: e.strength * (e.end - e.start))
        climax = (loudest.start + loudest.end) / 2.0
    span = max(0.5, end - start)
    frame_times = [
        start + span * 0.14,
        clamp(climax, start + 0.2, end - 0.2),
        max(start + 0.2, end - span * 0.10),
    ]
    return start, end, frame_times


def _snap_to_scene(at: float, scenes: Sequence[SceneBoundary], tolerance: float = 1.2) -> float:
    best = at
    best_distance = tolerance
    for scene in scenes:
        distance = abs(scene.start - at)
        if distance < best_distance:
            best_distance = distance
            best = scene.start
    return max(0.0, best)


def _snap_to_end(at: float, scenes: Sequence[SceneBoundary], tolerance: float = 1.5) -> float:
    best = at
    best_distance = tolerance
    for scene in scenes:
        distance = abs(scene.end - at)
        if distance < best_distance:
            best_distance = distance
            best = scene.end
    return best


def _snap_to_context(
    start: float,
    end: float,
    segments: Sequence[TranscriptSegment],
    scenes: Sequence[SceneBoundary],
    audio_events: Sequence[AudioEvent],
    duration: float,
    min_seconds: float,
    max_seconds: float,
) -> tuple[float, float]:
    start = max(0.0, start)
    end = min(duration, end)
    start = _snap_to_scene(start, scenes, 1.4)
    end = _snap_to_end(end, scenes, 1.6)
    for segment in segments:
        if segment.start <= start <= segment.end and start - segment.start < 1.8:
            start = segment.start
            break
    for segment in segments:
        if segment.start <= end <= segment.end and segment.end - end < 2.0:
            end = segment.end
            break
    if end - start < min_seconds:
        # Extend forward to the next sentence boundary rather than cutting mid-word.
        for segment in segments:
            if segment.start >= start and segment.end <= min(duration, start + max_seconds):
                end = max(end, segment.end)
            if end - start >= min_seconds:
                break
        if end - start < min_seconds:
            end = min(duration, start + min_seconds)
    if end - start > max_seconds:
        end = start + max_seconds
    return max(0.0, start), min(duration, end)


def _overlap_ratio(a1: float, a2: float, b1: float, b2: float) -> float:
    intersection = max(0.0, min(a2, b2) - max(a1, b1))
    union = max(a2, b2) - min(a1, b1)
    return intersection / union if union > 0 else 0.0


def _lexical_score(text: str) -> float:
    text = (text or "").strip()
    if not text:
        return 0.0
    words = re.findall(r"[\w’'-]+", text.lower(), flags=re.UNICODE)
    if not words:
        return 0.0
    lowered = text.lower()
    cue_hits = sum(1 for cue in _CUE_WORDS if cue in lowered)
    punctuation = 0.08 if ("!" in text or "?" in text) else 0.0
    density = min(0.22, len(words) / 70.0)
    cues = min(0.48, cue_hits * 0.105)
    length = 0.11 if len(words) >= 5 else 0.02
    return clamp(0.10 + cues + punctuation + density + length, 0.0, 1.0)


def _event_strength(events: Sequence[AudioEvent], start: float, end: float) -> float:
    strengths = [
        clamp(e.strength, 0, 1)
        for e in events
        if e.end >= start and e.start <= end
    ]
    if not strengths:
        return 0.0
    return float(min(1.0, max(strengths) * 0.75 + sum(strengths) / len(strengths) * 0.25))


def _nearest_segment(segments: Sequence[TranscriptSegment], at: float) -> TranscriptSegment | None:
    if not segments:
        return None

    def distance(seg: TranscriptSegment) -> float:
        if seg.start <= at <= seg.end:
            return 0.0
        return min(abs(seg.start - at), abs(seg.end - at))

    return min(segments, key=distance)


def _previous_segment(
    segments: Sequence[TranscriptSegment], anchor: TranscriptSegment
) -> TranscriptSegment | None:
    prior = [seg for seg in segments if seg.end <= anchor.start + 0.05]
    return prior[-1] if prior else None


def _reason_for(source: str, segment: TranscriptSegment | None) -> str:
    parts = [f"сигнал: {source}"]
    if segment and segment.text.strip():
        excerpt = re.sub(r"\s+", " ", segment.text.strip())[:120]
        parts.append(f"фраза: «{excerpt}»")
    return "; ".join(parts)


def _signal_title(transcript: str, fallback: str) -> str:
    text = re.sub(r"\s+", " ", transcript or "").strip()
    if text:
        cleaned = re.sub(r"^[^\wА-Яа-яЁё]+", "", text)
        words = cleaned.split()
        title = " ".join(words[:7]).strip(" ,.!?…")
        if title:
            return title[:70]
    fallback_clean = (fallback or "Интересный момент").split(";")[-1].strip()
    return fallback_clean[:70] or "Интересный момент"


def _guess_category(transcript: str) -> str:
    lowered = (transcript or "").lower()
    for hint, category in _EMOTION_HINTS.items():
        if hint in lowered:
            return category
    return "highlight"


def _normalise_category(raw: str) -> str:
    value = (raw or "").strip().lower()
    mapping = {
        "смешное": "funny",
        "смех": "funny",
        "юмор": "funny",
        "шутка": "funny",
        "funny": "funny",
        "удивление": "surprise",
        "surprise": "surprise",
        "реакция": "reaction",
        "reaction": "reaction",
        "диалог": "dialogue",
        "dialogue": "dialogue",
        "геймплей": "gameplay",
        "gameplay": "gameplay",
        "эмоции": "emotional",
        "emotional": "emotional",
        "highlight": "highlight",
        "other": "other",
    }
    return mapping.get(value, "highlight")


def _motion_score(visual: VisualTimeline, start: float, end: float) -> float:
    return visual_salience(visual.samples, start, end)


def _context_score(segments: Sequence[TranscriptSegment], start: float, end: float) -> float:
    if not segments:
        return 4.5
    overlapping = [s for s in segments if s.end >= start and s.start <= end]
    if not overlapping:
        return 3.0
    words = sum(len(s.text.split()) for s in overlapping)
    boundary_bonus = 0.0
    for segment in overlapping:
        if abs(segment.start - start) < 1.0 or abs(segment.end - end) < 1.0:
            boundary_bonus = 1.4
            break
    return clamp(3.0 + min(5.0, words / 20.0) + boundary_bonus, 0.0, 10.0)


def _transcript_brief(
    segments: Sequence[TranscriptSegment],
    start: float,
    end: float,
    *,
    limit_chars: int = 5000,
) -> str:
    lines: list[str] = []
    for segment in segments:
        if segment.end < start or segment.start > end:
            continue
        text = re.sub(r"\s+", " ", segment.text or "").strip()
        if not text:
            continue
        speaker = str(getattr(segment, "speaker", "") or "").strip()
        prefix = f"{speaker}: " if speaker else ""
        lines.append(
            f"[{segment.start:.1f}–{segment.end:.1f}] {prefix}{text}"
        )
    joined = "\n".join(lines)
    if len(joined) > limit_chars:
        half = limit_chars // 2
        # Keep context at both edges of the window instead of only the start.
        joined = joined[:half] + "\n…\n" + joined[-half:]
    return joined


def _audio_brief(events: Sequence[AudioEvent], start: float, end: float) -> str:
    selected = [e for e in events if e.end >= start and e.start <= end]
    selected.sort(key=lambda e: e.start)
    bits = []
    for event in selected[:12]:
        bits.append(
            f"[{event.start:.1f}–{event.end:.1f}] {event.label or event.kind} "
            f"(сила {event.strength:.2f})"
        )
    return "\n".join(bits)


def _visual_brief(visual: VisualTimeline, start: float, end: float) -> str:
    samples = [s for s in visual.samples if start <= s.time <= end]
    if not samples:
        return ""
    faces = sum(len(s.faces) for s in samples) / max(1, len(samples))
    motion = sum(s.motion for s in samples) / max(1, len(samples))
    brightness = sum(s.brightness for s in samples) / max(1, len(samples))
    cuts = sum(1 for scene in visual.scenes if start <= scene.start <= end)
    return (
        f"средняя активность движения {motion:.2f}, лиц в кадре в среднем {faces:.1f}, "
        f"яркость {brightness:.2f}, смен сцен {cuts}"
    )


def _frame_time_for(
    window: CandidateMoment, frame: Path, index: int, count: int
) -> float:
    del frame
    if window.frame_times and index < len(window.frame_times):
        return float(window.frame_times[index])
    if count <= 1:
        return (window.start + window.end) / 2.0
    return window.start + (window.end - window.start) * (index + 0.5) / count


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        if not math.isfinite(number):
            return default
        return number
    except (TypeError, ValueError):
        return default


def engine_json_loads(raw: str) -> Any:
    from .llm_engine import parse_json_response

    return parse_json_response(raw)
