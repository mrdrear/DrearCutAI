"""Typed domain models shared by the DrearCut AI backend and desktop UI.

The models intentionally stay dependency-free (no Qt/OpenCV imports) so they can
be used from background workers, tests and command-line tools alike.  Every
model can round-trip through JSON, which is how analysis checkpoints and the
SQLite JSON columns are stored.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence


def utc_now() -> str:
    """Return a stable ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str = "") -> str:
    raw = uuid.uuid4().hex
    return f"{prefix}{raw}" if prefix else raw


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class SerializableMixin:
    """Small, forgiving JSON serialisation helper used by every domain model."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None):
        if not data:
            return cls()  # type: ignore[call-arg]
        allowed = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        return cls(**{k: v for k, v in dict(data).items() if k in allowed})  # type: ignore[call-arg]

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Media / hardware
# ---------------------------------------------------------------------------


@dataclass
class MediaInfo(SerializableMixin):
    path: str = ""
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    video_codec: str = ""
    audio_codec: str = ""
    has_audio: bool = False
    size_bytes: int = 0
    bitrate: int = 0
    rotation: int = 0
    container: str = ""

    @property
    def aspect_ratio(self) -> float:
        return (self.width / self.height) if self.height else 0.0

    @property
    def duration_text(self) -> str:
        return format_duration(self.duration)

    @property
    def resolution_text(self) -> str:
        return f"{self.width}×{self.height}" if self.width and self.height else "—"


@dataclass
class FaceBox(SerializableMixin):
    """Face rectangle normalised to 0..1 of the source frame."""

    x: float = 0.5
    y: float = 0.5
    w: float = 0.1
    h: float = 0.1
    confidence: float = 0.5

    @property
    def cx(self) -> float:
        return self.x + self.w / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.h / 2.0

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)


@dataclass
class FrameSample(SerializableMixin):
    time: float
    motion: float = 0.0
    brightness: float = 0.0
    blur: float = 0.0
    faces: list[FaceBox] = field(default_factory=list)
    scene_id: int = 0
    saliency_x: float = 0.5
    saliency_y: float = 0.5

    @property
    def face_count(self) -> int:
        return len(self.faces)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "FrameSample":
        if not data:
            return cls(time=0.0)
        raw_faces = data.get("faces") or []
        faces: list[FaceBox] = []
        for face in raw_faces:
            if isinstance(face, FaceBox):
                faces.append(face)
            elif isinstance(face, Mapping):
                faces.append(FaceBox.from_dict(face))
        return cls(
            time=float(data.get("time", 0.0) or 0.0),
            motion=float(data.get("motion", 0.0) or 0.0),
            brightness=float(data.get("brightness", 0.0) or 0.0),
            blur=float(data.get("blur", 0.0) or 0.0),
            faces=faces,
            scene_id=int(data.get("scene_id", 0) or 0),
            saliency_x=float(data.get("saliency_x", 0.5) or 0.5),
            saliency_y=float(data.get("saliency_y", 0.5) or 0.5),
        )


@dataclass
class HardwareInfo(SerializableMixin):
    cpu_name: str = ""
    cpu_cores: int = 0
    cpu_threads: int = 0
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    gpu_name: str = ""
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    cuda_available: bool = False
    compute_capability: str = ""
    driver_version: str = ""
    os_name: str = ""
    python_version: str = ""
    recommended_profile: str = "balanced"
    notes: list[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        gpu = self.gpu_name or "GPU не обнаружен"
        return f"{self.cpu_name} · {self.ram_total_gb:.0f} ГБ RAM · {gpu}"


# ---------------------------------------------------------------------------
# Transcript / signals
# ---------------------------------------------------------------------------


@dataclass
class TranscriptWord(SerializableMixin):
    start: float
    end: float
    text: str
    probability: float = 1.0


@dataclass
class TranscriptSegment(SerializableMixin):
    start: float
    end: float
    text: str
    words: list[TranscriptWord] = field(default_factory=list)
    speaker: str = ""
    no_speech_probability: float = 0.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "TranscriptSegment":
        if not data:
            return cls(start=0.0, end=0.0, text="")
        raw_words = data.get("words") or []
        words: list[TranscriptWord] = []
        for word in raw_words:
            if isinstance(word, TranscriptWord):
                words.append(word)
                continue
            if not isinstance(word, Mapping):
                continue
            words.append(
                TranscriptWord(
                    start=float(word.get("start", 0.0) or 0.0),
                    end=float(word.get("end", 0.0) or 0.0),
                    text=str(word.get("text", "") or ""),
                    probability=float(word.get("probability", 1.0) or 1.0),
                )
            )
        return cls(
            start=float(data.get("start", 0.0) or 0.0),
            end=float(data.get("end", 0.0) or 0.0),
            text=str(data.get("text", "") or ""),
            words=words,
            speaker=str(data.get("speaker", "") or ""),
            no_speech_probability=float(
                data.get("no_speech_probability", 0.0) or 0.0
            ),
        )


@dataclass
class TranscriptionResult(SerializableMixin):
    language: str = "auto"
    language_probability: float = 0.0
    model: str = ""
    device: str = "cpu"
    compute_type: str = "int8"
    duration: float = 0.0
    segments: list[TranscriptSegment] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return " ".join(seg.text.strip() for seg in self.segments if seg.text.strip())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "TranscriptionResult":
        if not data:
            return cls()
        segments: list[TranscriptSegment] = []
        for segment in data.get("segments") or []:
            if isinstance(segment, TranscriptSegment):
                segments.append(segment)
            elif isinstance(segment, Mapping):
                segments.append(TranscriptSegment.from_dict(segment))
        return cls(
            language=str(data.get("language", "auto") or "auto"),
            language_probability=float(
                data.get("language_probability", 0.0) or 0.0
            ),
            model=str(data.get("model", "") or ""),
            device=str(data.get("device", "cpu") or "cpu"),
            compute_type=str(data.get("compute_type", "int8") or "int8"),
            duration=float(data.get("duration", 0.0) or 0.0),
            segments=segments,
        )


@dataclass
class AudioEvent(SerializableMixin):
    start: float
    end: float
    kind: str
    strength: float = 0.5
    label: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneBoundary(SerializableMixin):
    start: float
    end: float
    score: float = 0.0


@dataclass
class VisualTimeline(SerializableMixin):
    """Compact visual signal timeline safe to persist in a project."""

    samples: list[FrameSample] = field(default_factory=list)
    scenes: list[SceneBoundary] = field(default_factory=list)
    analyzed_seconds: float = 0.0
    sample_fps: float = 1.0
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "VisualTimeline":
        if not data:
            return cls()
        samples: list[FrameSample] = []
        for sample in data.get("samples") or []:
            if isinstance(sample, FrameSample):
                samples.append(sample)
            elif isinstance(sample, Mapping):
                samples.append(FrameSample.from_dict(sample))
        scenes: list[SceneBoundary] = []
        for scene in data.get("scenes") or []:
            if isinstance(scene, SceneBoundary):
                scenes.append(scene)
            elif isinstance(scene, Mapping):
                scenes.append(SceneBoundary.from_dict(scene))
        return cls(
            samples=samples,
            scenes=scenes,
            analyzed_seconds=float(data.get("analyzed_seconds", 0.0) or 0.0),
            sample_fps=float(data.get("sample_fps", 1.0) or 1.0),
            notes=list(data.get("notes", []) or []),
        )


@dataclass
class AudioTimeline(SerializableMixin):
    events: list[AudioEvent] = field(default_factory=list)
    duration: float = 0.0
    peak_dbfs: float = -100.0
    integrated_lufs: float = -100.0
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "AudioTimeline":
        if not data:
            return cls()
        events: list[AudioEvent] = []
        for event in data.get("events") or []:
            if isinstance(event, AudioEvent):
                events.append(event)
            elif isinstance(event, Mapping):
                events.append(AudioEvent.from_dict(event))
        return cls(
            events=events,
            duration=float(data.get("duration", 0.0) or 0.0),
            peak_dbfs=float(data.get("peak_dbfs", -100.0) or -100.0),
            integrated_lufs=float(data.get("integrated_lufs", -100.0) or -100.0),
            notes=list(data.get("notes", []) or []),
        )


@dataclass
class CandidateMoment(SerializableMixin):
    """Intermediate signal-derived moment before the semantic model validates it."""

    start: float
    end: float
    score: float = 0.0
    sources: list[str] = field(default_factory=list)
    reason: str = ""
    frame_times: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# AI clips
# ---------------------------------------------------------------------------


@dataclass
class ClipCandidate(SerializableMixin):
    """A validated short-form clip produced by the analysis pipeline."""

    start: float
    end: float
    title: str = ""
    summary: str = ""
    explanation: str = ""
    category: str = "highlight"
    tags: list[str] = field(default_factory=list)
    emotion: float = 0.0
    surprise: float = 0.0
    interest: float = 0.0
    context_score: float = 0.0
    virality_relative: float = 0.0
    total_score: float = 0.0
    transcript: str = ""
    source: str = "signal"
    model: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def normalise_scores(self) -> "ClipCandidate":
        for name in ("emotion", "surprise", "interest", "context_score"):
            setattr(self, name, round(clamp(float(getattr(self, name)), 0.0, 10.0), 2))
        self.virality_relative = round(
            clamp(
                self.interest * 0.42
                + self.emotion * 0.23
                + self.surprise * 0.18
                + self.context_score * 0.17,
                0.0,
                10.0,
            ),
            2,
        )
        self.total_score = self.virality_relative
        return self


@dataclass
class ClipRecord(SerializableMixin):
    id: str = field(default_factory=lambda: new_id("clip_"))
    project_id: str = ""
    ordinal: int = 0
    title: str = "Без названия"
    summary: str = ""
    explanation: str = ""
    category: str = "highlight"
    tags: list[str] = field(default_factory=list)
    start: float = 0.0
    end: float = 0.0
    ai_start: float = 0.0
    ai_end: float = 0.0
    duration: float = 0.0
    emotion: float = 0.0
    surprise: float = 0.0
    interest: float = 0.0
    context_score: float = 0.0
    total_score: float = 0.0
    transcript: str = ""
    thumbnail_path: str = ""
    preview_path: str = ""
    subtitle_path: str = ""
    cleanup_json: str = ""
    analysis_model: str = ""
    crop_mode: str = "auto"
    crop_center: float = 0.5
    crop_zoom: float = 1.0
    feedback: int = 0  # -1 dislike, 0 none, 1 like
    feedback_reasons: list[str] = field(default_factory=list)
    feedback_note: str = ""
    edited: bool = False
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)

    @property
    def duration_from_bounds(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class FeedbackEntry(SerializableMixin):
    id: str = field(default_factory=lambda: new_id("fb_"))
    clip_id: str = ""
    project_id: str = ""
    rating: int = 0
    reasons: list[str] = field(default_factory=list)
    note: str = ""
    category: str = ""
    tags: list[str] = field(default_factory=list)
    duration: float = 0.0
    start: float = 0.0
    end: float = 0.0
    created_at: str = field(default_factory=utc_now)


@dataclass
class AnalysisBundle(SerializableMixin):
    media: MediaInfo = field(default_factory=MediaInfo)
    transcription: TranscriptionResult = field(default_factory=TranscriptionResult)
    audio: AudioTimeline = field(default_factory=AudioTimeline)
    visual: VisualTimeline = field(default_factory=VisualTimeline)
    candidates: list[CandidateMoment] = field(default_factory=list)
    clips: list[ClipCandidate] = field(default_factory=list)
    engine_mode: str = "signal"
    model: str = ""
    warnings: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "media": self.media.to_dict(),
            "transcription": self.transcription.to_dict(),
            "audio": self.audio.to_dict(),
            "visual": self.visual.to_dict(),
            "candidates": [c.to_dict() for c in self.candidates],
            "clips": [c.to_dict() for c in self.clips],
            "engine_mode": self.engine_mode,
            "model": self.model,
            "warnings": list(self.warnings),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "AnalysisBundle":
        if not data:
            return cls()
        bundle = cls()
        bundle.media = MediaInfo.from_dict(data.get("media"))
        bundle.transcription = TranscriptionResult.from_dict(data.get("transcription"))
        audio_data = dict(data.get("audio") or {})
        bundle.audio = AudioTimeline(
            events=[AudioEvent.from_dict(e) for e in audio_data.get("events", [])],
            duration=float(audio_data.get("duration", 0.0)),
            peak_dbfs=float(audio_data.get("peak_dbfs", -100.0)),
            integrated_lufs=float(audio_data.get("integrated_lufs", -100.0)),
            notes=list(audio_data.get("notes", [])),
        )
        visual_data = dict(data.get("visual") or {})
        bundle.visual = VisualTimeline(
            samples=[FrameSample.from_dict(s) for s in visual_data.get("samples", [])],
            scenes=[SceneBoundary.from_dict(s) for s in visual_data.get("scenes", [])],
            analyzed_seconds=float(visual_data.get("analyzed_seconds", 0.0)),
            sample_fps=float(visual_data.get("sample_fps", 1.0)),
            notes=list(visual_data.get("notes", [])),
        )
        bundle.candidates = [CandidateMoment.from_dict(c) for c in data.get("candidates", [])]
        bundle.clips = [ClipCandidate.from_dict(c) for c in data.get("clips", [])]
        bundle.engine_mode = str(data.get("engine_mode", "signal"))
        bundle.model = str(data.get("model", ""))
        bundle.warnings = list(data.get("warnings", []))
        bundle.created_at = str(data.get("created_at", utc_now()))
        return bundle


# ---------------------------------------------------------------------------
# Projects, jobs, exports
# ---------------------------------------------------------------------------


@dataclass
class ProjectRecord(SerializableMixin):
    id: str = field(default_factory=lambda: new_id("prj_"))
    name: str = ""
    source_path: str = ""
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    has_audio: bool = False
    thumbnail_path: str = ""
    status: str = "new"
    progress: float = 0.0
    stage: str = ""
    error: str = ""
    preset_id: str = "tiktok"
    clip_count: int = 0
    analysis_json: str = ""
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    last_opened_at: str = field(default_factory=utc_now)

    @property
    def display_name(self) -> str:
        return self.name or ("Без названия" if not self.source_path else self.source_path.split("\\")[-1])

    @property
    def media_missing(self) -> bool:
        from pathlib import Path

        return bool(self.source_path) and not Path(self.source_path).is_file()


@dataclass
class ExportRecord(SerializableMixin):
    id: str = field(default_factory=lambda: new_id("exp_"))
    project_id: str = ""
    clip_ids: list[str] = field(default_factory=list)
    preset_id: str = ""
    resolution: str = ""
    output_dir: str = ""
    files: list[str] = field(default_factory=list)
    status: str = "queued"
    progress: float = 0.0
    error: str = ""
    created_at: str = field(default_factory=utc_now)
    finished_at: str = ""


@dataclass
class JobRecord(SerializableMixin):
    id: str = field(default_factory=lambda: new_id("job_"))
    kind: str = "analysis"
    project_id: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"  # queued, running, paused, done, failed, cancelled
    progress: float = 0.0
    stage: str = ""
    message: str = ""
    error: str = ""
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)


@dataclass
class ExportOptions(SerializableMixin):
    preset_id: str = "tiktok"
    width: int = 1080
    height: int = 1920
    fps: int = 30
    video_bitrate: str = "8M"
    video_encoder: str = "auto"  # auto | libx264 | h264_nvenc | h264_amf | h264_qsv
    audio_bitrate: str = "192k"
    crop_mode: str = "auto"  # auto | blur | center
    subtitles: bool = True
    subtitle_style: str = "neon"
    subtitle_position: str = "auto"
    normalize_audio: bool = True
    burn_subtitles: bool = True
    save_srt: bool = False
    save_metadata: bool = False
    output_dir: str = ""
    filename_template: str = "{index:02d}_{title}"
    make_thumbnail: bool = True

    # 1.3 content tools -------------------------------------------------
    music_path: str = ""
    music_volume: float = 0.18
    music_ducking: bool = True
    hook_enabled: bool = False
    hook_text: str = ""
    hook_duration: float = 3.0
    cta_enabled: bool = False
    cta_text: str = ""
    cta_duration: float = 3.0
    logo_enabled: bool = False
    logo_path: str = ""
    logo_position: str = "top_right"
    logo_opacity: float = 0.85
    brand_handle: str = ""
    accent_color: str = "#8B5CF6"
    make_cover: bool = False
    variant_count: int = 1
    speaker_labels: bool = True

    # 1.4 layout --------------------------------------------------------
    streamer_layout: bool = False


@dataclass
class ModelDescriptor(SerializableMixin):
    id: str = ""
    display_name: str = ""
    kind: str = "vlm"  # vlm | whisper
    size_bytes: int = 0
    description: str = ""
    license: str = ""
    repo_id: str = ""
    files: list[dict[str, Any]] = field(default_factory=list)
    recommended_ram_gb: float = 0.0
    recommended_vram_gb: float = 0.0
    quality: str = "balanced"
    installed_paths: list[str] = field(default_factory=list)
    status: str = "not_installed"  # not_installed, downloading, installed, error
    progress: float = 0.0


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def format_duration(seconds: float, milliseconds: bool = False) -> str:
    seconds = max(0.0, float(seconds or 0.0))
    total_ms = int(round(seconds * 1000))
    hours, rem_ms = divmod(total_ms, 3_600_000)
    minutes, rem_ms = divmod(rem_ms, 60_000)
    secs, ms = divmod(rem_ms, 1000)
    if hours:
        base = f"{hours}:{minutes:02d}:{secs:02d}"
    else:
        base = f"{minutes}:{secs:02d}"
    return f"{base}.{ms:03d}" if milliseconds else base


def format_bytes(size: int | float) -> str:
    from ..i18n import is_english

    size = float(size or 0)
    units = (
        ("B", "KB", "MB", "GB", "TB", "PB")
        if is_english()
        else ("Б", "КБ", "МБ", "ГБ", "ТБ", "ПБ")
    )
    for unit in units:
        if abs(size) < 1024 or unit == units[-1]:
            text = f"{size:.0f} {unit}" if unit == units[0] else f"{size:.1f} {unit}"
            return text.replace(".0 ", " ")
        size /= 1024
    return f"{size:.1f} {units[-1]}"


def plural_ru(count: int, one: str, few: str, many: str) -> str:
    """Pick the Russian noun form for a whole number (1 клип, 2 клипа, 5 клипов)."""
    value = abs(int(count))
    if value % 10 == 1 and value % 100 != 11:
        return one
    if 2 <= value % 10 <= 4 and not 12 <= value % 100 <= 14:
        return few
    return many


def clip_count_text(count: int) -> str:
    from ..i18n import is_english

    value = max(0, int(count))
    if is_english():
        return f"{value} clip" if value == 1 else f"{value} clips"
    return f"{value} {plural_ru(value, 'клип', 'клипа', 'клипов')}"


def clip_hashtags(clip: ClipRecord) -> list[str]:
    """Return clip tags as platform-ready hashtags."""
    hashtags: list[str] = []
    for tag in clip.tags:
        clean = "".join(
            ch for ch in str(tag).strip() if ch.isalnum() or ch in "_-"
        )
        if clean:
            hashtags.append("#" + clean)
    return hashtags


def parse_timecode(value: str) -> float:
    """Parse ``HH:MM:SS.mmm`` / ``MM:SS`` / plain seconds."""
    value = (value or "").strip().replace(",", ".")
    if not value:
        return 0.0
    if ":" not in value:
        return max(0.0, float(value))
    parts = value.split(":")
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return 0.0
    if len(numbers) == 3:
        return numbers[0] * 3600 + numbers[1] * 60 + numbers[2]
    if len(numbers) == 2:
        return numbers[0] * 60 + numbers[1]
    return numbers[0]


def segment_text_for_range(
    segments: Iterable[TranscriptSegment], start: float, end: float
) -> str:
    """Collect transcript text that overlaps a clip range."""
    chunks: list[str] = []
    for seg in segments:
        if seg.end < start or seg.start > end:
            continue
        # Keep the whole segment when it meaningfully intersects the clip.
        overlap = min(seg.end, end) - max(seg.start, start)
        if overlap >= 0.12 or (seg.start >= start and seg.end <= end):
            chunks.append(seg.text.strip())
    return " ".join(part for part in chunks if part).strip()


def merge_nearby_ranges(
    ranges: Sequence[tuple[float, float]], gap: float = 0.35
) -> list[tuple[float, float]]:
    if not ranges:
        return []
    ordered = sorted((max(0.0, a), max(0.0, b)) for a, b in ranges if b > a)
    merged: list[list[float]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]
