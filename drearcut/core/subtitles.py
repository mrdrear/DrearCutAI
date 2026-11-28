"""Subtitle generation for vertical DrearCut AI clips.

The module is intentionally free of Qt, OpenCV and ffmpeg dependencies.  It
turns a :class:`~drearcut.core.models.TranscriptionResult` into clip-relative
cues, picks a safe vertical position from face samples and writes Advanced
SubStation Alpha (ASS) or SubRip (SRT) files that can be burned in by the
export stage.

All cue and word times returned by this module are **clip-relative** (the clip
starts at ``0.0``).  Source transcript times are absolute, matching the rest of
the analysis pipeline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields as dataclass_fields
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .models import FrameSample, TranscriptSegment, TranscriptionResult


__all__ = [
    "STYLE_PRESETS",
    "SubtitleRenderOptions",
    "SubtitleCue",
    "SubtitleWord",
    "build_cues",
    "choose_position",
    "render_ass",
    "render_srt",
    "build_subtitles",
    "preview_cues",
    "format_ass_timestamp",
    "format_srt_timestamp",
    "wrap_text",
]


# ---------------------------------------------------------------------------
# Style presets
# ---------------------------------------------------------------------------
# Font sizes and margins are designed for a 1080x1920 canvas and are scaled for
# other vertical canvases.  ``font_names`` documents the Windows-safe fallback
# chain; ASS itself only stores one Fontname, so ``font_name`` is the first
# installed-looking entry from that chain.
#
# Colours use normal CSS-style ``#RRGGBB`` values.  ``back_alpha`` is an ASS
# alpha byte: 0x00 is fully opaque and 0xFF is fully transparent.

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "neon": {
        "label": "Neon",
        "font": "Segoe UI Semibold",
        "font_name": "Segoe UI Semibold",
        "font_names": ["Segoe UI Semibold", "Segoe UI", "Arial"],
        "font_size": 64,
        "primary_color": "#FFFFFF",
        "secondary_color": "#C4B5FD",
        "highlight_color": "#C4B5FD",
        "accent_color": "#8B5CF6",
        "outline_color": "#100821",
        "back_color": "#0B0614",
        "back_alpha": 0x78,
        "outline": 10,
        "shadow": 0,
        "border_style": 3,
        "bold": True,
        "italic": False,
        "spacing": 0,
        "fade_ms": 180,
        "margin_left": 60,
        "margin_right": 70,
    },
    "clean": {
        "label": "Clean",
        "font": "Segoe UI Semibold",
        "font_name": "Segoe UI Semibold",
        "font_names": ["Segoe UI Semibold", "Segoe UI", "Arial"],
        "font_size": 58,
        "primary_color": "#FFFFFF",
        "secondary_color": "#FFD166",
        "highlight_color": "#FFD166",
        "accent_color": "#FFD166",
        "outline_color": "#050505",
        "back_color": "#000000",
        "back_alpha": 0x88,
        "outline": 3,
        "shadow": 1,
        "border_style": 1,
        "bold": True,
        "italic": False,
        "spacing": 0,
        "fade_ms": 150,
        "margin_left": 64,
        "margin_right": 72,
    },
    "bold": {
        "label": "Bold",
        "font": "Arial Black",
        "font_name": "Arial Black",
        "font_names": ["Arial Black", "Arial Bold", "Arial", "Segoe UI"],
        "font_size": 72,
        "primary_color": "#FFFFFF",
        "secondary_color": "#FFD60A",
        "highlight_color": "#FFD60A",
        "accent_color": "#FFD60A",
        "outline_color": "#000000",
        "back_color": "#000000",
        "back_alpha": 0x70,
        "outline": 5,
        "shadow": 2,
        "border_style": 1,
        "bold": True,
        "italic": False,
        "spacing": 0,
        "fade_ms": 120,
        "margin_left": 54,
        "margin_right": 68,
    },
    "minimal": {
        "label": "Minimal",
        "font": "Segoe UI",
        "font_name": "Segoe UI",
        "font_names": ["Segoe UI", "Arial"],
        "font_size": 54,
        "primary_color": "#F8FAFC",
        "secondary_color": "#E9D5FF",
        "highlight_color": "#E9D5FF",
        "accent_color": "#A78BFA",
        "outline_color": "#111827",
        "back_color": "#111827",
        "back_alpha": 0x80,
        "outline": 2,
        "shadow": 0,
        "border_style": 1,
        "bold": False,
        "italic": False,
        "spacing": 0,
        "fade_ms": 140,
        "margin_left": 72,
        "margin_right": 76,
    },
}


# TikTok / Reels / Shorts keep the lower part of a vertical frame busy with the
# caption, music and navigation UI.  These ratios are conservative safe zones.
_SAFE_SIDE_LEFT = 0.055
_SAFE_SIDE_RIGHT = 0.115
_SAFE_BOTTOM = 0.135
_SAFE_TOP = 0.095


# ---------------------------------------------------------------------------
# Public data objects
# ---------------------------------------------------------------------------


@dataclass
class SubtitleRenderOptions:
    """Rendering and cue-building options for a vertical clip."""

    width: int = 1080
    height: int = 1920
    style: str = "neon"
    position: str = "auto"  # auto | bottom | top
    max_chars_per_line: int = 28
    max_lines: int = 2
    margin_v: int = 150
    karaoke: bool = False
    highlight_keywords: bool = True
    font_size: int | None = None
    uppercase: bool = False
    safe_zones: bool = True
    speaker_labels: bool = False

    # Extra controls that are useful to callers and harmless to omit.
    font_name: str = ""
    fade_ms: int | None = None
    outline: int | None = None
    shadow: int | None = None
    min_duration: float = 0.7
    max_duration: float = 6.0
    max_gap: float = 0.9

    def __post_init__(self) -> None:
        try:
            self.width = int(self.width)
        except (TypeError, ValueError):
            self.width = 1080
        try:
            self.height = int(self.height)
        except (TypeError, ValueError):
            self.height = 1920
        if self.width <= 0:
            self.width = 1080
        if self.height <= 0:
            self.height = 1920

        self.position = str(self.position or "auto").strip().lower()
        if self.position not in {"auto", "bottom", "top"}:
            self.position = "auto"
        self.style = str(self.style or "neon").strip().lower()

        try:
            self.max_chars_per_line = max(8, min(200, int(self.max_chars_per_line)))
        except (TypeError, ValueError):
            self.max_chars_per_line = 28
        try:
            self.max_lines = max(1, min(8, int(self.max_lines)))
        except (TypeError, ValueError):
            self.max_lines = 2
        try:
            self.margin_v = max(0, int(self.margin_v))
        except (TypeError, ValueError):
            self.margin_v = 150

        if self.font_size is not None:
            try:
                self.font_size = max(8, int(self.font_size))
            except (TypeError, ValueError):
                self.font_size = None

        try:
            self.min_duration = max(0.05, float(self.min_duration))
        except (TypeError, ValueError):
            self.min_duration = 0.7
        try:
            self.max_duration = max(self.min_duration, float(self.max_duration))
        except (TypeError, ValueError):
            self.max_duration = 6.0
        try:
            self.max_gap = max(0.0, float(self.max_gap))
        except (TypeError, ValueError):
            self.max_gap = 0.9
        if self.fade_ms is not None:
            try:
                self.fade_ms = max(0, int(self.fade_ms))
            except (TypeError, ValueError):
                self.fade_ms = None
        if self.outline is not None:
            try:
                self.outline = max(0, int(self.outline))
            except (TypeError, ValueError):
                self.outline = None
        if self.shadow is not None:
            try:
                self.shadow = max(0, int(self.shadow))
            except (TypeError, ValueError):
                self.shadow = None

    @property
    def preset(self) -> dict[str, Any]:
        """Return the resolved style preset (falls back to ``neon``)."""
        return get_style_preset(self.style)

    @property
    def effective_font_size(self) -> int:
        return _resolve_font_size(self)


class SubtitleWord(dict):
    """A clip-relative word mapping with optional attribute access.

    It behaves like ``{"start": ..., "end": ..., "text": ...}`` for Qt/JSON
    consumers, while also exposing ``.start``, ``.end`` and ``.text`` for code
    that is used to :class:`TranscriptWord` model objects.
    """

    def __init__(
        self,
        start: Any = 0.0,
        end: float = 0.0,
        text: str = "",
        probability: float = 1.0,
    ) -> None:
        # ``dataclasses.asdict`` reconstructs dict subclasses as
        # ``type(obj)(generator_of_items)``; accept that shape as well as the
        # normal ``start, end, text`` constructor.
        if isinstance(start, Mapping) or (
            not isinstance(start, (str, bytes, int, float))
            and hasattr(start, "__iter__")
        ):
            super().__init__(start)
            self.probability = 1.0
            return
        try:
            start_f = max(0.0, float(start))
        except (TypeError, ValueError):
            start_f = 0.0
        try:
            end_f = max(start_f, float(end))
        except (TypeError, ValueError):
            end_f = start_f
        super().__init__(start=start_f, end=end_f, text=str(text or ""))
        try:
            self.probability = float(probability)
        except (TypeError, ValueError):
            self.probability = 1.0

    @property
    def start(self) -> float:
        return float(self["start"])

    @start.setter
    def start(self, value: float) -> None:
        self["start"] = float(value)

    @property
    def end(self) -> float:
        return float(self["end"])

    @end.setter
    def end(self, value: float) -> None:
        self["end"] = float(value)

    @property
    def text(self) -> str:
        return str(self["text"])

    @text.setter
    def text(self, value: str) -> None:
        self["text"] = str(value)

    def to_dict(self) -> dict[str, Any]:
        return {key: self[key] for key in ("start", "end", "text")}

    @classmethod
    def from_value(cls, value: Any) -> "SubtitleWord":
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(
                value.get("start", 0.0),
                value.get("end", value.get("start", 0.0)),
                value.get("text", ""),
                value.get("probability", 1.0),
            )
        return cls(
            getattr(value, "start", 0.0),
            getattr(value, "end", getattr(value, "start", 0.0)),
            getattr(value, "text", ""),
            getattr(value, "probability", 1.0),
        )


@dataclass
class SubtitleCue:
    """A single subtitle cue with clip-relative times.

    ``words`` items are :class:`SubtitleWord` mappings with ``start``, ``end``
    and ``text`` keys.  The times are clip-relative and suitable for both ASS
    karaoke timing and a Qt overlay preview.
    """

    start: float = 0.0
    end: float = 0.0
    text: str = ""
    words: list[dict[str, Any]] = field(default_factory=list)
    speaker: str = ""

    def __post_init__(self) -> None:
        try:
            self.start = max(0.0, float(self.start))
        except (TypeError, ValueError):
            self.start = 0.0
        try:
            self.end = max(self.start, float(self.end))
        except (TypeError, ValueError):
            self.end = self.start
        self.words = [SubtitleWord.from_value(word) for word in (self.words or [])]

    @property
    def duration(self) -> float:
        return max(0.0, float(self.end) - float(self.start))

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": float(self.start),
            "end": float(self.end),
            "text": self.text,
            "words": [_word_to_dict(word) for word in self.words],
            "speaker": self.speaker,
        }


# ---------------------------------------------------------------------------
# General text helpers
# ---------------------------------------------------------------------------


def _word_to_dict(word: Any) -> dict[str, Any]:
    """Normalise a word (dict or model object) to a compact serialisable dict."""
    if isinstance(word, Mapping):
        start = word.get("start", 0.0)
        end = word.get("end", 0.0)
        text = word.get("text", "")
    elif hasattr(word, "to_dict"):
        data = word.to_dict()
        start = data.get("start", 0.0)
        end = data.get("end", 0.0)
        text = data.get("text", "")
    else:
        start = getattr(word, "start", 0.0)
        end = getattr(word, "end", 0.0)
        text = getattr(word, "text", "")
    try:
        start_f = float(start)
    except (TypeError, ValueError):
        start_f = 0.0
    try:
        end_f = float(end)
    except (TypeError, ValueError):
        end_f = start_f
    return {"start": start_f, "end": end_f, "text": str(text or "")}


def _clean_text(value: Any) -> str:
    """Collapse whitespace into single spaces without touching the wording."""
    text = str(value or "").replace("\u00a0", " ").replace("\r", " ")
    return re.sub(r"\s+", " ", text).strip()


def _tokenize(text: Any) -> list[str]:
    return [token for token in _clean_text(text).split(" ") if token]


def _strip_word_punctuation(token: Any) -> str:
    """Strip punctuation around a token while keeping inner punctuation."""
    value = str(token or "").strip()
    return re.sub(r"^[^\w]+|[^\w]+$", "", value, flags=re.UNICODE)


def strip_punctuation(text: Any) -> str:
    """Public, forgiving punctuation stripper used for keyword detection."""
    return _strip_word_punctuation(text)


def _is_keyword_token(token: Any, *, case_emphasis: bool = True) -> bool:
    """Heuristic emphasis marker, not an AI keyword extraction step.

    Numbers, percentages, currencies, hashtags, mentions and ALL-CAPS words
    are treated as emphasis.  This never invents words; it only decides whether
    an existing word should receive the accent colour.
    """
    raw = str(token or "").strip()
    core = _strip_word_punctuation(raw)
    if not core:
        return False
    if any(ch.isdigit() for ch in core):
        return True
    if raw.startswith(("#", "@")) or any(symbol in raw for symbol in "$€₽£¥%№"):
        return True
    letters = [ch for ch in core if ch.isalpha()]
    if case_emphasis and len(letters) >= 2:
        if core == core.upper() and core != core.lower():
            return True
    return False


_SENTENCE_END_RE = re.compile(r"[.!?…][\"'»”’)\]]*$", re.UNICODE)
_CLAUSE_END_RE = re.compile(r"[,;:—–][\"'»”’)\]]*$", re.UNICODE)


def _ends_sentence(text: Any) -> bool:
    return bool(_SENTENCE_END_RE.search(str(text or "").strip()))


def _ends_clause(text: Any) -> bool:
    return bool(_CLAUSE_END_RE.search(str(text or "").strip()))


# ---------------------------------------------------------------------------
# ASS helpers
# ---------------------------------------------------------------------------


def _normalise_hex_colour(value: Any, fallback: str = "#FFFFFF") -> str:
    raw = str(value or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", raw):
        return raw.upper()
    if re.fullmatch(r"#[0-9a-fA-F]{3}", raw):
        return "#" + "".join(ch * 2 for ch in raw[1:]).upper()
    if re.fullmatch(r"[0-9a-fA-F]{6}", raw):
        return "#" + raw.upper()
    return fallback


def _hex_to_rgb(value: Any, fallback: str = "#FFFFFF") -> tuple[int, int, int]:
    colour = _normalise_hex_colour(value, fallback)
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def _ass_colour(value: Any, alpha: int = 0, fallback: str = "#FFFFFF") -> str:
    """Return an ASS colour in ``&HAABBGGRR`` form (no trailing ampersand)."""
    red, green, blue = _hex_to_rgb(value, fallback)
    try:
        alpha_byte = max(0, min(255, int(alpha)))
    except (TypeError, ValueError):
        alpha_byte = 0
    return f"&H{alpha_byte:02X}{blue:02X}{green:02X}{red:02X}"


def _ass_override_colour(value: Any, alpha: int = 0, fallback: str = "#FFFFFF") -> str:
    return f"{_ass_colour(value, alpha, fallback)}&"


def _escape_ass_text(text: Any) -> str:
    """Escape literal ASS markup characters in user-provided text."""
    value = str(text or "")
    value = value.replace("\\", "\\\\")
    value = value.replace("{", "\\{").replace("}", "\\}")
    return value


def _escape_ass_field(value: Any) -> str:
    """Escape a single ASS style/header field (commas separate fields)."""
    text = str(value or "").replace("\r", " ").replace("\n", " ")
    return re.sub(r"[\s,]+", " ", text).strip()


def get_style_preset(name: Any) -> dict[str, Any]:
    """Return a style preset by name, falling back to ``neon``."""
    key = str(name or "").strip().lower()
    return STYLE_PRESETS.get(key, STYLE_PRESETS["neon"])


def _resolve_font_name(options: SubtitleRenderOptions) -> str:
    if options.font_name and str(options.font_name).strip():
        return _escape_ass_field(options.font_name)
    preset = options.preset
    name = str(preset.get("font_name") or preset.get("font") or "Arial").strip()
    return _escape_ass_field(name) or "Arial"


def _resolve_font_size(options: SubtitleRenderOptions) -> int:
    preset = options.preset
    if options.font_size is not None:
        size = float(options.font_size)
    else:
        base = float(preset.get("font_size", 60) or 60)
        scale = min(float(options.width) / 1080.0, float(options.height) / 1920.0)
        size = base * max(0.35, scale)
    return max(10, int(round(size)))


def _resolve_margins(options: SubtitleRenderOptions, position: str) -> tuple[int, int, int]:
    """Return safe ``(margin_left, margin_right, margin_v)`` values in pixels."""
    preset = options.preset
    width = max(1, int(options.width))
    height = max(1, int(options.height))
    scale_x = width / 1080.0
    scale_y = height / 1920.0

    left = int(round(float(preset.get("margin_left", 60) or 0) * scale_x))
    right = int(round(float(preset.get("margin_right", 70) or 0) * scale_x))
    margin_v = int(options.margin_v)

    if options.safe_zones:
        left = max(left, int(round(width * _SAFE_SIDE_LEFT)))
        right = max(right, int(round(width * _SAFE_SIDE_RIGHT)))
        safe_v_ratio = _SAFE_BOTTOM if position != "top" else _SAFE_TOP
        margin_v = max(margin_v, int(round(height * safe_v_ratio)))

    left = max(0, min(left, width // 3))
    right = max(0, min(right, width // 3))
    if left + right > int(width * 0.72):
        right = max(0, int(width * 0.72) - left)
    margin_v = max(0, min(margin_v, int(height * 0.45)))
    return left, right, margin_v


def _format_ass_timestamp(seconds: Any) -> str:
    """Format seconds as ASS ``h:mm:ss.cc`` (centiseconds, rounded)."""
    try:
        value = max(0.0, float(seconds))
    except (TypeError, ValueError):
        value = 0.0
    total_cs = int(round(value * 100.0))
    hours, remainder = divmod(total_cs, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    secs, centis = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _format_srt_timestamp(seconds: Any) -> str:
    """Format seconds as SRT ``HH:MM:SS,mmm``."""
    try:
        value = max(0.0, float(seconds))
    except (TypeError, ValueError):
        value = 0.0
    total_ms = int(round(value * 1000.0))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


# Public aliases make the formatters convenient for tests and integrations.
format_ass_timestamp = _format_ass_timestamp
format_srt_timestamp = _format_srt_timestamp


# ---------------------------------------------------------------------------
# Wrapping
# ---------------------------------------------------------------------------


def _wrap_paragraph(paragraph: str, limit: int) -> list[str]:
    """Greedy word wrap that also hard-splits over-long words."""
    limit = max(1, int(limit))
    words = paragraph.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if len(word) > limit:
            if current:
                lines.append(current)
                current = ""
            chunks = [word[i : i + limit] for i in range(0, len(word), limit)]
            if chunks:
                lines.extend(chunks[:-1])
                current = chunks[-1]
            continue
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= limit:
            current = f"{current} {word}"
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _wrap_text_lines(
    text: Any, max_chars_per_line: int, max_lines: int | None = None
) -> list[str]:
    """Wrap text into lines, preserving explicit logical line breaks."""
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    logical_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.split("\n")]
    lines: list[str] = []
    for logical in logical_lines:
        if not logical:
            continue
        lines.extend(_wrap_paragraph(logical, max_chars_per_line))
    if not lines:
        return []
    if max_lines is not None and max_lines > 0 and len(lines) > max_lines:
        # Keep every word instead of silently truncating the dialogue.  The last
        # line may become longer than the target, but the line count stays safe.
        merged = " ".join(lines[max_lines - 1 :])
        lines = lines[: max_lines - 1] + [merged]
    return lines


def wrap_text(
    text: Any, max_chars_per_line: int = 28, max_lines: int | None = 2
) -> str:
    """Wrap text for a 9:16 subtitle box and join lines with ``\\n``."""
    return "\n".join(_wrap_text_lines(text, max_chars_per_line, max_lines))


def _wrap_token_groups(
    tokens: Sequence[str], max_chars_per_line: int, max_lines: int
) -> list[list[int]]:
    """Group token indexes into wrapped lines (used by karaoke rendering)."""
    limit = max(1, int(max_chars_per_line))
    groups: list[list[int]] = []
    current: list[int] = []
    current_len = 0
    for index, token in enumerate(tokens):
        length = len(token)
        if not current:
            current = [index]
            current_len = length
            continue
        if current_len + 1 + length <= limit:
            current.append(index)
            current_len += 1 + length
        else:
            groups.append(current)
            current = [index]
            current_len = length
    if current:
        groups.append(current)
    if len(groups) > max_lines > 0:
        groups = groups[: max_lines - 1] + [
            [index for group in groups[max_lines - 1 :] for index in group]
        ]
    return groups


# ---------------------------------------------------------------------------
# Cue building
# ---------------------------------------------------------------------------


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number or number in {float("inf"), float("-inf")}:
        return default
    return number


def _coerce_options(options: Any) -> SubtitleRenderOptions:
    """Accept a real options object, a mapping, or a compatible duck type."""
    if isinstance(options, SubtitleRenderOptions):
        return options
    if options is None:
        return SubtitleRenderOptions()
    if isinstance(options, Mapping):
        data = dict(options)
    else:
        data = {}
        for model_field in dataclass_fields(SubtitleRenderOptions):
            if hasattr(options, model_field.name):
                data[model_field.name] = getattr(options, model_field.name)
    allowed = {model_field.name for model_field in dataclass_fields(SubtitleRenderOptions)}
    return SubtitleRenderOptions(**{key: value for key, value in data.items() if key in allowed})


def _edge_punctuation(text: Any) -> bool:
    return bool(re.search(r"[^\w\s]$", str(text or "").strip(), flags=re.UNICODE))


def _reconcile_punctuation(words: list[dict[str, Any]], segment_text: Any) -> None:
    """Restore sentence punctuation that whisper word tokens sometimes omit."""
    source_tokens = _tokenize(segment_text)
    if len(source_tokens) != len(words):
        return
    for word, source in zip(words, source_tokens):
        if _strip_word_punctuation(source).casefold() != _strip_word_punctuation(
            word.get("text", "")
        ).casefold():
            continue
        if _edge_punctuation(source) and not _edge_punctuation(word.get("text", "")):
            word["text"] = source


def _prepare_segment_words(
    segment: Any, clip_start: float, clip_end: float
) -> list[dict[str, Any]]:
    """Convert model words to compact clip-relative dictionaries."""
    raw_words: list[dict[str, Any]] = []
    for word in list(getattr(segment, "words", None) or []):
        text = _clean_text(getattr(word, "text", ""))
        if not text:
            continue
        start = _safe_float(getattr(word, "start", 0.0))
        end = _safe_float(getattr(word, "end", start), start)
        if end <= clip_start or start >= clip_end:
            continue
        relative_start = max(start, clip_start) - clip_start
        relative_end = min(end, clip_end) - clip_start
        if relative_end <= relative_start:
            relative_end = relative_start + 0.04
        raw_words.append(
            {"start": max(0.0, relative_start), "end": max(0.0, relative_end), "text": text}
        )

    raw_words.sort(key=lambda item: (item["start"], item["end"]))
    merged: list[dict[str, Any]] = []
    pending_prefix = ""
    for word in raw_words:
        core = _strip_word_punctuation(word["text"])
        if not core:
            if merged:
                merged[-1]["text"] = f"{merged[-1]['text']}{word['text'].strip()}"
                merged[-1]["end"] = max(merged[-1]["end"], word["end"])
            else:
                pending_prefix += word["text"].strip()
            continue
        text = f"{pending_prefix}{word['text']}" if pending_prefix else word["text"]
        pending_prefix = ""
        merged.append({"start": word["start"], "end": word["end"], "text": text})
    if pending_prefix and merged:
        merged[-1]["text"] = f"{merged[-1]['text']}{pending_prefix}"

    if merged:
        _reconcile_punctuation(merged, getattr(segment, "text", ""))
    return merged


def _fallback_words(segment: Any, clip_start: float, clip_end: float) -> list[dict[str, Any]]:
    """Create plausible word timings when a segment has no word timestamps."""
    tokens = _tokenize(getattr(segment, "text", ""))
    if not tokens:
        return []
    segment_start = _safe_float(getattr(segment, "start", 0.0))
    segment_end = _safe_float(getattr(segment, "end", segment_start), segment_start)
    start = max(segment_start, clip_start) - clip_start
    end = min(segment_end, clip_end) - clip_start
    if end <= start:
        return []
    duration = end - start
    weights = [max(1, len(token)) for token in tokens]
    total_weight = float(sum(weights))
    words: list[dict[str, Any]] = []
    cursor = start
    for index, (token, weight) in enumerate(zip(tokens, weights)):
        if index == len(tokens) - 1:
            word_end = end
        else:
            word_end = cursor + duration * (weight / total_weight)
        if word_end <= cursor:
            word_end = min(end, cursor + 0.04)
        if word_end <= cursor:
            word_end = cursor + 0.04
        words.append({"start": cursor, "end": word_end, "text": token})
        cursor = word_end
    return words


def _segment_words(
    segment: Any,
    clip_start: float,
    clip_end: float,
    skip_ranges: Sequence[tuple[float, float]] = (),
) -> list[dict[str, Any]]:
    words = _prepare_segment_words(segment, clip_start, clip_end)
    if not words:
        words = _fallback_words(segment, clip_start, clip_end)
    if skip_ranges:
        words = [
            word
            for word in words
            if not any(
                start <= (word["start"] + word["end"]) / 2.0 <= end
                for start, end in skip_ranges
            )
        ]
    return words


def _group_words(
    words: Sequence[dict[str, Any]], options: SubtitleRenderOptions
) -> list[list[dict[str, Any]]]:
    """Split a word stream into readable 1-2 line cue groups."""
    if not words:
        return []
    max_chars = max(options.max_chars_per_line, options.max_chars_per_line * options.max_lines)
    sentence_break_min = max(8, int(max_chars * 0.18))
    clause_break_min = max(10, int(max_chars * 0.72))

    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_chars = 0

    def flush() -> None:
        nonlocal current, current_chars
        if current:
            groups.append(current)
            current = []
            current_chars = 0

    for word in words:
        text = _clean_text(word.get("text", ""))
        if not text:
            continue
        if current:
            previous = current[-1]
            gap = _safe_float(word.get("start")) - _safe_float(previous.get("end"))
            if gap > options.max_gap:
                flush()
            else:
                projected = current_chars + 1 + len(text)
                duration = _safe_float(word.get("end")) - _safe_float(current[0].get("start"))
                if projected > max_chars and len(current) >= 1:
                    flush()
                elif duration > options.max_duration and len(current) >= 2:
                    flush()

        current.append({"start": word["start"], "end": word["end"], "text": text})
        current_chars = (
            current_chars + (1 if current_chars else 0) + len(text)
        )
        if _ends_sentence(text) and current_chars >= sentence_break_min:
            flush()
        elif _ends_clause(text) and current_chars >= clause_break_min:
            flush()

    flush()
    return groups


def _cue_from_group(
    group: Sequence[dict[str, Any]],
    options: SubtitleRenderOptions,
    speaker: str = "",
) -> SubtitleCue | None:
    if not group:
        return None
    start = max(0.0, _safe_float(group[0].get("start")))
    end = _safe_float(group[-1].get("end"), start)
    if end <= start:
        end = start + 0.04
    text = _clean_text(" ".join(str(word.get("text", "")) for word in group))
    if not text:
        return None
    if options.uppercase:
        text = text.upper()
    words: list[dict[str, Any]] = []
    for word in group:
        word_text = _clean_text(word.get("text", ""))
        if not word_text:
            continue
        word_start = max(0.0, _safe_float(word.get("start"), start))
        word_end = max(word_start, _safe_float(word.get("end"), word_start))
        words.append(
            {
                "start": word_start,
                "end": word_end,
                "text": word_text.upper() if options.uppercase else word_text,
            }
        )
    return SubtitleCue(start=start, end=end, text=text, words=words, speaker=speaker)


def _enforce_non_overlap(
    cues: Iterable[SubtitleCue], clip_duration: float, min_duration: float
) -> list[SubtitleCue]:
    """Sort, clamp and remove timing overlaps (strictly non-overlapping)."""
    ordered = sorted(
        cues, key=lambda cue: (_safe_float(cue.start), _safe_float(cue.end))
    )
    result: list[SubtitleCue] = []
    for cue in ordered:
        start = max(0.0, min(clip_duration, _safe_float(cue.start)))
        end = max(0.0, min(clip_duration, _safe_float(cue.end, start)))
        if end - start < 0.01:
            continue
        if result and start < result[-1].end - 1e-9:
            start = result[-1].end
            if end - start < 0.01:
                continue
        cue.start = start
        cue.end = end
        result.append(cue)

    for index, cue in enumerate(result):
        if cue.end - cue.start >= min_duration:
            continue
        limit = result[index + 1].start if index + 1 < len(result) else clip_duration
        target = min(cue.start + min_duration, limit, clip_duration)
        if target > cue.end:
            cue.end = target

    for cue in result:
        clamped_words: list[dict[str, Any]] = []
        for word in cue.words:
            word_start = max(cue.start, min(cue.end, _safe_float(word.get("start"))))
            word_end = max(word_start, min(cue.end, _safe_float(word.get("end"), word_start)))
            clamped_words.append(
                {
                    "start": word_start,
                    "end": word_end,
                    "text": str(word.get("text", "")),
                }
            )
        cue.words = clamped_words
    return result


def build_cues(
    transcription: Any,
    clip_start: float,
    clip_end: float,
    options: SubtitleRenderOptions | Mapping[str, Any] | None = None,
    *,
    skip_ranges: Sequence[tuple[float, float]] = (),
) -> list[SubtitleCue]:
    """Build clip-relative, non-overlapping subtitle cues.

    Word timestamps are preferred.  Segments without words are split
    proportionally by token length across their visible interval.  Long
    segments are split at punctuation and at the configured line-length limit.

    ``skip_ranges`` contains clip-relative spans that will be removed from the
    export (for example filler words); words inside them are omitted from the
    generated cues.
    """
    options = _coerce_options(options)
    if transcription is None:
        return []
    segments = getattr(transcription, "segments", None)
    if segments is None and isinstance(transcription, (list, tuple)):
        segments = transcription
    if not segments:
        return []

    clip_start_f = max(0.0, _safe_float(clip_start))
    clip_end_f = _safe_float(clip_end, clip_start_f)
    if clip_end_f <= clip_start_f:
        return []
    clip_duration = clip_end_f - clip_start_f

    ordered_segments = sorted(
        list(segments), key=lambda segment: _safe_float(getattr(segment, "start", 0.0))
    )
    cues: list[SubtitleCue] = []
    for segment in ordered_segments:
        words = _segment_words(segment, clip_start_f, clip_end_f, skip_ranges)
        if not words:
            continue
        speaker = str(getattr(segment, "speaker", "") or "").strip()
        for group in _group_words(words, options):
            cue = _cue_from_group(group, options, speaker=speaker)
            if cue is not None:
                cues.append(cue)

    result = _enforce_non_overlap(cues, clip_duration, options.min_duration)
    for cue in result:
        cue.words = [SubtitleWord.from_value(word) for word in cue.words]
    return result


# ---------------------------------------------------------------------------
# Position selection
# ---------------------------------------------------------------------------


def _sample_time(sample: Any) -> float:
    if isinstance(sample, Mapping):
        return _safe_float(sample.get("time"))
    return _safe_float(getattr(sample, "time", 0.0))


def _sample_faces(sample: Any) -> list[Any]:
    if isinstance(sample, Mapping):
        faces = sample.get("faces") or []
    else:
        faces = getattr(sample, "faces", None) or []
    return list(faces)


def _face_value(face: Any, key: str, default: float = 0.0) -> float:
    if isinstance(face, Mapping):
        return _safe_float(face.get(key), default)
    return _safe_float(getattr(face, key, default), default)


def choose_position(
    cues: Sequence[SubtitleCue] | None,
    frame_samples: Sequence[FrameSample] | None,
    options: SubtitleRenderOptions | Mapping[str, Any] | None,
    clip_start: float,
    clip_end: float,
) -> str:
    """Choose ``bottom`` or ``top`` from face boxes in the clip's time range.

    An explicit ``options.position`` always wins.  With ``auto`` the default is
    the bottom; if a sufficiently large, confident face intersects the lower
    subtitle band (including the TikTok UI safe margin) the cue moves to the
    top.  ``cues`` is accepted for API symmetry and future per-cue logic.
    """
    options = _coerce_options(options)
    if options.position in {"top", "bottom"}:
        return options.position

    clip_start_f = max(0.0, _safe_float(clip_start))
    clip_end_f = _safe_float(clip_end, clip_start_f)
    samples = list(frame_samples or [])
    if not samples:
        return "bottom"

    relevant = [
        sample
        for sample in samples
        if clip_start_f - 1e-6 <= _sample_time(sample) <= clip_end_f + 1e-6
    ]
    if not relevant:
        return "bottom"

    font_size = _resolve_font_size(options)
    line_height = font_size * 1.24
    text_height = line_height * max(1, options.max_lines)
    margin_left, margin_right, margin_v = _resolve_margins(options, "bottom")
    width = max(1, options.width)
    height = max(1, options.height)
    band_top = max(0.0, (height - margin_v - text_height) / height - 0.01)
    band_bottom = min(1.0, (height - margin_v) / height)
    text_left = margin_left / width
    text_right = 1.0 - (margin_right / width)

    for sample in relevant:
        for face in _sample_faces(sample):
            confidence = _face_value(face, "confidence", 0.5)
            if confidence < 0.3:
                continue
            face_x = _face_value(face, "x", 0.0)
            face_y = _face_value(face, "y", 0.0)
            face_w = max(0.0, _face_value(face, "w", 0.0))
            face_h = max(0.0, _face_value(face, "h", 0.0))
            if face_w * face_h < 0.001:
                continue
            face_top = max(0.0, face_y)
            face_bottom = min(1.0, face_y + face_h)
            face_left = max(0.0, face_x)
            face_right = min(1.0, face_x + face_w)
            vertical_overlap = face_bottom > band_top and face_top < band_bottom
            horizontal_overlap = face_right > text_left and face_left < text_right
            if vertical_overlap and horizontal_overlap:
                return "top"
    return "bottom"


# ---------------------------------------------------------------------------
# Preview helper
# ---------------------------------------------------------------------------


def preview_cues(
    transcription: Any,
    clip_start: float,
    clip_end: float,
    options: SubtitleRenderOptions | Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return JSON/Qt-friendly cue dictionaries with clip-relative times."""
    options = _coerce_options(options)
    cues = build_cues(transcription, clip_start, clip_end, options)
    preview: list[dict[str, Any]] = []
    for cue in cues:
        preview.append(
            {
                "start": float(cue.start),
                "end": float(cue.end),
                "text": cue.text,
                "words": [_word_to_dict(word) for word in cue.words],
            }
        )
    return preview


# ---------------------------------------------------------------------------
# ASS rendering
# ---------------------------------------------------------------------------

_STYLE_NAME = "Default"
_ASS_STYLE_FORMAT = (
    "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
    "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
    "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
    "MarginL, MarginR, MarginV, Encoding"
)
_ASS_EVENT_FORMAT = (
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
    "Effect, Text"
)


def _cue_plain_text(cue: SubtitleCue) -> str:
    text = str(cue.text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        text = _clean_text(" ".join(str(word.get("text", "")) for word in cue.words))
    return text


def _keyword_case_detection(options: SubtitleRenderOptions) -> bool:
    # When the whole cue is forced uppercase, "ALL CAPS" is no longer a signal.
    return not options.uppercase


def _highlight_line(
    line: str, options: SubtitleRenderOptions, preset: Mapping[str, Any]
) -> str:
    """Escape one line and wrap keywords in ASS colour overrides."""
    primary = _ass_override_colour(preset.get("primary_color", "#FFFFFF"))
    highlight = _ass_override_colour(preset.get("highlight_color", "#C4B5FD"))
    case_emphasis = _keyword_case_detection(options)
    output: list[str] = []
    for piece in re.split(r"(\s+)", line):
        if not piece:
            continue
        if piece.isspace():
            output.append(piece)
            continue
        is_keyword = options.highlight_keywords and _is_keyword_token(
            piece, case_emphasis=case_emphasis
        )
        shown = piece.upper() if options.uppercase else piece
        escaped = _escape_ass_text(shown)
        if is_keyword:
            output.append(f"{{\\1c{highlight}}}{escaped}{{\\1c{primary}}}")
        else:
            output.append(escaped)
    return "".join(output)


def _fade_prefix(options: SubtitleRenderOptions, preset: Mapping[str, Any]) -> str:
    fade = options.fade_ms
    if fade is None:
        fade = int(preset.get("fade_ms", 180) or 0)
    if fade <= 0:
        return ""
    return f"{{\\fad({int(fade)},{int(fade)})}}"


def _plain_ass_text(
    cue: SubtitleCue, options: SubtitleRenderOptions, preset: Mapping[str, Any]
) -> str:
    lines = _wrap_text_lines(
        _cue_plain_text(cue), options.max_chars_per_line, options.max_lines
    )
    if not lines:
        return ""
    formatted = [_highlight_line(line, options, preset) for line in lines]
    return "\\N".join(formatted)


def _pseudo_words(cue: SubtitleCue) -> list[dict[str, Any]]:
    """Evenly distribute cue duration across tokens when no words exist."""
    tokens = _tokenize(_cue_plain_text(cue))
    if not tokens:
        return []
    start = max(0.0, _safe_float(cue.start))
    end = max(start, _safe_float(cue.end, start))
    duration = max(0.01, end - start)
    weights = [max(1, len(token)) for token in tokens]
    total = float(sum(weights))
    words: list[dict[str, Any]] = []
    cursor = start
    for index, (token, weight) in enumerate(zip(tokens, weights)):
        if index == len(tokens) - 1:
            word_end = end
        else:
            word_end = cursor + duration * (weight / total)
        if word_end <= cursor:
            word_end = min(end, cursor + 0.02)
        if word_end <= cursor:
            word_end = cursor + 0.02
        words.append({"start": cursor, "end": word_end, "text": token})
        cursor = word_end
    return words


def _karaoke_words(cue: SubtitleCue) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for word in cue.words:
        data = _word_to_dict(word)
        text = _clean_text(data.get("text", ""))
        if not text:
            continue
        words.append(
            {
                "start": max(_safe_float(cue.start), _safe_float(data.get("start"))),
                "end": max(
                    _safe_float(cue.start), _safe_float(data.get("end"), _safe_float(data.get("start")))
                ),
                "text": text,
            }
        )
    if not words:
        return _pseudo_words(cue)
    words.sort(key=lambda item: (item["start"], item["end"]))
    return words


def _karaoke_ass_text(
    cue: SubtitleCue, options: SubtitleRenderOptions, preset: Mapping[str, Any]
) -> str:
    """Build word-level ``\\k`` timing for a cue."""
    words = _karaoke_words(cue)
    if not words:
        return ""
    cue_start = max(0.0, _safe_float(cue.start))
    cue_end = max(cue_start, _safe_float(cue.end, cue_start))
    if cue_end <= cue_start:
        cue_end = cue_start + 0.01

    for index, word in enumerate(words):
        start = max(cue_start, min(cue_end, _safe_float(word.get("start"), cue_start)))
        if index and start < words[index - 1]["start"]:
            start = words[index - 1]["start"]
        word["start"] = start
        word["end"] = max(start, min(cue_end, _safe_float(word.get("end"), start)))

    display_tokens = [
        word["text"].upper() if options.uppercase else word["text"] for word in words
    ]
    groups = _wrap_token_groups(
        display_tokens, options.max_chars_per_line, options.max_lines
    )
    group_for_index: dict[int, int] = {}
    for group_index, group in enumerate(groups):
        for token_index in group:
            group_for_index[token_index] = group_index

    highlight = _ass_override_colour(preset.get("highlight_color", "#C4B5FD"))
    primary = _ass_override_colour(preset.get("primary_color", "#FFFFFF"))
    case_emphasis = _keyword_case_detection(options)

    pieces: list[str] = []
    lead = max(0.0, words[0]["start"] - cue_start) if words else 0.0
    if lead >= 0.005:
        pieces.append(f"{{\\k{max(1, int(round(lead * 100)))}}}")

    previous_group = -1
    for index, word in enumerate(words):
        group_index = group_for_index.get(index, previous_group)
        if index:
            if group_index != previous_group:
                pieces.append("\\N")
            else:
                pieces.append(" ")
        previous_group = group_index

        word_start = word["start"]
        if index + 1 < len(words):
            next_start = words[index + 1]["start"]
        else:
            next_start = cue_end
        duration_cs = max(1, int(round(max(0.01, next_start - word_start) * 100)))

        is_keyword = options.highlight_keywords and _is_keyword_token(
            word["text"], case_emphasis=case_emphasis
        )
        tag = f"{{\\k{duration_cs}"
        if is_keyword:
            tag += f"\\1c{highlight}"
        tag += "}"
        shown = word["text"].upper() if options.uppercase else word["text"]
        pieces.append(f"{tag}{_escape_ass_text(shown)}")
        if is_keyword:
            pieces.append(f"{{\\1c{primary}}}")

    return "".join(pieces)


def _ass_style_values(
    options: SubtitleRenderOptions, position: str
) -> dict[str, Any]:
    preset = options.preset
    font_size = _resolve_font_size(options)
    margin_left, margin_right, margin_v = _resolve_margins(options, position)
    border_style = int(preset.get("border_style", 1) or 1)
    if border_style not in {1, 3}:
        border_style = 1
    outline = options.outline if options.outline is not None else preset.get("outline", 2)
    shadow = options.shadow if options.shadow is not None else preset.get("shadow", 1)
    back_alpha = int(preset.get("back_alpha", 0x80) or 0)
    return {
        "Name": _STYLE_NAME,
        "Fontname": _resolve_font_name(options),
        "Fontsize": font_size,
        "PrimaryColour": _ass_colour(preset.get("primary_color", "#FFFFFF")),
        "SecondaryColour": _ass_colour(preset.get("secondary_color", "#C4B5FD")),
        "OutlineColour": _ass_colour(preset.get("outline_color", "#000000")),
        "BackColour": _ass_colour(preset.get("back_color", "#000000"), back_alpha),
        "Bold": -1 if preset.get("bold") else 0,
        "Italic": -1 if preset.get("italic") else 0,
        "Underline": 0,
        "StrikeOut": 0,
        "ScaleX": 100,
        "ScaleY": 100,
        "Spacing": int(preset.get("spacing", 0) or 0),
        "Angle": 0,
        "BorderStyle": border_style,
        "Outline": int(outline),
        "Shadow": int(shadow),
        "Alignment": 8 if position == "top" else 2,
        "MarginL": margin_left,
        "MarginR": margin_right,
        "MarginV": margin_v,
        "Encoding": 1,
    }


def _ass_style_line(values: Mapping[str, Any]) -> str:
    order = [
        "Name",
        "Fontname",
        "Fontsize",
        "PrimaryColour",
        "SecondaryColour",
        "OutlineColour",
        "BackColour",
        "Bold",
        "Italic",
        "Underline",
        "StrikeOut",
        "ScaleX",
        "ScaleY",
        "Spacing",
        "Angle",
        "BorderStyle",
        "Outline",
        "Shadow",
        "Alignment",
        "MarginL",
        "MarginR",
        "MarginV",
        "Encoding",
    ]
    return "Style: " + ",".join(str(values.get(key, "")) for key in order)


def render_ass(
    cues: Sequence[SubtitleCue],
    output_path: str | Path,
    options: SubtitleRenderOptions | Mapping[str, Any] | None = None,
    position: str = "bottom",
    title: str = "",
) -> Path:
    """Write a valid Advanced SubStation Alpha v4.00+ file."""
    options = _coerce_options(options)
    resolved_position = str(position or "").strip().lower()
    if resolved_position not in {"top", "bottom"}:
        resolved_position = (
            options.position if options.position in {"top", "bottom"} else "bottom"
        )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    style_values = _ass_style_values(options, resolved_position)
    preset = options.preset
    fonts = preset.get("font_names") or [style_values["Fontname"]]
    font_comment = ", ".join(str(name) for name in fonts)
    header_title = _escape_ass_field(title) or "DrearCut AI"

    lines: list[str] = [
        "[Script Info]",
        "; Generated by DrearCut AI",
        f"; Font fallbacks: {font_comment}",
        f"Title: {header_title}",
        "ScriptType: v4.00+",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        f"PlayResX: {options.width}",
        f"PlayResY: {options.height}",
        "",
        "[V4+ Styles]",
        _ASS_STYLE_FORMAT,
        _ass_style_line(style_values),
        "",
        "[Events]",
        _ASS_EVENT_FORMAT,
    ]

    fade_prefix = _fade_prefix(options, preset)
    ordered = sorted(
        list(cues or []), key=lambda cue: (_safe_float(cue.start), _safe_float(cue.end))
    )
    for cue in ordered:
        start = max(0.0, _safe_float(cue.start))
        end = _safe_float(cue.end, start)
        if end <= start:
            continue
        if options.karaoke:
            body = _karaoke_ass_text(cue, options, preset)
        else:
            body = _plain_ass_text(cue, options, preset)
        if not body:
            continue
        speaker_prefix = (
            f"{_escape_ass_text(cue.speaker)}: "
            if options.speaker_labels and cue.speaker
            else ""
        )
        dialogue_text = f"{fade_prefix}{speaker_prefix}{body}"
        lines.append(
            f"Dialogue: 0,{_format_ass_timestamp(start)},"
            f"{_format_ass_timestamp(end)},{_STYLE_NAME},,0,0,0,,{dialogue_text}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# SRT rendering
# ---------------------------------------------------------------------------


def _srt_cue_text(cue: SubtitleCue, include_speaker: bool = True) -> str:
    text = str(cue.text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        text = " ".join(str(word.get("text", "")) for word in cue.words)
    if include_speaker and cue.speaker and not text.lstrip().startswith(cue.speaker):
        text = f"{cue.speaker}: {text}"
    clean_lines = []
    for line in text.split("\n"):
        normalised = re.sub(r"[ \t]+", " ", line).strip()
        if normalised:
            clean_lines.append(normalised)
    return "\n".join(clean_lines)


def render_srt(
    cues: Sequence[SubtitleCue],
    output_path: str | Path,
    *,
    include_speakers: bool = True,
) -> Path:
    """Write a UTF-8 SubRip file using clip-relative cue times."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        list(cues or []), key=lambda cue: (_safe_float(cue.start), _safe_float(cue.end))
    )
    blocks: list[str] = []
    index = 1
    for cue in ordered:
        start = max(0.0, _safe_float(cue.start))
        end = _safe_float(cue.end, start)
        if end <= start:
            continue
        text = _srt_cue_text(cue, include_speaker=include_speakers)
        if not text:
            continue
        blocks.append(
            f"{index}\n{_format_srt_timestamp(start)} --> "
            f"{_format_srt_timestamp(end)}\n{text}"
        )
        index += 1
    content = "\n\n".join(blocks)
    if content:
        content += "\n"
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# High-level helper
# ---------------------------------------------------------------------------


def build_subtitles(
    transcription: Any,
    clip_start: float,
    clip_end: float,
    output_path: str | Path,
    options: SubtitleRenderOptions | Mapping[str, Any] | None = None,
    frame_samples: Sequence[FrameSample] | None = None,
    fmt: str = "ass",
) -> Path:
    """Build cues, select a safe position and write ASS or SRT subtitles."""
    options = _coerce_options(options)
    format_name = str(fmt or "ass").strip().lower().lstrip(".")
    if format_name not in {"ass", "srt"}:
        raise ValueError(f"Unsupported subtitle format: {fmt!r}")
    cues = build_cues(transcription, clip_start, clip_end, options)
    position = choose_position(cues, frame_samples, options, clip_start, clip_end)
    if format_name == "srt":
        return render_srt(cues, output_path)
    return render_ass(cues, output_path, options, position=position)
