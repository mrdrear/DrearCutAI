"""Pause and filler-word cleanup for clip exports.

The cleanup pilot detects long silences from the audio timeline and filler
words from word-level transcription timings, then builds a list of kept
clip-relative ranges.  The exporter renders only those ranges and remaps
subtitle cues onto the shortened timeline.

Nothing is removed destructively: the original source video is never modified
and the cleanup choice is stored on the clip as a small JSON configuration.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .subtitles import SubtitleCue

log = logging.getLogger(__name__)

# Conservative filler lexicon.  Every match is shown to the user before the
# export, so ambiguous words such as "значит" can be unchecked by disabling
# filler removal for the clip.
_SINGLE_FILLERS = {
    "э",
    "ээ",
    "эээ",
    "эм",
    "эмм",
    "мм",
    "ммм",
    "аа",
    "ааа",
    "ну",
    "вот",
    "типа",
    "короче",
    "значит",
    "собственно",
}
_MULTI_FILLERS = {
    ("как", "бы"),
    ("ну", "вот"),
    ("так", "сказать"),
}

_PUNCT_EDGE = re.compile(r"^[^\w]+|[^\w]+$", flags=re.UNICODE)


@dataclass
class CleanupConfig:
    """User choice for automatic cleanup, stored as JSON on the clip."""

    remove_silences: bool = True
    remove_fillers: bool = True
    min_silence: float = 0.6
    silence_padding: float = 0.12
    filler_padding: float = 0.03

    def __post_init__(self) -> None:
        self.remove_silences = bool(self.remove_silences)
        self.remove_fillers = bool(self.remove_fillers)
        try:
            self.min_silence = max(0.25, min(5.0, float(self.min_silence)))
        except (TypeError, ValueError):
            self.min_silence = 0.6
        try:
            self.silence_padding = max(0.0, min(2.0, float(self.silence_padding)))
        except (TypeError, ValueError):
            self.silence_padding = 0.12
        try:
            self.filler_padding = max(0.0, min(0.5, float(self.filler_padding)))
        except (TypeError, ValueError):
            self.filler_padding = 0.03

    @property
    def enabled(self) -> bool:
        return self.remove_silences or self.remove_fillers

    def to_dict(self) -> dict[str, Any]:
        return {
            "remove_silences": self.remove_silences,
            "remove_fillers": self.remove_fillers,
            "min_silence": round(self.min_silence, 2),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "CleanupConfig | None":
        if not isinstance(data, Mapping):
            return None
        config = cls(
            remove_silences=bool(data.get("remove_silences", True)),
            remove_fillers=bool(data.get("remove_fillers", True)),
            min_silence=data.get("min_silence", 0.6),
        )
        return config if config.enabled else None


@dataclass
class CleanupSpan:
    """A clip-relative range that will be cut from the export."""

    start: float
    end: float
    kind: str = "silence"  # silence | filler
    label: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, float(self.end) - float(self.start))

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(float(self.start), 3),
            "end": round(float(self.end), 3),
            "kind": self.kind,
            "label": self.label,
        }


@dataclass
class CleanupPlan:
    """Result of analysing one clip for removable pauses and fillers."""

    duration: float
    spans: list[CleanupSpan] = field(default_factory=list)
    keep_spans: list[tuple[float, float]] = field(default_factory=list)
    effective_duration: float = 0.0
    pause_count: int = 0
    filler_count: int = 0
    filler_labels: list[str] = field(default_factory=list)

    @property
    def removed_seconds(self) -> float:
        return max(0.0, self.duration - self.effective_duration)

    @property
    def has_cuts(self) -> bool:
        return bool(self.spans) and self.removed_seconds >= 0.05

    @property
    def filler_ranges(self) -> list[tuple[float, float]]:
        return [
            (span.start, span.end)
            for span in self.spans
            if span.kind == "filler" and span.duration > 0.01
        ]


def cleanup_config_from_json(raw: Any) -> CleanupConfig | None:
    """Parse the per-clip JSON value, returning ``None`` for disabled state."""
    if raw is None or raw == "" or raw == {}:
        return None
    if isinstance(raw, Mapping):
        data = raw
    else:
        try:
            data = json.loads(str(raw))
        except (TypeError, ValueError):
            log.debug("Ignoring invalid cleanup config: %r", raw)
            return None
    return CleanupConfig.from_dict(data if isinstance(data, Mapping) else None)


def cleanup_config_to_json(config: CleanupConfig | None) -> str:
    if config is None or not config.enabled:
        return ""
    return json.dumps(config.to_dict(), ensure_ascii=False)


def normalise_word(text: Any) -> str:
    """Lowercase a word and strip surrounding punctuation."""
    value = str(text or "").casefold().replace("ё", "е")
    return _PUNCT_EDGE.sub("", value).strip()


def _clip_relative(value: float, clip_start: float) -> float:
    return max(0.0, float(value) - float(clip_start))


def _word_list(transcription: Any, clip_start: float, clip_end: float) -> list[list[Any]]:
    """Return transcript words grouped per segment and clipped to the range."""
    segments = getattr(transcription, "segments", None) or []
    groups: list[list[Any]] = []
    for segment in segments:
        words = []
        for word in getattr(segment, "words", None) or []:
            start = float(getattr(word, "start", 0.0) or 0.0)
            end = float(getattr(word, "end", start) or start)
            if end <= clip_start or start >= clip_end:
                continue
            if not str(getattr(word, "text", "") or "").strip():
                continue
            words.append(word)
        if words:
            groups.append(words)
    groups.sort(key=lambda group: float(getattr(group[0], "start", 0.0) or 0.0))
    return groups


def detect_filler_spans(
    transcription: Any,
    clip_start: float,
    clip_end: float,
    *,
    padding: float = 0.03,
) -> list[CleanupSpan]:
    spans: list[CleanupSpan] = []
    for words in _word_list(transcription, clip_start, clip_end):
        index = 0
        while index < len(words):
            match: list[Any] = []
            if index + 1 < len(words):
                pair = (
                    normalise_word(getattr(words[index], "text", "")),
                    normalise_word(getattr(words[index + 1], "text", "")),
                )
                if pair in _MULTI_FILLERS:
                    match = [words[index], words[index + 1]]
            if not match and normalise_word(getattr(words[index], "text", "")) in _SINGLE_FILLERS:
                match = [words[index]]
            if not match:
                index += 1
                continue
            start = max(float(getattr(match[0], "start", 0.0) or 0.0), clip_start)
            end = min(
                float(getattr(match[-1], "end", start) or start) + padding,
                clip_end,
            )
            start = max(clip_start, start - padding)
            if end - start >= 0.06:
                label = " ".join(
                    str(getattr(word, "text", "") or "").strip() for word in match
                ).strip()
                spans.append(
                    CleanupSpan(
                        start=_clip_relative(start, clip_start),
                        end=_clip_relative(end, clip_start),
                        kind="filler",
                        label=label,
                    )
                )
            index += len(match)
    return spans


def detect_silence_spans(
    audio_events: Iterable[Any],
    clip_start: float,
    clip_end: float,
    *,
    min_silence: float = 0.6,
    padding: float = 0.12,
) -> list[CleanupSpan]:
    duration = max(0.0, float(clip_end) - float(clip_start))
    spans: list[CleanupSpan] = []
    for event in audio_events or []:
        if str(getattr(event, "kind", "") or "") != "silence":
            continue
        start = max(float(getattr(event, "start", 0.0) or 0.0), clip_start)
        end = min(float(getattr(event, "end", start) or start), clip_end)
        if end - start < min_silence:
            continue
        rel_start = _clip_relative(start, clip_start)
        rel_end = _clip_relative(end, clip_start)
        # Keep a short natural buffer around speech, but trim pauses that touch
        # the clip edges completely.
        if rel_start > 0.001:
            rel_start = min(rel_start + padding, rel_end)
        if rel_end < duration - 0.001:
            rel_end = max(rel_end - padding, rel_start)
        if rel_end - rel_start >= 0.1:
            spans.append(CleanupSpan(start=rel_start, end=rel_end, kind="silence"))
    return spans


def merge_spans(
    spans: Iterable[CleanupSpan], *, gap: float = 0.06
) -> list[CleanupSpan]:
    """Merge overlapping or nearly touching spans, preserving filler labels."""
    ordered = sorted(
        (span for span in spans if span.duration > 0.0),
        key=lambda span: (span.start, span.end),
    )
    merged: list[CleanupSpan] = []
    for span in ordered:
        if merged and span.start <= merged[-1].end + gap:
            previous = merged[-1]
            kinds = {previous.kind, span.kind}
            labels = [
                label
                for label in (previous.label, span.label)
                if label
            ]
            merged[-1] = CleanupSpan(
                start=previous.start,
                end=max(previous.end, span.end),
                kind="filler" if "filler" in kinds else "silence",
                label=", ".join(dict.fromkeys(labels)),
            )
        else:
            merged.append(
                CleanupSpan(
                    start=span.start,
                    end=span.end,
                    kind=span.kind,
                    label=span.label,
                )
            )
    return merged


def build_keep_spans(
    spans: Iterable[CleanupSpan],
    duration: float,
    *,
    min_keep: float = 0.12,
    min_output: float = 1.5,
) -> list[tuple[float, float]]:
    """Turn removed spans into kept ranges of at least ``min_keep`` seconds."""
    duration = max(0.0, float(duration))
    if duration <= min_output:
        return [(0.0, duration)] if duration > 0 else []
    ordered = merge_spans(spans)
    kept: list[tuple[float, float]] = []
    cursor = 0.0
    for span in ordered:
        start = max(0.0, min(duration, float(span.start)))
        end = max(start, min(duration, float(span.end)))
        if start - cursor >= min_keep:
            kept.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor >= min_keep:
        kept.append((cursor, duration))

    if not kept:
        kept = [(0.0, duration)]
    output = sum(end - start for start, end in kept)
    if output < min_output and len(kept) > 1:
        # Remove the shortest intervals until enough speech remains.
        while len(kept) > 1 and output < min_output:
            shortest = min(
                range(len(kept)), key=lambda index: kept[index][1] - kept[index][0]
            )
            start, end = kept.pop(shortest)
            output -= end - start
        if len(kept) == 1 and output < min_output:
            kept = [(0.0, duration)]
            return kept
    return kept


def kept_duration(keep_spans: Sequence[tuple[float, float]]) -> float:
    return max(0.0, sum(max(0.0, end - start) for start, end in keep_spans))


def plan_clip_cleanup(
    transcription: Any,
    audio_events: Iterable[Any],
    clip_start: float,
    clip_end: float,
    config: CleanupConfig | None,
) -> CleanupPlan | None:
    """Plan pause and filler removal for a clip, or ``None`` when disabled."""
    if config is None or not config.enabled:
        return None
    clip_start = max(0.0, float(clip_start))
    clip_end = max(clip_start, float(clip_end))
    duration = clip_end - clip_start
    if duration <= 0.2:
        return None

    spans: list[CleanupSpan] = []
    if config.remove_silences:
        spans.extend(
            detect_silence_spans(
                audio_events,
                clip_start,
                clip_end,
                min_silence=config.min_silence,
                padding=config.silence_padding,
            )
        )
    if config.remove_fillers:
        spans.extend(
            detect_filler_spans(
                transcription,
                clip_start,
                clip_end,
                padding=config.filler_padding,
            )
        )

    merged = merge_spans(spans)
    keep = build_keep_spans(merged, duration)
    effective = kept_duration(keep)
    fillers = [span for span in merged if span.kind == "filler"]
    labels: list[str] = []
    for span in fillers:
        for label in span.label.split(", "):
            label = label.strip()
            if label and label not in labels:
                labels.append(label)
    return CleanupPlan(
        duration=duration,
        spans=merged,
        keep_spans=keep,
        effective_duration=effective,
        pause_count=sum(1 for span in merged if span.kind == "silence"),
        filler_count=len(fillers),
        filler_labels=labels,
    )


def remap_time(value: float, keep_spans: Sequence[tuple[float, float]]) -> float:
    """Map a time from the original clip timeline onto the shortened timeline."""
    if not keep_spans:
        return max(0.0, float(value))
    try:
        time_value = max(0.0, float(value))
    except (TypeError, ValueError):
        time_value = 0.0
    result = 0.0
    for start, end in keep_spans:
        if time_value < start:
            return result
        if time_value <= end:
            return result + (time_value - start)
        result += max(0.0, end - start)
    return result


def remap_cues(
    cues: Sequence[SubtitleCue], keep_spans: Sequence[tuple[float, float]]
) -> list[SubtitleCue]:
    """Shift cues onto the shortened timeline and drop fully removed cues."""
    if not keep_spans:
        return list(cues or [])
    output: list[SubtitleCue] = []
    for cue in sorted(cues or [], key=lambda item: (item.start, item.end)):
        start = remap_time(cue.start, keep_spans)
        end = remap_time(cue.end, keep_spans)
        if output and start < output[-1].end:
            start = output[-1].end
        if end - start < 0.05:
            continue
        words = []
        for word in cue.words:
            word_start = remap_time(float(word.get("start", 0.0)), keep_spans)
            word_end = remap_time(float(word.get("end", 0.0)), keep_spans)
            word_start = max(start, min(end, word_start))
            word_end = max(word_start, min(end, word_end))
            if word_end - word_start < 0.02:
                continue
            words.append(
                {
                    "start": word_start,
                    "end": word_end,
                    "text": str(word.get("text", "") or ""),
                }
            )
        output.append(
            SubtitleCue(
                start=start,
                end=end,
                text=cue.text,
                words=words,
                speaker=getattr(cue, "speaker", ""),
            )
        )
    return output


def point_in_ranges(
    value: float, ranges: Sequence[tuple[float, float]]
) -> bool:
    for start, end in ranges:
        if start <= value <= end:
            return True
    return False
