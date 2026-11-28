"""Read, write and shift edited subtitle tracks.

Edited tracks are stored as clip-relative SRT files inside the application
cache.  The exporter treats such a file as the source of truth for a clip,
while SRT and ASS files can also be imported and exported by the subtitle
editor.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

from .models import clamp
from .subtitles import SubtitleCue, SubtitleRenderOptions, render_ass, render_srt
from ..paths import cache_dir

_SRT_LINE = re.compile(
    r"^\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*-->\s*"
    r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[,.](\d{1,3})"
)
_ASS_TIME = re.compile(r"^\s*(\d+):(\d{1,2}):(\d{1,2})[.,](\d{1,2})\s*$")
_ASS_TAG = re.compile(r"\{[^}]*\}")


def _seconds(hours: str | None, minutes: str, seconds: str, fraction: str) -> float:
    millis = int((fraction or "0").ljust(3, "0")[:3])
    return (
        int(hours or 0) * 3600
        + int(minutes) * 60
        + int(seconds)
        + millis / 1000.0
    )


def parse_time_text(value: str) -> float:
    """Parse ``0:05.25``, ``00:05,250`` or ``1:02:03.5`` into seconds."""
    text = str(value or "").strip().replace("–", "-")
    if not text:
        raise ValueError("Пустое время")
    text = text.replace(" ", "")
    sign = 1.0
    if text.startswith("-"):
        sign = -1.0
        text = text[1:]
    if re.fullmatch(r"\d+(?:[.,]\d+)?", text):
        return sign * float(text.replace(",", "."))
    match = re.fullmatch(
        r"(?:(\d{1,3}):)?(\d{1,3}):(\d{1,2})(?:[.,](\d{1,3}))?", text
    )
    if match:
        hours, minutes, seconds, fraction = match.groups()
        return sign * _seconds(hours, minutes, seconds, fraction or "0")
    raise ValueError(f"Не удалось прочитать время: {value!r}")


def format_time_text(seconds: float) -> str:
    """Compact editor representation with hundredths: ``M:SS.cc``."""
    total = max(0, int(round(float(seconds or 0.0) * 100)))
    minutes, remainder = divmod(total, 6000)
    secs, hundredths = divmod(remainder, 100)
    return f"{minutes}:{secs:02d}.{hundredths:02d}"


def _clean_caption_text(text: str) -> str:
    text = str(text or "")
    text = _ASS_TAG.sub("", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("\\N", "\n").replace("\\n", "\n")
    text = text.replace("\\h", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def parse_srt(text: str) -> list[SubtitleCue]:
    """Parse SubRip contents into clip-relative cues."""
    cleaned = str(text or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", cleaned)
    cues: list[SubtitleCue] = []
    for block in blocks:
        lines = [line for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        time_index = -1
        match = None
        for index, line in enumerate(lines[:3]):
            match = _SRT_LINE.match(line)
            if match:
                time_index = index
                break
        if not match or time_index < 0:
            continue
        start = _seconds(*match.group(1, 2, 3, 4))
        end = _seconds(*match.group(5, 6, 7, 8))
        body = _clean_caption_text("\n".join(lines[time_index + 1 :]))
        if end > start and body:
            cues.append(SubtitleCue(start=start, end=end, text=body))
    return sorted(cues, key=lambda cue: (cue.start, cue.end))


def _parse_ass_time(value: str) -> float | None:
    match = _ASS_TIME.match(value)
    if not match:
        return None
    hours, minutes, seconds, centis = match.groups()
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(seconds)
        + int(centis.ljust(2, "0")[:2]) / 100.0
    )


def parse_ass(text: str) -> list[SubtitleCue]:
    """Parse the event lines of an ASS/SSA file into cues."""
    lines = str(text or "").lstrip("\ufeff").splitlines()
    in_events = False
    columns: list[str] = []
    cues: list[SubtitleCue] = []
    for raw in lines:
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            in_events = line.lower() == "[events]"
            continue
        if not in_events:
            continue
        if line.lower().startswith("format:"):
            columns = [part.strip().lower() for part in line.split(":", 1)[1].split(",")]
            continue
        if not line.lower().startswith("dialogue:"):
            continue
        payload = line.split(":", 1)[1].lstrip()
        if not columns:
            columns = [
                "layer",
                "start",
                "end",
                "style",
                "name",
                "marginl",
                "marginr",
                "marginv",
                "effect",
                "text",
            ]
        parts = payload.split(",", len(columns) - 1)
        if len(parts) < len(columns):
            continue
        try:
            data = dict(zip(columns, parts))
            start = _parse_ass_time(data.get("start", ""))
            end = _parse_ass_time(data.get("end", ""))
        except Exception:
            continue
        if start is None or end is None:
            continue
        body = _clean_caption_text(data.get("text", ""))
        if end > start and body:
            cues.append(SubtitleCue(start=start, end=end, text=body))
    return sorted(cues, key=lambda cue: (cue.start, cue.end))


def load_cues(path: str | Path) -> list[SubtitleCue]:
    """Load cues from an SRT or ASS file."""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in {".srt", ".ass", ".ssa"}:
        raise ValueError(f"Неподдерживаемый формат субтитров: {suffix or 'без расширения'}")
    text = target.read_text(encoding="utf-8-sig", errors="replace")
    return parse_srt(text) if suffix == ".srt" else parse_ass(text)


def write_cues(
    cues: Sequence[SubtitleCue], path: str | Path
) -> Path:
    """Write cues as SRT or ASS based on the target suffix."""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix == ".ass" or suffix == ".ssa":
        return render_ass(cues, target, SubtitleRenderOptions(), position="bottom")
    return render_srt(cues, target)


def clip_subtitle_path(project_id: str, clip_id: str) -> Path:
    """Canonical location of the edited SRT track for a clip."""
    return cache_dir("subtitles", project_id) / f"{clip_id}.srt"


def save_clip_cues(
    project_id: str, clip_id: str, cues: Sequence[SubtitleCue]
) -> Path:
    """Persist a clip-relative track and return its path."""
    target = clip_subtitle_path(project_id, clip_id)
    return render_srt(cues, target)


def delete_clip_cues(project_id: str, clip_id: str) -> None:
    try:
        clip_subtitle_path(project_id, clip_id).unlink(missing_ok=True)
    except OSError:
        pass


def load_clip_cues(path: str | Path | None) -> list[SubtitleCue]:
    """Load a clip track, returning an empty list when it is missing."""
    if not path:
        return []
    target = Path(path)
    if not target.is_file():
        return []
    try:
        return load_cues(target)
    except Exception:
        return []


def shift_cues(
    cues: Iterable[SubtitleCue],
    delta: float,
    duration: float | None = None,
) -> list[SubtitleCue]:
    """Shift cue times and optionally clamp them to the clip duration.

    Cues fully outside the clip are dropped; partially visible cues are
    trimmed.  Word-level timing is intentionally discarded because edited text
    no longer matches the original words.
    """
    shifted: list[SubtitleCue] = []
    for cue in cues or []:
        start = float(cue.start) + float(delta)
        end = float(cue.end) + float(delta)
        if duration is not None:
            start = clamp(start, 0.0, duration)
            end = clamp(end, 0.0, duration)
        if end - start < 0.05:
            continue
        text = str(cue.text or "").strip()
        if not text:
            continue
        shifted.append(
            SubtitleCue(
                start=start,
                end=end,
                text=text,
                speaker=getattr(cue, "speaker", ""),
            )
        )
    return sorted(shifted, key=lambda cue: (cue.start, cue.end))
