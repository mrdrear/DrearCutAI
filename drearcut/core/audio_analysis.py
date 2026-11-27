"""Deterministic acoustic event analysis (numpy only).

The module extracts short-time frame features (RMS, spectral centroid, spectral
flatness, spectral flux, zero-crossing rate, band balance and envelope
modulation) and turns them into a small set of labelled :class:`AudioEvent`
objects.  No model, randomness or external DSP library is involved.

The labels are intentionally cautious: laughter/cheer and scream/impact are
"possible" heuristics, not certain classifications.  The timeline notes state
this explicitly so downstream ranking never treats them as ground truth.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..errors import CancelledError
from .media import MediaService
from .models import AudioEvent, AudioTimeline, clamp

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float], None]

FRAME_SECONDS = 0.05
HOP_SECONDS = 0.025
_CHUNK_FRAMES = 2048
_MAX_EVENTS = 160
_EPS = 1e-10

# Loudness/silence heuristics.  The silence threshold is allowed to become
# quieter for very quiet recordings, but is never above -55 dBFS: normal speech
# and reactions must stay active even in softly normalised material.
_SILENCE_CEILING_DB = -55.0
_SILENCE_FLOOR_DB = -70.0

_HEURISTIC_NOTE = (
    "Аудиособытия получены акустическими эвристиками (RMS, спектральные признаки, "
    "огибающая) без ML-модели. Метки «возможный смех/крик» — предположения, "
    "а не утверждения о содержимом."
)

_EVENT_LABELS = {
    "loud_reaction": "Громкая реакция / всплеск звука",
    "silence": "Пауза / тишина",
    "speech_dynamic": "Быстрая речь / резкая динамика",
    "laughter": "Возможный смех или восторг (эвристика)",
    "scream": "Возможный крик или резкий звук (эвристика)",
    "audio_change": "Резкое изменение звука",
}

_EVENT_WEIGHTS = {
    "scream": 1.0,
    "laughter": 0.92,
    "loud_reaction": 0.9,
    "speech_dynamic": 0.62,
    "audio_change": 0.48,
    "silence": 0.1,
}

_EVENT_PRIORITY = {
    "scream": 1.0,
    "laughter": 0.98,
    "loud_reaction": 0.94,
    "speech_dynamic": 0.72,
    "audio_change": 0.55,
    "silence": 0.35,
}

_MIN_DURATIONS = {
    "silence": 0.20,
    "loud_reaction": 0.05,
    "scream": 0.05,
    "speech_dynamic": 0.80,
    "laughter": 0.60,
    "audio_change": 0.12,
}

_MERGE_GAPS = {
    "silence": 0.12,
    "loud_reaction": 0.18,
    "scream": 0.18,
    "speech_dynamic": 0.35,
    "laughter": 0.45,
    "audio_change": 0.30,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyze_audio(
    path: str | Path,
    duration: float | None = None,
    progress: ProgressCallback | None = None,
    cancel: object | None = None,
) -> AudioTimeline:
    """Decode a WAV file and analyse its acoustic events.

    ``duration`` limits analysis to the first N seconds.  The returned
    timeline's ``duration`` is the analysed portion, not the source duration.
    """
    source = Path(path).expanduser()
    _raise_if_cancelled(cancel)
    _safe_progress(progress, 0.0)
    samples, sample_rate = MediaService().decode_audio_samples(source)
    _raise_if_cancelled(cancel)

    def mapped(value: float) -> None:
        _safe_progress(progress, 0.12 + 0.88 * clamp(float(value), 0.0, 1.0))

    return analyze_samples(
        samples,
        sample_rate,
        duration=duration,
        progress=mapped if progress is not None else None,
        cancel=cancel,
    )


def analyze_samples(
    samples: np.ndarray | Any,
    sample_rate: int,
    duration: float | None = None,
    progress: ProgressCallback | None = None,
    cancel: object | None = None,
) -> AudioTimeline:
    """Analyse mono (or easily downmixed) samples in ``[-1, 1]``.

    Handles empty arrays, non-finite values, audio shorter than one frame and
    cancellation through a ``threading.Event``-like object.  Cancellation raises
    :class:`drearcut.errors.CancelledError`.
    """
    _raise_if_cancelled(cancel)
    try:
        sample_rate = int(sample_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("sample_rate должен быть целым положительным числом") from exc
    if sample_rate <= 0:
        raise ValueError("sample_rate должен быть положительным")

    reporter = _ProgressReporter(progress, min_step=0.075)
    reporter.report(0.0, force=True)

    prepared = _prepare_samples(samples)
    original_seconds = prepared.size / float(sample_rate)
    truncated = False
    if duration is not None:
        requested = _finite_float(duration)
        if requested is not None and requested > 0:
            limit = int(round(requested * sample_rate))
            if limit < prepared.size:
                prepared = prepared[: max(0, limit)]
                truncated = True
    _raise_if_cancelled(cancel)

    if prepared.size == 0:
        timeline = AudioTimeline(
            events=[],
            duration=0.0,
            peak_dbfs=-100.0,
            integrated_lufs=-100.0,
            notes=[_HEURISTIC_NOTE, "Аудиоданные отсутствуют (пустой массив)."],
        )
        reporter.report(1.0, force=True)
        return timeline

    seconds = prepared.size / float(sample_rate)
    frame_length = max(1, int(round(sample_rate * FRAME_SECONDS)))
    hop_length = max(1, int(round(sample_rate * HOP_SECONDS)))
    starts = _frame_starts(prepared.size, frame_length, hop_length)
    if starts.size == 0:  # defensive; size > 0 always yields one frame
        starts = np.zeros(1, dtype=np.int64)

    reporter.report(0.04, force=True)
    metrics = _compute_frame_metrics(
        prepared,
        sample_rate,
        starts,
        frame_length,
        hop_length,
        reporter,
        cancel,
    )
    _raise_if_cancelled(cancel)
    reporter.report(0.58, force=True)

    timeline = _build_timeline(
        prepared,
        sample_rate,
        starts,
        frame_length,
        metrics,
        reporter,
        cancel,
        truncated=truncated,
        original_seconds=original_seconds,
    )
    reporter.report(1.0, force=True)
    logger.info(
        "Аудиоанализ: %.2f с, %d событий, пик %.1f dBFS",
        timeline.duration,
        len(timeline.events),
        timeline.peak_dbfs,
    )
    return timeline


def event_salience(timeline: AudioTimeline, start: float, end: float) -> float:
    """Return a weighted 0..1 salience score for an interval.

    Louder/specific events (scream, laughter, loud reactions) weigh more than
    silence or a generic timbre change.  Overlapping event coverage is summed,
    then clamped, so a window fully covered by a strong event approaches 1.
    """
    if timeline is None or not timeline.events:
        return 0.0
    start_value = _finite_float(start)
    end_value = _finite_float(end)
    if start_value is None or end_value is None:
        return 0.0
    if end_value < start_value:
        start_value, end_value = end_value, start_value
    query = end_value - start_value
    if query <= 1e-9:
        return 0.0

    score = 0.0
    for event in timeline.events:
        event_start = _finite_float(getattr(event, "start", None))
        event_end = _finite_float(getattr(event, "end", None))
        if event_start is None or event_end is None:
            continue
        overlap = min(end_value, event_end) - max(start_value, event_start)
        if overlap <= 0:
            continue
        kind = str(getattr(event, "kind", "") or "")
        weight = _EVENT_WEIGHTS.get(kind, 0.35)
        strength = clamp(_finite_float(getattr(event, "strength", 0.5)) or 0.0, 0.0, 1.0)
        score += weight * strength * (overlap / query)
    return round(clamp(score, 0.0, 1.0), 4)


# ---------------------------------------------------------------------------
# Sample preparation and frame features
# ---------------------------------------------------------------------------


def _prepare_samples(samples: np.ndarray | Any) -> np.ndarray:
    try:
        array = np.asarray(samples)
    except Exception as exc:  # pragma: no cover - exotic array-likes
        raise ValueError("Не удалось преобразовать аудиоданные в numpy-массив") from exc
    if array.ndim == 0:
        array = array.reshape(1)
    if array.size == 0:
        return np.zeros(0, dtype=np.float32)

    if array.dtype.kind == "c":
        array = array.real
    kind = array.dtype.kind
    if kind in {"i", "u"}:
        bits = max(1, int(array.dtype.itemsize) * 8)
        if kind == "u":
            scale = float(1 << (bits - 1))
            array = (array.astype(np.float32) - scale) / scale
        else:
            scale = float(1 << (bits - 1))
            array = array.astype(np.float32) / scale
    elif kind == "b":
        array = array.astype(np.float32)
    else:
        array = array.astype(np.float32, copy=False)

    if array.ndim > 2:
        if array.shape[-1] <= 8:
            array = array.reshape(-1, array.shape[-1])
        else:
            array = array.reshape(array.shape[0], -1)
    if array.ndim == 2:
        if array.shape[1] <= 8:
            array = array.mean(axis=1, dtype=np.float32)
        elif array.shape[0] <= 8:
            array = array.mean(axis=0, dtype=np.float32)
        else:
            array = array.mean(axis=1, dtype=np.float32)
    array = np.asarray(array, dtype=np.float32).reshape(-1)
    array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=-1.0)
    np.clip(array, -1.0, 1.0, out=array)
    return np.ascontiguousarray(array, dtype=np.float32)


def _frame_starts(n_samples: int, frame_length: int, hop_length: int) -> np.ndarray:
    if n_samples <= 0:
        return np.zeros(0, dtype=np.int64)
    if n_samples <= frame_length:
        return np.zeros(1, dtype=np.int64)
    starts = np.arange(0, n_samples - frame_length + 1, hop_length, dtype=np.int64)
    if starts.size == 0:
        starts = np.zeros(1, dtype=np.int64)
    # Cover a short tail that does not line up with the hop grid.
    if int(starts[-1]) + frame_length < n_samples:
        starts = np.append(starts, np.int64(n_samples - frame_length))
    return starts


@dataclass
class _FrameMetrics:
    rms: np.ndarray
    dbfs: np.ndarray
    zcr: np.ndarray
    centroid: np.ndarray
    flatness: np.ndarray
    flux: np.ndarray
    low_ratio: np.ndarray
    high_ratio: np.ndarray
    peak: np.ndarray


def _compute_frame_metrics(
    signal: np.ndarray,
    sample_rate: int,
    starts: np.ndarray,
    frame_length: int,
    hop_length: int,
    reporter: "_ProgressReporter",
    cancel: object | None,
) -> _FrameMetrics:
    frame_count = int(starts.size)
    metrics = _FrameMetrics(
        rms=np.zeros(frame_count, dtype=np.float32),
        dbfs=np.full(frame_count, -100.0, dtype=np.float32),
        zcr=np.zeros(frame_count, dtype=np.float32),
        centroid=np.zeros(frame_count, dtype=np.float32),
        flatness=np.zeros(frame_count, dtype=np.float32),
        flux=np.zeros(frame_count, dtype=np.float32),
        low_ratio=np.zeros(frame_count, dtype=np.float32),
        high_ratio=np.zeros(frame_count, dtype=np.float32),
        peak=np.zeros(frame_count, dtype=np.float32),
    )
    if frame_count == 0:
        return metrics

    n_fft = 1 << max(0, (frame_length - 1).bit_length())
    n_fft = max(2, n_fft)
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    bin_count = frequencies.size
    low_bins = (frequencies >= 30.0) & (frequencies <= 250.0)
    high_bins = (frequencies >= 2000.0) & (frequencies <= min(8000.0, sample_rate / 2.0))
    window = np.hanning(frame_length).astype(np.float32)
    if not np.any(window):
        window = np.ones(frame_length, dtype=np.float32)
    offsets = np.arange(frame_length, dtype=np.int64)
    padded = signal if signal.size >= frame_length else np.pad(signal, (0, frame_length - signal.size))
    previous_magnitude: np.ndarray | None = None
    last_progress = 0.0

    for offset in range(0, frame_count, _CHUNK_FRAMES):
        _raise_if_cancelled(cancel)
        stop = min(frame_count, offset + _CHUNK_FRAMES)
        chunk_starts = starts[offset:stop]
        frames = padded[chunk_starts[:, None] + offsets]
        frames = np.asarray(frames, dtype=np.float32)
        if frames.ndim == 1:
            frames = frames[None, :]

        abs_frames = np.abs(frames)
        chunk_peak = abs_frames.max(axis=1)
        chunk_rms = np.sqrt(
            np.mean(np.square(frames, dtype=np.float32), axis=1, dtype=np.float64)
        ).astype(np.float32)
        sign_bits = frames >= 0.0
        if frame_length > 1:
            changes = np.count_nonzero(sign_bits[:, 1:] != sign_bits[:, :-1], axis=1)
            chunk_zcr = (changes / float(frame_length - 1)).astype(np.float32)
        else:
            chunk_zcr = np.zeros(frames.shape[0], dtype=np.float32)

        spectrum = np.fft.rfft(frames * window[None, :], n=n_fft, axis=1)
        magnitude = np.abs(spectrum).astype(np.float32)
        power = magnitude * magnitude
        total_power = power.sum(axis=1, dtype=np.float64)
        safe_total = np.maximum(total_power, _EPS)
        numerator = power.astype(np.float64) @ frequencies
        chunk_centroid = np.divide(
            numerator,
            safe_total,
            out=np.zeros_like(numerator),
            where=total_power > _EPS,
        ).astype(np.float32)

        if bin_count > 1:
            mean_power = np.maximum(total_power - power[:, 0], _EPS) / float(bin_count - 1)
            log_power = np.log(power[:, 1:] + np.float32(_EPS))
            geometric = np.exp(np.mean(log_power, axis=1, dtype=np.float64))
            chunk_flatness = np.clip(geometric / (mean_power + _EPS), 0.0, 1.0).astype(
                np.float32
            )
        else:
            chunk_flatness = np.zeros(frames.shape[0], dtype=np.float32)

        low_energy = power[:, low_bins].sum(axis=1, dtype=np.float64) if np.any(low_bins) else np.zeros(frames.shape[0])
        high_energy = power[:, high_bins].sum(axis=1, dtype=np.float64) if np.any(high_bins) else np.zeros(frames.shape[0])
        chunk_low = np.divide(
            low_energy,
            safe_total,
            out=np.zeros(frames.shape[0], dtype=np.float64),
            where=total_power > _EPS,
        ).astype(np.float32)
        chunk_high = np.divide(
            high_energy,
            safe_total,
            out=np.zeros(frames.shape[0], dtype=np.float64),
            where=total_power > _EPS,
        ).astype(np.float32)

        if previous_magnitude is None:
            previous_stack = np.vstack(
                [np.zeros((1, bin_count), dtype=np.float32), magnitude[:-1]]
            )
        else:
            previous_stack = np.vstack([previous_magnitude[None, :], magnitude[:-1]])
        positive_flux = np.maximum(magnitude - previous_stack, 0.0).sum(
            axis=1, dtype=np.float64
        )
        chunk_flux = (positive_flux / float(bin_count)).astype(np.float32)
        previous_magnitude = magnitude[-1].copy()

        quiet = chunk_rms < np.float32(1e-5)
        chunk_centroid[quiet] = 0.0
        chunk_flatness[quiet] = 0.0
        chunk_low[quiet] = 0.0
        chunk_high[quiet] = 0.0
        chunk_flux[quiet] = 0.0

        metrics.rms[offset:stop] = chunk_rms
        metrics.peak[offset:stop] = chunk_peak
        metrics.zcr[offset:stop] = chunk_zcr
        metrics.centroid[offset:stop] = chunk_centroid
        metrics.flatness[offset:stop] = chunk_flatness
        metrics.flux[offset:stop] = chunk_flux
        metrics.low_ratio[offset:stop] = chunk_low
        metrics.high_ratio[offset:stop] = chunk_high

        fraction = stop / float(frame_count)
        progress_value = 0.06 + 0.48 * fraction
        if progress_value - last_progress >= 0.02 or stop == frame_count:
            last_progress = progress_value
            reporter.report(progress_value)

    with np.errstate(divide="ignore", invalid="ignore"):
        dbfs = 20.0 * np.log10(np.maximum(metrics.rms.astype(np.float64), 1e-5))
    metrics.dbfs = np.clip(dbfs, -100.0, 0.0).astype(np.float32)
    return metrics


# ---------------------------------------------------------------------------
# Event construction
# ---------------------------------------------------------------------------


def _build_timeline(
    signal: np.ndarray,
    sample_rate: int,
    starts: np.ndarray,
    frame_length: int,
    metrics: _FrameMetrics,
    reporter: "_ProgressReporter",
    cancel: object | None,
    *,
    truncated: bool,
    original_seconds: float,
) -> AudioTimeline:
    seconds = signal.size / float(sample_rate)
    hop_length = max(1, int(round(sample_rate * HOP_SECONDS)))
    start_times = starts.astype(np.float64) / float(sample_rate)
    end_times = np.minimum(
        (starts.astype(np.float64) + frame_length) / float(sample_rate), seconds
    )

    noise_floor = float(np.percentile(metrics.dbfs, 10))
    silence_threshold = min(
        _SILENCE_CEILING_DB, max(_SILENCE_FLOOR_DB, noise_floor + 12.0)
    )
    active = metrics.dbfs > silence_threshold
    events: list[AudioEvent] = []
    events.extend(
        _detect_silence(metrics, active, start_times, end_times, silence_threshold)
    )
    reporter.report(0.65)

    _raise_if_cancelled(cancel)
    loud_events = _detect_loud_and_screams(
        metrics,
        active,
        start_times,
        end_times,
        hop_length,
        sample_rate,
        silence_threshold,
        cancel,
    )
    events.extend(loud_events)
    reporter.report(0.76)

    _raise_if_cancelled(cancel)
    speech_events, laughter_events = _detect_activity_events(
        metrics,
        active,
        start_times,
        end_times,
        hop_length,
        sample_rate,
        cancel,
    )
    events.extend(laughter_events)
    events.extend(speech_events)
    reporter.report(0.88)

    _raise_if_cancelled(cancel)
    events.extend(
        _detect_abrupt_changes(
            metrics, active, start_times, end_times, hop_length, sample_rate
        )
    )

    events = _merge_events(events, seconds)
    events = _suppress_redundant(events)
    events = _limit_events(events)
    events = _finalise_events(events, seconds)

    peak_dbfs, integrated_lufs = _loudness_stats(signal, metrics)
    active_dbfs = metrics.dbfs[metrics.dbfs > -70.0]
    if active_dbfs.size >= 4:
        dynamic_range = float(
            np.percentile(active_dbfs, 95) - np.percentile(active_dbfs, 10)
        )
    else:
        dynamic_range = 0.0

    notes = [
        _HEURISTIC_NOTE,
        (
            f"Проанализировано {seconds:.2f} с при {sample_rate} Гц; "
            f"окно {FRAME_SECONDS * 1000:.0f} мс, шаг {HOP_SECONDS * 1000:.0f} мс."
        ),
        (
            f"Пик ≈ {peak_dbfs:.1f} dBFS (оценка true peak), "
            f"громкость ≈ {integrated_lufs:.1f} LUFS (оценка по RMS)."
        ),
        (
            f"Динамический диапазон ≈ {dynamic_range:.1f} дБ "
            f"(p95−p10 активных кадров)."
        ),
        f"Порог тишины ≈ {silence_threshold:.0f} dBFS (адаптивный).",
    ]
    if truncated:
        notes.append(
            f"Анализ ограничен первыми {seconds:.1f} с из {original_seconds:.1f} с."
        )
    if original_seconds < FRAME_SECONDS:
        notes.append("Аудио короче одного окна анализа; результат ограничен.")
    if not events:
        notes.append(
            "Заметных акустических событий не обнаружено; "
            "это не означает, что в видео нет интересных моментов."
        )

    return AudioTimeline(
        events=events,
        duration=round(max(0.0, seconds), 3),
        peak_dbfs=round(float(peak_dbfs), 2),
        integrated_lufs=round(float(integrated_lufs), 2),
        notes=notes,
    )


def _detect_silence(
    metrics: _FrameMetrics,
    active: np.ndarray,
    start_times: np.ndarray,
    end_times: np.ndarray,
    silence_threshold: float,
) -> list[AudioEvent]:
    events: list[AudioEvent] = []
    ranges = _mask_ranges(
        ~active,
        start_times,
        end_times,
        merge_gap=0.08,
        min_duration=_MIN_DURATIONS["silence"],
    )
    for start_time, end_time, first, last in ranges:
        mean_db = float(np.mean(metrics.dbfs[first : last + 1]))
        duration = max(0.0, end_time - start_time)
        strength = clamp(0.25 + 0.5 * _norm(-mean_db, 35.0, 95.0), 0.0, 1.0)
        events.append(
            AudioEvent(
                start=round(start_time, 3),
                end=round(end_time, 3),
                kind="silence",
                strength=round(float(strength), 3),
                label=_EVENT_LABELS["silence"],
                details={
                    "confidence": round(
                        float(0.95 if mean_db < silence_threshold - 6 else 0.78), 3
                    ),
                    "mean_dbfs": round(mean_db, 2),
                    "duration": round(duration, 3),
                    "heuristic": True,
                },
            )
        )
    return events


def _detect_loud_and_screams(
    metrics: _FrameMetrics,
    active: np.ndarray,
    start_times: np.ndarray,
    end_times: np.ndarray,
    hop_length: int,
    sample_rate: int,
    silence_threshold: float,
    cancel: object | None,
) -> list[AudioEvent]:
    active_values = metrics.dbfs[active]
    if active_values.size < 2:
        return []

    loud_threshold = max(
        -34.0, min(-10.0, float(np.percentile(active_values, 90)) - 1.0)
    )
    lag = max(1, int(round(0.18 * sample_rate / max(1, hop_length))))
    previous = np.full(metrics.dbfs.size, -100.0, dtype=np.float32)
    if lag < metrics.dbfs.size:
        previous[lag:] = metrics.dbfs[:-lag]
    rise = metrics.dbfs - previous
    onset_indices = np.flatnonzero(
        active & (metrics.dbfs >= loud_threshold) & (rise >= 6.0)
    )
    if onset_indices.size == 0:
        return []

    maximum_span = max(1, int(round(3.0 * sample_rate / max(1, hop_length))))
    events: list[AudioEvent] = []
    last_end_frame = -2
    for raw_index in onset_indices:
        _raise_if_cancelled(cancel)
        onset = int(raw_index)
        if onset <= last_end_frame:
            continue
        end = onset
        floor_for_burst = max(
            silence_threshold, float(metrics.dbfs[onset]) - 14.0
        )
        while (
            end + 1 < metrics.dbfs.size
            and end - onset < maximum_span
            and active[end + 1]
            and metrics.dbfs[end + 1] >= floor_for_burst
        ):
            end += 1
        last_end_frame = end

        frame_slice = slice(onset, end + 1)
        peak_db = float(np.max(metrics.dbfs[frame_slice]))
        rise_db = float(max(0.0, rise[onset]))
        duration = max(0.0, float(end_times[end] - start_times[onset]))
        centroid = float(np.mean(metrics.centroid[frame_slice]))
        flatness = float(np.mean(metrics.flatness[frame_slice]))
        high_ratio = float(np.mean(metrics.high_ratio[frame_slice]))
        zcr = float(np.mean(metrics.zcr[frame_slice]))

        scream_score = (
            0.45 * _norm(centroid, 1800.0, 5200.0)
            + 0.35 * _norm(flatness, 0.12, 0.58)
            + 0.20 * _norm(high_ratio, 0.10, 0.55)
        )
        level_score = _norm(peak_db, -32.0, -3.0)
        rise_score = _norm(rise_db, 6.0, 30.0)
        duration_score = _norm(duration, 0.08, 1.5)
        loud_confidence = clamp(
            0.50 * level_score + 0.30 * rise_score + 0.20 * duration_score,
            0.0,
            1.0,
        )

        details: dict[str, Any] = {
            "confidence": round(float(loud_confidence), 3),
            "peak_dbfs": round(peak_db, 2),
            "rise_db": round(rise_db, 2),
            "duration": round(duration, 3),
            "centroid_hz": round(centroid, 1),
            "flatness": round(flatness, 4),
            "high_ratio": round(high_ratio, 4),
            "zcr": round(zcr, 4),
            "heuristic": True,
        }

        if scream_score >= 0.62:
            confidence = clamp(0.45 + 0.50 * scream_score, 0.0, 1.0)
            details.update(
                {
                    "confidence": round(float(confidence), 3),
                    "scream_score": round(float(scream_score), 3),
                    "possible": True,
                }
            )
            events.append(
                AudioEvent(
                    start=round(float(start_times[onset]), 3),
                    end=round(float(end_times[end]), 3),
                    kind="scream",
                    strength=round(float(confidence), 3),
                    label=_EVENT_LABELS["scream"],
                    details=details,
                )
            )
        else:
            events.append(
                AudioEvent(
                    start=round(float(start_times[onset]), 3),
                    end=round(float(end_times[end]), 3),
                    kind="loud_reaction",
                    strength=round(float(loud_confidence), 3),
                    label=_EVENT_LABELS["loud_reaction"],
                    details=details,
                )
            )
    return events


def _detect_activity_events(
    metrics: _FrameMetrics,
    active: np.ndarray,
    start_times: np.ndarray,
    end_times: np.ndarray,
    hop_length: int,
    sample_rate: int,
    cancel: object | None,
) -> tuple[list[AudioEvent], list[AudioEvent]]:
    regions = _mask_ranges(
        active,
        start_times,
        end_times,
        merge_gap=0.30,
        min_duration=0.70,
    )
    if not regions:
        return [], []

    active_flux = metrics.flux[active]
    active_flux = active_flux[active_flux > 0]
    if active_flux.size:
        flux_p50 = float(np.percentile(active_flux, 50))
        flux_p95 = float(np.percentile(active_flux, 95))
    else:
        flux_p50 = flux_p95 = 0.0

    speech_events: list[AudioEvent] = []
    laughter_events: list[AudioEvent] = []
    frame_rate = float(sample_rate) / max(1.0, float(hop_length))

    for region_start, region_end, first, last in regions:
        _raise_if_cancelled(cancel)
        duration = max(0.0, region_end - region_start)
        if duration < 0.70:
            continue

        envelope = metrics.rms[first : last + 1].astype(np.float64)
        mean_envelope = float(np.mean(envelope))
        if mean_envelope <= 1e-6:
            continue
        envelope_cv = float(np.std(envelope) / (mean_envelope + _EPS))
        dynamic_range = float(
            np.percentile(metrics.dbfs[first : last + 1], 90)
            - np.percentile(metrics.dbfs[first : last + 1], 10)
        )
        flux_mean = float(np.mean(metrics.flux[first : last + 1]))
        zcr_mean = float(np.mean(metrics.zcr[first : last + 1]))
        flux_score = _norm(
            flux_mean, flux_p50, max(flux_p95, flux_p50 + 0.005)
        )
        dynamic_score = (
            0.50 * _norm(envelope_cv, 0.15, 0.65)
            + 0.35 * _norm(dynamic_range, 4.0, 20.0)
            + 0.10 * flux_score
            + 0.05 * _norm(zcr_mean, 0.02, 0.22)
        )
        if envelope_cv < 0.24 and dynamic_range < 7.0:
            dynamic_score = 0.0

        if duration >= _MIN_DURATIONS["speech_dynamic"] and dynamic_score >= 0.36:
            speech_events.append(
                AudioEvent(
                    start=round(float(region_start), 3),
                    end=round(float(region_end), 3),
                    kind="speech_dynamic",
                    strength=round(float(clamp(dynamic_score, 0.0, 1.0)), 3),
                    label=_EVENT_LABELS["speech_dynamic"],
                    details={
                        "confidence": round(
                            float(clamp(dynamic_score, 0.0, 1.0)), 3
                        ),
                        "envelope_cv": round(envelope_cv, 4),
                        "dynamic_range_db": round(dynamic_range, 2),
                        "spectral_flux": round(flux_mean, 4),
                        "zcr": round(zcr_mean, 4),
                        "duration": round(duration, 3),
                        "heuristic": True,
                    },
                )
            )

        laughter_events.extend(
            _detect_laughter_windows(
                metrics,
                start_times,
                end_times,
                first,
                last,
                frame_rate,
                cancel,
            )
        )

    return speech_events, laughter_events


def _detect_laughter_windows(
    metrics: _FrameMetrics,
    start_times: np.ndarray,
    end_times: np.ndarray,
    first: int,
    last: int,
    frame_rate: float,
    cancel: object | None,
) -> list[AudioEvent]:
    total_frames = last - first + 1
    if total_frames < max(8, int(round(0.80 * frame_rate))):
        return []

    # Long enough to resolve 4–8 Hz modulation, short enough to localise it.
    window_frames = min(
        total_frames, max(16, int(round(1.20 * frame_rate)))
    )
    step = max(1, int(round(0.40 * frame_rate)))
    candidates: list[AudioEvent] = []

    starts_for_window = [first]
    if total_frames > window_frames:
        starts_for_window = list(
            range(first, last - window_frames + 2, step)
        )
        if starts_for_window[-1] + window_frames - 1 < last:
            starts_for_window.append(last - window_frames + 1)

    for window_index, window_start in enumerate(starts_for_window):
        if window_index % 25 == 0:
            _raise_if_cancelled(cancel)
        window_end = window_start + window_frames - 1
        envelope = metrics.rms[window_start : window_end + 1].astype(np.float64)
        if float(np.mean(envelope)) <= 1e-5:
            continue
        modulation = _modulation_features(envelope, frame_rate)
        if modulation is None:
            continue

        high_ratio = float(np.mean(metrics.high_ratio[window_start : window_end + 1]))
        flatness = float(np.mean(metrics.flatness[window_start : window_end + 1]))
        zcr = float(np.mean(metrics.zcr[window_start : window_end + 1]))
        modulation_ratio, modulation_hz, modulation_depth = modulation

        # Periodic amplitude modulation alone is not enough: a plain tremolo
        # tone must not be called laughter.
        if modulation_ratio < 0.15 or modulation_depth < 0.15:
            continue
        if high_ratio < 0.03 and flatness < 0.06:
            continue

        confidence = clamp(
            0.40 * _norm(modulation_ratio, 0.12, 0.55)
            + 0.25 * _norm(modulation_depth, 0.12, 0.60)
            + 0.15 * _norm(high_ratio, 0.04, 0.35)
            + 0.10 * _norm(flatness, 0.03, 0.35)
            + 0.10 * _norm(zcr, 0.03, 0.20),
            0.0,
            1.0,
        )
        if confidence < 0.55:
            continue

        candidates.append(
            AudioEvent(
                start=round(float(start_times[window_start]), 3),
                end=round(float(end_times[window_end]), 3),
                kind="laughter",
                strength=round(float(confidence), 3),
                label=_EVENT_LABELS["laughter"],
                details={
                    "confidence": round(float(confidence), 3),
                    "modulation_hz": round(float(modulation_hz), 2),
                    "modulation_ratio": round(float(modulation_ratio), 4),
                    "modulation_depth": round(float(modulation_depth), 4),
                    "high_ratio": round(high_ratio, 4),
                    "flatness": round(flatness, 4),
                    "zcr": round(zcr, 4),
                    "possible": True,
                    "heuristic": True,
                },
            )
        )

    if not candidates:
        return []
    candidates.sort(key=lambda event: event.start)
    merged: list[AudioEvent] = []
    for event in candidates:
        if merged and event.start <= merged[-1].end + _MERGE_GAPS["laughter"]:
            merged[-1].end = max(merged[-1].end, event.end)
            if event.strength > merged[-1].strength:
                merged[-1].strength = event.strength
                merged[-1].details.update(event.details)
        else:
            merged.append(event)
    return [event for event in merged if event.end - event.start >= _MIN_DURATIONS["laughter"]]


def _detect_abrupt_changes(
    metrics: _FrameMetrics,
    active: np.ndarray,
    start_times: np.ndarray,
    end_times: np.ndarray,
    hop_length: int,
    sample_rate: int,
) -> list[AudioEvent]:
    frame_count = metrics.dbfs.size
    if frame_count < 4 or not np.any(active):
        return []

    active_flux = metrics.flux[active]
    active_flux = active_flux[active_flux > 0]
    if active_flux.size < 8:
        return []
    flux_threshold = float(np.percentile(active_flux, 97))
    if flux_threshold <= 0:
        return []

    db_delta = np.zeros(frame_count, dtype=np.float32)
    db_delta[1:] = np.abs(np.diff(metrics.dbfs))
    frames_per_second = float(sample_rate) / max(1.0, float(hop_length))
    lag = max(1, int(round(0.20 * frames_per_second)))
    lag = min(lag, frame_count - 1)
    centroid_delta = np.zeros(frame_count, dtype=np.float32)
    if lag > 0:
        centroid_delta[lag:] = np.abs(
            metrics.centroid[lag:] - metrics.centroid[:-lag]
        )

    candidates = np.flatnonzero(
        active
        & (metrics.flux >= flux_threshold)
        & ((db_delta >= 8.0) | (centroid_delta >= 1300.0))
    )
    if candidates.size == 0:
        return []
    candidates = candidates[np.argsort(metrics.flux[candidates])[::-1]]

    min_gap_frames = max(1, int(round(0.55 * frames_per_second)))
    selected: list[int] = []
    for index in candidates:
        index = int(index)
        if all(abs(index - previous) >= min_gap_frames for previous in selected):
            selected.append(index)
        if len(selected) >= 24:
            break
    selected.sort()

    events: list[AudioEvent] = []
    for index in selected:
        start_index = max(0, index - 2)
        end_index = min(frame_count - 1, index + 2)
        confidence = clamp(
            0.40
            + 0.30 * _norm(float(metrics.flux[index]), flux_threshold, flux_threshold * 2.5)
            + 0.30 * _norm(float(db_delta[index]), 6.0, 24.0),
            0.0,
            1.0,
        )
        events.append(
            AudioEvent(
                start=round(float(start_times[start_index]), 3),
                end=round(float(end_times[end_index]), 3),
                kind="audio_change",
                strength=round(float(confidence * 0.85), 3),
                label=_EVENT_LABELS["audio_change"],
                details={
                    "confidence": round(float(confidence), 3),
                    "spectral_flux": round(float(metrics.flux[index]), 4),
                    "delta_dbfs": round(float(db_delta[index]), 2),
                    "centroid_shift_hz": round(float(centroid_delta[index]), 1),
                    "heuristic": True,
                },
            )
        )
    return events


# ---------------------------------------------------------------------------
# Merging / filtering
# ---------------------------------------------------------------------------


def _merge_events(events: list[AudioEvent], duration: float) -> list[AudioEvent]:
    grouped: dict[str, list[AudioEvent]] = {}
    for event in events:
        grouped.setdefault(event.kind, []).append(event)

    merged_all: list[AudioEvent] = []
    for kind, items in grouped.items():
        items.sort(key=lambda item: (item.start, item.end))
        merged: list[AudioEvent] = []
        gap = _MERGE_GAPS.get(kind, 0.2)
        for event in items:
            event.start = clamp(float(event.start), 0.0, duration)
            event.end = clamp(float(event.end), 0.0, duration)
            if event.end <= event.start:
                continue
            if merged and event.start <= merged[-1].end + gap:
                merged[-1].end = max(merged[-1].end, event.end)
                merged[-1].strength = max(merged[-1].strength, event.strength)
                previous_conf = float(merged[-1].details.get("confidence", 0.0) or 0.0)
                new_conf = float(event.details.get("confidence", 0.0) or 0.0)
                if new_conf > previous_conf:
                    preserved = {
                        key: value
                        for key, value in merged[-1].details.items()
                        if key in {"heuristic", "possible"}
                    }
                    merged[-1].details.update(event.details)
                    merged[-1].details.update(preserved)
            else:
                merged.append(event)
        merged_all.extend(
            event
            for event in merged
            if event.end - event.start >= _MIN_DURATIONS.get(kind, 0.0)
        )
    return merged_all


def _suppress_redundant(events: list[AudioEvent]) -> list[AudioEvent]:
    specific = [
        event for event in events if event.kind in {"laughter", "scream", "loud_reaction"}
    ]
    burst_like = [
        event for event in events if event.kind in {"laughter", "scream", "loud_reaction"}
    ]
    kept: list[AudioEvent] = []
    for event in events:
        if event.kind == "speech_dynamic":
            if _covered_fraction(event, specific) >= 0.55:
                continue
        elif event.kind == "audio_change":
            if _covered_fraction(event, burst_like) >= 0.45:
                continue
        kept.append(event)
    return kept


def _covered_fraction(event: AudioEvent, others: list[AudioEvent]) -> float:
    duration = max(1e-9, event.end - event.start)
    covered = 0.0
    for other in others:
        if other is event:
            continue
        overlap = min(event.end, other.end) - max(event.start, other.start)
        covered += max(0.0, overlap)
    return min(1.0, covered / duration)


def _limit_events(events: list[AudioEvent]) -> list[AudioEvent]:
    if len(events) <= _MAX_EVENTS:
        return events
    ranked = sorted(
        enumerate(events),
        key=lambda pair: (
            _EVENT_PRIORITY.get(pair[1].kind, 0.4) * max(0.0, pair[1].strength),
            -pair[0],
        ),
        reverse=True,
    )
    selected = [event for _, event in ranked[:_MAX_EVENTS]]
    selected_ids = {id(event) for event in selected}
    return [event for event in events if id(event) in selected_ids]


def _finalise_events(events: list[AudioEvent], duration: float) -> list[AudioEvent]:
    final: list[AudioEvent] = []
    for event in events:
        start = round(clamp(float(event.start), 0.0, duration), 3)
        end = round(clamp(float(event.end), 0.0, duration), 3)
        if end <= start or end - start < _MIN_DURATIONS.get(event.kind, 0.0):
            continue
        event.start = start
        event.end = end
        event.strength = round(clamp(float(event.strength), 0.0, 1.0), 3)
        event.details["duration"] = round(end - start, 3)
        event.details.setdefault("heuristic", True)
        final.append(event)
    final.sort(key=lambda item: (item.start, item.end, item.kind))
    return final


# ---------------------------------------------------------------------------
# DSP helpers
# ---------------------------------------------------------------------------


def _modulation_features(
    envelope: np.ndarray, frame_rate: float
) -> tuple[float, float, float] | None:
    """Return ``(4–8 Hz ratio, dominant Hz, depth)`` for an RMS envelope."""
    if envelope.size < 8 or frame_rate <= 0:
        return None
    mean_value = float(np.mean(envelope))
    if mean_value <= 1e-8:
        return None
    depth = float(np.std(envelope) / (mean_value + _EPS))
    if depth <= 1e-5:
        return None
    centered = envelope - mean_value
    window = np.hanning(centered.size)
    spectrum = np.abs(np.fft.rfft(centered * window)) ** 2
    frequencies = np.fft.rfftfreq(centered.size, d=1.0 / frame_rate)
    total_band = (frequencies >= 1.0) & (frequencies <= min(15.0, frame_rate / 2.0))
    modulation_band = (frequencies >= 4.0) & (frequencies <= 8.0)
    if not np.any(total_band) or not np.any(modulation_band):
        return None
    total_energy = float(np.sum(spectrum[total_band]))
    modulation_energy = float(np.sum(spectrum[modulation_band]))
    if total_energy <= _EPS:
        return None
    ratio = modulation_energy / total_energy
    dominant = float(frequencies[modulation_band][np.argmax(spectrum[modulation_band])])
    return clamp(ratio, 0.0, 1.0), dominant, depth


def _loudness_stats(
    signal: np.ndarray, metrics: _FrameMetrics
) -> tuple[float, float]:
    true_peak = _estimate_true_peak(signal)
    if true_peak <= 1e-7:
        peak_dbfs = -100.0
    else:
        peak_dbfs = clamp(20.0 * math.log10(true_peak), -100.0, 6.0)
    gated = metrics.dbfs > -70.0
    if np.any(gated):
        mean_square = float(np.mean(np.square(metrics.rms[gated].astype(np.float64))))
        integrated = 10.0 * math.log10(max(mean_square, 1e-10))
        integrated = clamp(integrated, -100.0, 6.0)
    else:
        integrated = -100.0
    return peak_dbfs, integrated


def _estimate_true_peak(signal: np.ndarray) -> float:
    """Estimate inter-sample peak with local band-limited interpolation.

    Scanning is chunked so long recordings never allocate a full copy.  Only
    the strongest candidates are refined; the result can only raise the sample
    peak, never replace it with a lower value.
    """
    if signal.size == 0:
        return 0.0
    chunk_size = 1_000_000
    candidates: list[tuple[float, int]] = []
    for offset in range(0, signal.size, chunk_size):
        chunk = signal[offset : offset + chunk_size]
        absolute = np.abs(chunk)
        if absolute.size == 0:
            continue
        take = min(8, absolute.size)
        strongest = np.argpartition(absolute, -take)[-take:]
        for index in strongest:
            candidates.append((float(absolute[index]), offset + int(index)))
    if not candidates:
        return float(np.max(np.abs(signal)))
    candidates.sort(reverse=True)
    peak = max(0.0, float(candidates[0][0]))

    for sample_peak, index in candidates[:96]:
        peak = max(peak, sample_peak)
        left = max(0, index - 24)
        right = min(signal.size, index + 25)
        segment = signal[left:right].astype(np.float64)
        if segment.size < 8:
            continue
        factor = 4
        spectrum = np.fft.rfft(segment)
        target_length = segment.size * factor
        target_spectrum = np.zeros(target_length // 2 + 1, dtype=np.complex128)
        keep = min(spectrum.size, target_spectrum.size)
        target_spectrum[:keep] = spectrum[:keep]
        upsampled = np.fft.irfft(target_spectrum, n=target_length) * factor
        center = (index - left) * factor
        low = max(0, center - 2 * factor)
        high = min(upsampled.size, center + 2 * factor + 1)
        if high > low:
            peak = max(peak, float(np.max(np.abs(upsampled[low:high]))))
    return peak


def _mask_ranges(
    mask: np.ndarray,
    start_times: np.ndarray,
    end_times: np.ndarray,
    *,
    merge_gap: float,
    min_duration: float,
) -> list[tuple[float, float, int, int]]:
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return []
    split_points = np.flatnonzero(np.diff(indices) > 1) + 1
    groups = np.split(indices, split_points)
    raw: list[tuple[float, float, int, int]] = []
    for group in groups:
        if group.size == 0:
            continue
        first = int(group[0])
        last = int(group[-1])
        raw.append(
            (
                float(start_times[first]),
                float(end_times[last]),
                first,
                last,
            )
        )

    merged: list[tuple[float, float, int, int]] = []
    for start_time, end_time, first, last in raw:
        if merged and start_time <= merged[-1][1] + merge_gap:
            previous_start, previous_end, previous_first, _ = merged[-1]
            merged[-1] = (
                previous_start,
                max(previous_end, end_time),
                previous_first,
                last,
            )
        else:
            merged.append((start_time, end_time, first, last))
    return [
        item for item in merged if item[1] - item[0] >= min_duration
    ]


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


class _ProgressReporter:
    def __init__(
        self,
        callback: ProgressCallback | None,
        *,
        min_step: float = 0.05,
    ):
        self.callback = callback
        self.min_step = max(0.0, float(min_step))
        self.last: float | None = None

    def report(self, value: float, force: bool = False) -> None:
        if self.callback is None:
            return
        target = clamp(float(value), 0.0, 1.0)
        if self.last is not None and abs(target - self.last) < 1e-9:
            return
        if not force and self.last is not None and target - self.last < self.min_step:
            return
        self.last = target
        _safe_progress(self.callback, target)


def _safe_progress(callback: ProgressCallback | None, value: float) -> None:
    if callback is None:
        return
    try:
        callback(clamp(float(value), 0.0, 1.0))
    except Exception:  # pragma: no cover - UI callback must not abort analysis
        logger.exception("Ошибка в callback прогресса аудиоанализа")


def _raise_if_cancelled(cancel: object | None) -> None:
    if cancel is None:
        return
    is_set = getattr(cancel, "is_set", None)
    cancelled = False
    if callable(is_set):
        try:
            cancelled = bool(is_set())
        except Exception:
            cancelled = False
    else:
        try:
            cancelled = bool(cancel)  # type: ignore[arg-type]
        except Exception:
            cancelled = False
    if cancelled:
        raise CancelledError("Операция отменена.")


def _finite_float(value: object) -> float | None:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _norm(value: float, low: float, high: float) -> float:
    if not math.isfinite(value) or high <= low:
        return 0.0
    return clamp((value - low) / (high - low), 0.0, 1.0)


__all__ = ["analyze_audio", "analyze_samples", "event_salience"]
