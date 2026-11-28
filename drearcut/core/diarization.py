"""Lightweight local speaker diarization for transcript segments.

The implementation deliberately avoids heavyweight ML dependencies: it splits
speech into pause-bounded turns, describes each turn with MFCC statistics,
pitch and energy, then clusters the turns with deterministic k-means.  This is
not a replacement for a neural diarization model, but it is fully local, fast
and useful for two-to-four speaker interviews, podcasts and streams.
"""

from __future__ import annotations

import logging
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .models import TranscriptSegment, TranscriptWord, TranscriptionResult

log = logging.getLogger(__name__)


@dataclass
class _Turn:
    start: float
    end: float
    text: str
    words: list[TranscriptWord]


class _WavReader:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._handle = wave.open(str(self.path), "rb")
        self.sample_rate = int(self._handle.getframerate() or 16000)
        self.channels = int(self._handle.getnchannels() or 1)
        self.width = int(self._handle.getsampwidth() or 2)
        self.frames = int(self._handle.getnframes() or 0)

    def close(self) -> None:
        try:
            self._handle.close()
        except Exception:
            pass

    def read(self, start: float, end: float) -> np.ndarray:
        if self.width != 2:
            return np.zeros(0, dtype=np.float32)
        first = max(0, int(float(start) * self.sample_rate))
        last = min(self.frames, max(first + 1, int(float(end) * self.sample_rate)))
        if last <= first:
            return np.zeros(0, dtype=np.float32)
        self._handle.setpos(first)
        raw = self._handle.readframes(last - first)
        if not raw:
            return np.zeros(0, dtype=np.float32)
        values = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if self.channels > 1:
            values = values.reshape(-1, self.channels).mean(axis=1)
        return values


def _mel_filterbank(sample_rate: int, size: int = 26, fft_size: int = 512) -> np.ndarray:
    def hz_to_mel(value: float) -> float:
        return 2595.0 * math.log10(1.0 + value / 700.0)

    def mel_to_hz(value: float) -> float:
        return 700.0 * (10.0 ** (value / 2595.0) - 1.0)

    low = hz_to_mel(30.0)
    high = hz_to_mel(sample_rate / 2.0)
    points = np.linspace(low, high, size + 2)
    hz = np.array([mel_to_hz(point) for point in points])
    bins = np.floor((fft_size + 1) * hz / sample_rate).astype(int)
    filters = np.zeros((size, fft_size // 2 + 1), dtype=np.float32)
    for index in range(size):
        left, centre, right = bins[index], bins[index + 1], bins[index + 2]
        if centre <= left:
            centre = left + 1
        if right <= centre:
            right = centre + 1
        for freq in range(left, min(centre, filters.shape[1])):
            filters[index, freq] = (freq - left) / max(1, centre - left)
        for freq in range(centre, min(right, filters.shape[1])):
            filters[index, freq] = (right - freq) / max(1, right - centre)
    return filters


def _dct_matrix(size: int, coefficients: int) -> np.ndarray:
    matrix = np.zeros((coefficients, size), dtype=np.float32)
    for k in range(coefficients):
        factor = math.sqrt(1.0 / size) if k == 0 else math.sqrt(2.0 / size)
        for n in range(size):
            matrix[k, n] = factor * math.cos(math.pi * k * (2 * n + 1) / (2 * size))
    return matrix


def _pitch(samples: np.ndarray, sample_rate: int) -> float:
    if len(samples) < sample_rate // 20:
        return 0.0
    frame = samples[: min(len(samples), sample_rate // 2)]
    frame = frame - float(np.mean(frame))
    correlation = np.correlate(frame, frame, mode="full")[len(frame) - 1 :]
    low = max(1, int(sample_rate / 400.0))
    high = min(len(correlation) - 1, int(sample_rate / 70.0))
    if high <= low:
        return 0.0
    window = correlation[low:high]
    if window.size == 0:
        return 0.0
    peak = int(np.argmax(window)) + low
    if peak <= 0 or correlation[0] <= 1e-6:
        return 0.0
    return float(sample_rate / peak)


def turn_features(samples: np.ndarray, sample_rate: int) -> np.ndarray | None:
    if samples is None or len(samples) < sample_rate // 8:
        return None
    samples = samples.astype(np.float32)
    samples = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])
    frame_size = max(128, int(sample_rate * 0.025))
    hop = max(64, int(sample_rate * 0.010))
    if len(samples) < frame_size:
        samples = np.pad(samples, (0, frame_size - len(samples)))
    frames = []
    for start in range(0, len(samples) - frame_size + 1, hop):
        frame = samples[start : start + frame_size]
        frames.append(frame * np.hamming(frame_size))
    if not frames:
        return None
    matrix = np.stack(frames)
    spectrum = np.abs(np.fft.rfft(matrix, n=512, axis=1)) ** 2
    filters = _mel_filterbank(sample_rate)
    mel = spectrum @ filters.T
    mel = np.log(np.maximum(mel, 1e-10))
    mfcc = mel @ _dct_matrix(filters.shape[0], 13).T
    means = mfcc.mean(axis=0)
    stds = mfcc.std(axis=0)
    rms = float(np.sqrt(np.mean(samples**2)) + 1e-8)
    zcr = float(np.mean(np.abs(np.diff(np.sign(samples))) > 0))
    pitch = _pitch(samples, sample_rate)
    extra = np.array(
        [
            math.log(max(1.0, pitch)),
            math.log(rms),
            zcr,
        ],
        dtype=np.float32,
    )
    return np.concatenate([means, stds, extra]).astype(np.float32)


def _turns_from_transcription(transcription: TranscriptionResult) -> list[_Turn]:
    turns: list[_Turn] = []
    for segment in transcription.segments:
        words = list(segment.words or [])
        if not words:
            turns.append(
                _Turn(
                    start=float(segment.start),
                    end=float(segment.end),
                    text=str(segment.text or ""),
                    words=[],
                )
            )
            continue
        current: list[TranscriptWord] = []
        for word in words:
            if current:
                gap = float(word.start) - float(current[-1].end)
                span = float(current[-1].end) - float(current[0].start)
                if gap > 0.45 or span > 6.0:
                    turns.append(_turn_from_words(current))
                    current = []
            current.append(word)
        if current:
            turns.append(_turn_from_words(current))
    return [turn for turn in turns if turn.end > turn.start]


def _turn_from_words(words: list[TranscriptWord]) -> _Turn:
    return _Turn(
        start=float(words[0].start),
        end=float(words[-1].end),
        text=" ".join(str(word.text or "").strip() for word in words).strip(),
        words=list(words),
    )


def _kmeans(
    values: np.ndarray, clusters: int, iterations: int = 60, seed: int = 7
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    count = values.shape[0]
    centres = [values[int(rng.integers(0, count))]]
    while len(centres) < clusters:
        distances = np.min(
            np.stack([np.sum((values - centre) ** 2, axis=1) for centre in centres]),
            axis=0,
        )
        total = float(distances.sum())
        if total <= 1e-9:
            centres.append(values[int(rng.integers(0, count))])
            continue
        target = rng.random() * total
        cumulative = np.cumsum(distances)
        index = int(np.searchsorted(cumulative, target))
        centres.append(values[min(count - 1, index)])
    centres_array = np.stack(centres)
    labels = np.zeros(count, dtype=np.int32)
    for _ in range(iterations):
        distances = np.stack(
            [np.sum((values - centre) ** 2, axis=1) for centre in centres_array]
        )
        new_labels = np.argmin(distances, axis=0).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for index in range(clusters):
            members = values[labels == index]
            if len(members):
                centres_array[index] = members.mean(axis=0)
    distances = np.stack(
        [np.sum((values - centre) ** 2, axis=1) for centre in centres_array]
    )
    inertia = float(np.min(distances, axis=0).sum())
    return labels, inertia


def _silhouette(values: np.ndarray, labels: np.ndarray) -> float:
    unique = np.unique(labels)
    if len(unique) < 2:
        return 0.0
    if len(values) > 320:
        indices = np.linspace(0, len(values) - 1, 320).astype(int)
        values = values[indices]
        labels = labels[indices]
        unique = np.unique(labels)
        if len(unique) < 2:
            return 0.0
    distances = np.sqrt(
        np.maximum(
            np.sum((values[:, None, :] - values[None, :, :]) ** 2, axis=2), 0.0
        )
    )
    scores = []
    for index in range(len(values)):
        own = labels[index]
        own_members = labels == own
        own_count = int(own_members.sum())
        if own_count <= 1:
            continue
        a = float(distances[index, own_members].sum() / (own_count - 1))
        b = float("inf")
        for other in unique:
            if other == own:
                continue
            members = labels == other
            if members.any():
                b = min(b, float(distances[index, members].mean()))
        if math.isfinite(b):
            scores.append((b - a) / max(a, b, 1e-6))
    return float(np.mean(scores)) if scores else 0.0


def diarize_transcription(
    audio_path: str | Path,
    transcription: TranscriptionResult,
    *,
    max_speakers: int = 4,
) -> TranscriptionResult:
    """Return a copy of *transcription* with speaker labels on segments."""
    if transcription is None or not transcription.segments:
        return transcription
    turns = _turns_from_transcription(transcription)
    if not turns:
        return transcription
    if len(turns) == 1:
        turns[0].words = list(turns[0].words)
        return _rebuild(transcription, turns, np.zeros(1, dtype=np.int32))
    try:
        reader = _WavReader(audio_path)
    except Exception as exc:
        log.debug("Diarization skipped: %s", exc)
        return transcription
    try:
        features = []
        kept: list[_Turn] = []
        for turn in turns:
            samples = reader.read(turn.start, turn.end)
            vector = turn_features(samples, reader.sample_rate)
            if vector is not None:
                features.append(vector)
                kept.append(turn)
    finally:
        reader.close()
    if len(kept) < 2:
        return transcription
    values = np.stack(features)
    values = (values - values.mean(axis=0)) / (values.std(axis=0) + 1e-6)
    maximum = max(1, min(int(max_speakers), len(kept) - 1))
    best_labels = np.zeros(len(kept), dtype=np.int32)
    best_score = -1.0
    if maximum >= 2:
        for clusters in range(2, maximum + 1):
            labels, _ = _kmeans(values, clusters)
            score = _silhouette(values, labels)
            adjusted = score - 0.22 * (clusters - 2)
            if adjusted > best_score:
                best_score = adjusted
                best_labels = labels
    if best_score < 0.12:
        best_labels = np.zeros(len(kept), dtype=np.int32)
    # Relabel by first appearance so S1 always speaks first.
    remap: dict[int, int] = {}
    ordered = np.zeros_like(best_labels)
    for index, label in enumerate(best_labels):
        if int(label) not in remap:
            remap[int(label)] = len(remap)
        ordered[index] = remap[int(label)]
    return _rebuild(transcription, kept, ordered)


def _rebuild(
    transcription: TranscriptionResult,
    turns: list[_Turn],
    labels: np.ndarray,
) -> TranscriptionResult:
    segments: list[TranscriptSegment] = []
    for turn, label in zip(turns, labels):
        speaker = f"S{int(label) + 1}"
        segments.append(
            TranscriptSegment(
                start=float(turn.start),
                end=float(turn.end),
                text=turn.text,
                words=list(turn.words),
                speaker=speaker,
            )
        )
    segments.sort(key=lambda segment: segment.start)
    return TranscriptionResult(
        language=transcription.language,
        language_probability=transcription.language_probability,
        model=transcription.model,
        device=transcription.device,
        compute_type=transcription.compute_type,
        duration=transcription.duration,
        segments=segments,
    )


def speaker_count(segments: Any, start: float, end: float) -> int:
    speakers = set()
    for segment in segments or []:
        seg_start = float(getattr(segment, "start", 0.0) or 0.0)
        seg_end = float(getattr(segment, "end", 0.0) or 0.0)
        if seg_end < start or seg_start > end:
            continue
        speaker = str(getattr(segment, "speaker", "") or "").strip()
        if speaker:
            speakers.add(speaker)
    return len(speakers)
