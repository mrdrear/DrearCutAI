"""Transparent local personalisation based on explicit user feedback.

This is deliberately a lightweight preference model rather than an invented
"self-training neural network".  It learns category/tag/duration preferences
from likes and dislikes, applies a bounded score correction during ranking and
can be reset by the user at any time.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Iterable, Mapping

from .models import ClipCandidate, ClipRecord, FeedbackEntry


REASON_LABELS = {
    "boring": "Скучный момент",
    "too_long": "Слишком длинный",
    "too_short": "Слишком короткий",
    "no_context": "Не хватает контекста",
    "weak_payoff": "Слабая кульминация",
    "bad_crop": "Плохое кадрирование",
    "not_my_topic": "Не моя тема",
    "duplicate": "Повтор или дубль",
    "other": "Другое",
}


@dataclass
class PreferenceProfile:
    feedback_count: int = 0
    positive_count: int = 0
    negative_count: int = 0
    preferred_duration: float | None = None
    duration_spread: float = 0.0
    category_weights: dict[str, float] = field(default_factory=dict)
    tag_weights: dict[str, float] = field(default_factory=dict)
    reason_counts: dict[str, int] = field(default_factory=dict)
    confidence: float = 0.0

    @property
    def ready(self) -> bool:
        return self.feedback_count >= 2

    def adjustment(
        self,
        category: str,
        tags: Iterable[str] = (),
        duration: float = 0.0,
        base_score: float = 0.0,
    ) -> float:
        """Return a bounded rank correction in the -1.5..1.5 range."""
        if self.feedback_count == 0:
            return 0.0
        confidence = min(1.0, 0.25 + self.feedback_count / 12.0)
        correction = 0.0
        correction += 0.55 * self.category_weights.get(category, 0.0)
        for tag in tags:
            correction += 0.28 * self.tag_weights.get(tag.lower(), 0.0)
        correction = max(-1.35, min(1.35, correction))
        if self.preferred_duration and duration > 0:
            distance = abs(duration - self.preferred_duration)
            tolerance = max(7.0, self.duration_spread * 1.5)
            duration_bonus = 0.35 * math.exp(-((distance / tolerance) ** 2))
            correction += duration_bonus
        return round(correction * confidence, 3)

    def apply_to_clip(self, clip: ClipRecord) -> float:
        adjusted = clip.total_score + self.adjustment(
            clip.category, clip.tags, clip.duration, clip.total_score
        )
        clip.total_score = round(max(0.0, min(10.0, adjusted)), 2)
        return clip.total_score

    def summary(self) -> str:
        if not self.feedback_count:
            return "Персонализация ещё не накопила данных"
        parts = [f"{self.positive_count} 👍 · {self.negative_count} 👎"]
        if self.preferred_duration:
            parts.append(f"комфортная длина ≈ {self.preferred_duration:.0f} с")
        if self.category_weights:
            best = max(self.category_weights.items(), key=lambda item: item[1])
            if best[1] > 0:
                parts.append(f"чаще нравится: {best[0]}")
        return " · ".join(parts)


def build_profile(entries: Iterable[FeedbackEntry]) -> PreferenceProfile:
    entries = [e for e in entries if e.rating in (-1, 1)]
    profile = PreferenceProfile(feedback_count=len(entries))
    if not entries:
        return profile

    category_acc: dict[str, list[float]] = defaultdict(list)
    tag_acc: dict[str, list[float]] = defaultdict(list)
    liked_durations: list[float] = []
    reasons = Counter()

    for entry in entries:
        strength = 1.0 if entry.rating > 0 else -1.0
        profile.positive_count += int(entry.rating > 0)
        profile.negative_count += int(entry.rating < 0)
        if entry.category:
            category_acc[entry.category].append(strength)
        for tag in entry.tags:
            tag_acc[tag.strip().lower()].append(strength)
        for reason in entry.reasons:
            reasons[reason] += 1
        if entry.rating > 0 and entry.duration > 0:
            liked_durations.append(entry.duration)

    profile.category_weights = {
        key: _bounded_mean(values) for key, values in category_acc.items()
    }
    profile.tag_weights = {key: _bounded_mean(values) for key, values in tag_acc.items()}
    profile.reason_counts = dict(reasons)
    if liked_durations:
        profile.preferred_duration = round(mean(liked_durations), 1)
        profile.duration_spread = round(pstdev(liked_durations), 1) if len(liked_durations) > 1 else 6.0
    profile.confidence = round(min(1.0, len(entries) / 12.0), 2)
    return profile


def _bounded_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    value = mean(values)
    # Multiple consistent votes carry more signal, but remain bounded.
    weight = min(1.0, len(values) / 3.0)
    return round(max(-1.0, min(1.0, value * (0.55 + 0.45 * weight))), 3)


def rank_candidates(
    candidates: Iterable[ClipCandidate], profile: PreferenceProfile | None = None
) -> list[ClipCandidate]:
    ordered = list(candidates)
    for candidate in ordered:
        candidate.normalise_scores()
        if profile:
            candidate.total_score = round(
                max(
                    0.0,
                    min(
                        10.0,
                        candidate.total_score
                        + profile.adjustment(
                            candidate.category,
                            candidate.tags,
                            candidate.duration,
                            candidate.total_score,
                        ),
                    ),
                ),
                2,
            )
            candidate.virality_relative = candidate.total_score
    ordered.sort(
        key=lambda c: (c.total_score, c.interest, c.emotion, -c.start), reverse=True
    )
    return ordered


def rerank_records(
    clips: Iterable[ClipRecord], profile: PreferenceProfile | None = None
) -> list[ClipRecord]:
    ordered = list(clips)
    for clip in ordered:
        if profile:
            profile.apply_to_clip(clip)
        # Explicit dislike must always sink below neutral clips.
        if clip.feedback < 0:
            clip.total_score = round(max(0.0, clip.total_score - 2.5), 2)
        elif clip.feedback > 0:
            clip.total_score = round(min(10.0, clip.total_score + 0.5), 2)
    ordered.sort(key=lambda c: (c.total_score, c.interest, -c.start), reverse=True)
    for idx, clip in enumerate(ordered):
        clip.ordinal = idx
    return ordered


def feedback_reasons_text(reasons: Iterable[str]) -> str:
    labels = [REASON_LABELS.get(reason, reason) for reason in reasons]
    return ", ".join(labels) if labels else "Без причины"
