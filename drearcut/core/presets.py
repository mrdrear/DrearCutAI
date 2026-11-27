"""Platform presets for short-form video export."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass(frozen=True)
class PlatformPreset:
    id: str
    name: str
    short_name: str
    width: int
    height: int
    fps: int
    default_duration: int
    min_duration: int
    max_duration: int
    video_bitrate: str
    audio_bitrate: str
    subtitle_style: str
    safe_top: int
    safe_bottom: int
    description: str
    accent: str = "#8B5CF6"
    custom: bool = False

    @property
    def aspect(self) -> float:
        return self.width / self.height

    @property
    def resolution_label(self) -> str:
        return f"{self.width}×{self.height}"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["resolution_label"] = self.resolution_label
        return payload


PRESETS: tuple[PlatformPreset, ...] = (
    PlatformPreset(
        id="tiktok",
        name="TikTok",
        short_name="TikTok",
        width=1080,
        height=1920,
        fps=30,
        default_duration=35,
        min_duration=8,
        max_duration=180,
        video_bitrate="8M",
        audio_bitrate="192k",
        subtitle_style="neon",
        safe_top=190,
        safe_bottom=330,
        description="Вертикальные динамичные клипы с крупными субтитрами",
        accent="#A855F7",
    ),
    PlatformPreset(
        id="shorts",
        name="YouTube Shorts",
        short_name="Shorts",
        width=1080,
        height=1920,
        fps=30,
        default_duration=45,
        min_duration=10,
        max_duration=180,
        video_bitrate="10M",
        audio_bitrate="192k",
        subtitle_style="clean",
        safe_top=160,
        safe_bottom=280,
        description="Вертикальный формат с чистым заголовком и сбалансированным звуком",
        accent="#F43F5E",
    ),
    PlatformPreset(
        id="reels",
        name="Instagram Reels",
        short_name="Reels",
        width=1080,
        height=1920,
        fps=30,
        default_duration=40,
        min_duration=8,
        max_duration=90,
        video_bitrate="9M",
        audio_bitrate="192k",
        subtitle_style="bold",
        safe_top=220,
        safe_bottom=320,
        description="Плавное кадрирование и выразительные подписи",
        accent="#EC4899",
    ),
    PlatformPreset(
        id="square",
        name="Универсальный 1:1",
        short_name="1:1",
        width=1080,
        height=1080,
        fps=30,
        default_duration=40,
        min_duration=8,
        max_duration=180,
        video_bitrate="8M",
        audio_bitrate="192k",
        subtitle_style="minimal",
        safe_top=80,
        safe_bottom=180,
        description="Квадратный формат для ленты и кросс-постинга",
        accent="#06B6D4",
    ),
    PlatformPreset(
        id="custom",
        name="Свой формат",
        short_name="Свой",
        width=1080,
        height=1920,
        fps=30,
        default_duration=40,
        min_duration=5,
        max_duration=600,
        video_bitrate="8M",
        audio_bitrate="192k",
        subtitle_style="neon",
        safe_top=160,
        safe_bottom=300,
        description="Собственные размеры, длительность и качество",
        accent="#7C3AED",
        custom=True,
    ),
)

PRESET_MAP = {preset.id: preset for preset in PRESETS}

DURATION_LABELS = (
    (15, "Коротко"),
    (30, "Стандарт"),
    (60, "Длиннее"),
    (120, "Максимум"),
)


def list_presets() -> list[PlatformPreset]:
    return list(PRESETS)


def get_preset(preset_id: str, overrides: dict[str, Any] | None = None) -> PlatformPreset:
    base = PRESET_MAP.get(preset_id, PRESET_MAP["tiktok"])
    if not overrides:
        return base
    allowed = {
        "name",
        "width",
        "height",
        "fps",
        "default_duration",
        "min_duration",
        "max_duration",
        "video_bitrate",
        "audio_bitrate",
        "subtitle_style",
        "safe_top",
        "safe_bottom",
    }
    values = {k: v for k, v in overrides.items() if k in allowed}
    if not values:
        return base
    merged = asdict(base)
    merged.update(values)
    merged["custom"] = True
    merged["id"] = base.id if base.custom else f"{base.id}_custom"
    return PlatformPreset(**merged)


def clamp_duration(preset: PlatformPreset, duration: float) -> float:
    return max(float(preset.min_duration), min(float(preset.max_duration), float(duration)))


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
