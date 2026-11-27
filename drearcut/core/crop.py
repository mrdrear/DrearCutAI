"""Smooth intelligent vertical-crop planning for 9:16 short-form exports.

Face boxes are sampled around the selected clip, converted into a target centre
trajectory and smoothed with a dead zone + speed limit so the virtual camera
never snaps.  Wide conversations are detected and can gracefully fall back to
a blurred-background fit instead of cutting participants out of frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .models import FaceBox, FrameSample, clamp


@dataclass
class CropSample:
    time: float
    cx: float = 0.5
    cy: float = 0.5
    confidence: float = 0.0
    face_count: int = 0
    wide_group: bool = False


@dataclass
class CropKeyframe:
    time: float
    x: float
    y: float
    zoom: float = 1.0


@dataclass
class CropPlan:
    mode: str = "auto"  # auto | center | fit_blur
    keyframes: list[CropKeyframe] = field(default_factory=list)
    source_width: int = 0
    source_height: int = 0
    target_width: int = 1080
    target_height: int = 1920
    zoom: float = 1.0
    notes: list[str] = field(default_factory=list)

    @property
    def target_aspect(self) -> float:
        return self.target_width / self.target_height if self.target_height else 9 / 16

    @property
    def base_crop(self) -> tuple[float, float]:
        return base_crop_size(
            self.source_width, self.source_height, self.target_aspect, self.zoom
        )

    def centre_at(self, time_seconds: float) -> tuple[float, float]:
        if not self.keyframes:
            return 0.5, 0.5
        if time_seconds <= self.keyframes[0].time:
            key = self.keyframes[0]
            return key.x, key.y
        if time_seconds >= self.keyframes[-1].time:
            key = self.keyframes[-1]
            return key.x, key.y
        for left, right in zip(self.keyframes, self.keyframes[1:]):
            if left.time <= time_seconds <= right.time:
                span = max(1e-6, right.time - left.time)
                t = (time_seconds - left.time) / span
                # Smoothstep interpolation avoids velocity discontinuities.
                t = t * t * (3 - 2 * t)
                return (
                    left.x + (right.x - left.x) * t,
                    left.y + (right.y - left.y) * t,
                )
        return self.keyframes[-1].x, self.keyframes[-1].y


def base_crop_size(
    source_width: int, source_height: int, target_aspect: float, zoom: float = 1.0
) -> tuple[float, float]:
    if source_width <= 0 or source_height <= 0:
        return 1.0, 1.0
    source_aspect = source_width / source_height
    if source_aspect >= target_aspect:
        crop_h = float(source_height)
        crop_w = source_height * target_aspect
    else:
        crop_w = float(source_width)
        crop_h = source_width / target_aspect
    zoom = clamp(float(zoom or 1.0), 1.0, 3.0)
    return max(1.0, crop_w / zoom), max(1.0, crop_h / zoom)


def samples_from_vision(
    samples: Sequence[FrameSample], duration: float
) -> list[CropSample]:
    result: list[CropSample] = []
    for sample in samples:
        faces = [
            face
            for face in sample.faces
            if face.w > 0.01 and face.h > 0.01 and 0.0 <= face.cx <= 1.0
        ]
        if faces:
            weights = np.array(
                [max(0.01, face.area * (0.5 + face.confidence)) for face in faces],
                dtype=np.float32,
            )
            cx = float(sum(f.cx * w for f, w in zip(faces, weights)) / weights.sum())
            cy = float(sum(f.cy * w for f, w in zip(faces, weights)) / weights.sum())
            if len(faces) >= 2:
                group_wide = (max(f.cx for f in faces) - min(f.cx for f in faces)) > 0.46
            else:
                group_wide = False
            confidence = min(1.0, 0.35 + sum(f.confidence for f in faces) / len(faces))
            result.append(
                CropSample(
                    time=max(0.0, sample.time),
                    cx=clamp(cx, 0.0, 1.0),
                    cy=clamp(cy, 0.0, 1.0),
                    confidence=confidence,
                    face_count=len(faces),
                    wide_group=group_wide,
                )
            )
        else:
            result.append(
                CropSample(
                    time=max(0.0, sample.time),
                    cx=clamp(sample.saliency_x, 0.0, 1.0),
                    cy=clamp(sample.saliency_y, 0.0, 1.0),
                    confidence=0.2,
                    face_count=0,
                )
            )
    result.sort(key=lambda s: s.time)
    # De-duplicate equal timestamps (keeps first).
    deduped: list[CropSample] = []
    for sample in result:
        if deduped and abs(deduped[-1].time - sample.time) < 1e-3:
            continue
        deduped.append(sample)
    return deduped


def build_crop_plan(
    samples: Sequence[FrameSample],
    duration: float,
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
    *,
    mode: str = "auto",
    manual_center: float = 0.5,
    zoom: float = 1.0,
) -> CropPlan:
    mode = (mode or "auto").lower()
    if mode in ("off", "original"):
        mode = "fit_blur"
    if mode == "blur":
        mode = "fit_blur"
    plan = CropPlan(
        mode=mode if mode in ("auto", "center", "fit_blur") else "auto",
        source_width=source_width,
        source_height=source_height,
        target_width=target_width,
        target_height=target_height,
        zoom=clamp(float(zoom or 1.0), 1.0, 3.0),
    )
    crop_w, crop_h = plan.base_crop
    half_w = crop_w / source_width / 2.0 if source_width else 0.5
    half_h = crop_h / source_height / 2.0 if source_height else 0.5
    if plan.mode == "fit_blur":
        plan.keyframes = [CropKeyframe(0.0, 0.5, 0.5, plan.zoom)]
        plan.notes.append("Показан весь кадр с размытым фоном — участники не обрезаны.")
        return plan
    if plan.mode == "center":
        cx = clamp(manual_center, half_w, 1.0 - half_w)
        cy = 0.5 if crop_h >= source_height - 1 else 0.5
        cy = clamp(cy, half_h, 1.0 - half_h)
        plan.keyframes = [
            CropKeyframe(0.0, cx, cy, plan.zoom),
            CropKeyframe(max(0.01, duration), cx, cy, plan.zoom),
        ]
        return plan

    smoothed = samples_from_vision(samples, duration)
    if not smoothed:
        cx = clamp(manual_center, half_w, 1.0 - half_w)
        cy = 0.5 if crop_h >= source_height - 1 else 0.5
        cy = clamp(cy, half_h, 1.0 - half_h)
        plan.keyframes = [CropKeyframe(0.0, cx, cy, plan.zoom)]
        plan.notes.append("Лица не найдены — используется статичная композиция.")
        return plan

    wide_ratio = sum(1 for sample in smoothed if sample.wide_group) / len(smoothed)
    if wide_ratio > 0.55 and source_width > source_height * plan.target_aspect:
        plan.mode = "fit_blur"
        plan.keyframes = [CropKeyframe(0.0, 0.5, 0.5, plan.zoom)]
        plan.notes.append(
            "В кадре несколько удалённых участников — выбран режим с размытым фоном, чтобы никого не обрезать."
        )
        return plan

    times = np.array([s.time for s in smoothed], dtype=np.float64)
    xs = np.array([s.cx for s in smoothed], dtype=np.float64)
    ys = np.array([s.cy for s in smoothed], dtype=np.float64)
    conf = np.array([s.confidence for s in smoothed], dtype=np.float64)

    # Median filter suppresses face-detector jitter; confidence-weighted blend
    # keeps low-confidence saliency guesses from dragging the camera.
    def median_filter(values: np.ndarray, window: int = 5) -> np.ndarray:
        if len(values) < 3:
            return values.copy()
        radius = window // 2
        result = values.copy()
        for idx in range(len(values)):
            lo = max(0, idx - radius)
            hi = min(len(values), idx + radius + 1)
            result[idx] = float(np.median(values[lo:hi]))
        return result

    xs = median_filter(xs)
    ys = median_filter(ys)
    xs = np.clip(xs, half_w, 1.0 - half_w)
    ys = np.clip(ys, half_h, 1.0 - half_h)

    # Centre path is generated at ~10 Hz, independent from detection rate.
    grid_dt = 0.1
    grid_times = np.arange(0.0, max(0.1, duration) + grid_dt * 0.5, grid_dt)
    interp_x = np.interp(grid_times, times, xs, left=xs[0], right=xs[-1])
    interp_y = np.interp(grid_times, times, ys, left=ys[0], right=ys[-1])
    tau = 0.34
    smooth_x = np.empty_like(interp_x)
    smooth_y = np.empty_like(interp_y)
    smooth_x[0] = interp_x[0]
    smooth_y[0] = interp_y[0]
    max_speed = 0.55  # normalized frame widths per second
    dead_zone = 0.008
    for idx in range(1, len(grid_times)):
        dt = max(1e-3, float(grid_times[idx] - grid_times[idx - 1]))
        alpha = clamp(dt / tau, 0.08, 0.85)
        target_x = interp_x[idx]
        target_y = interp_y[idx]
        dx = target_x - smooth_x[idx - 1]
        dy = target_y - smooth_y[idx - 1]
        if abs(dx) < dead_zone:
            dx = 0.0
        if abs(dy) < dead_zone:
            dy = 0.0
        step_x = dx * alpha
        step_y = dy * alpha
        limit = max_speed * dt
        magnitude = math.hypot(step_x, step_y)
        if magnitude > limit > 0:
            step_x *= limit / magnitude
            step_y *= limit / magnitude
        smooth_x[idx] = clamp(smooth_x[idx - 1] + step_x, half_w, 1.0 - half_w)
        smooth_y[idx] = clamp(smooth_y[idx - 1] + step_y, half_h, 1.0 - half_h)

    # Decimate to a compact plan while preserving every meaningful turn.
    key_times = [0.0]
    for idx in range(2, len(grid_times) - 1):
        if abs(smooth_x[idx] - smooth_x[idx - 1]) > 0.0015 or abs(
            smooth_y[idx] - smooth_y[idx - 1]
        ) > 0.0015:
            key_times.append(float(grid_times[idx]))
    key_times.append(float(grid_times[-1]))
    if len(key_times) > 900:
        stride = max(1, len(key_times) // 900)
        key_times = key_times[::stride] + [key_times[-1]]
    for at in key_times:
        idx = int(round(at / grid_dt))
        idx = max(0, min(len(grid_times) - 1, idx))
        plan.keyframes.append(
            CropKeyframe(
                time=float(grid_times[idx]),
                x=float(smooth_x[idx]),
                y=float(smooth_y[idx]),
                zoom=plan.zoom,
            )
        )
    if not plan.keyframes:
        plan.keyframes = [CropKeyframe(0.0, 0.5, 0.5, plan.zoom)]
    plan.notes.append("Плавное отслеживание активного лица/объекта с ограничением скорости камеры.")
    return plan


def fit_rect(
    source_w: int,
    source_h: int,
    canvas_w: int,
    canvas_h: int,
    mode: str = "contain",
) -> tuple[int, int, int, int]:
    """Return (x, y, w, h) for contain/cover placement on a canvas."""
    if source_w <= 0 or source_h <= 0:
        return 0, 0, canvas_w, canvas_h
    scale = (
        min(canvas_w / source_w, canvas_h / source_h)
        if mode == "contain"
        else max(canvas_w / source_w, canvas_h / source_h)
    )
    width = max(2, int(round(source_w * scale)))
    height = max(2, int(round(source_h * scale)))
    width -= width % 2
    height -= height % 2
    return (canvas_w - width) // 2, (canvas_h - height) // 2, width, height
