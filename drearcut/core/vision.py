"""Local computer-vision scan: scene cuts, motion, faces, saliency and keyframes.

The VLM supplies semantic understanding; this module supplies the temporal and
visual backbone that lets long videos be searched efficiently.  It processes a
low-resolution proxy derived by FFmpeg at several frames per second instead of
looking at a single arbitrary thumbnail every N seconds.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import tempfile
import time as time_module
from pathlib import Path
from threading import Event
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np

from ..paths import cache_dir, find_ffmpeg
from .media import MediaService
from .models import FaceBox, FrameSample, MediaInfo, SceneBoundary, VisualTimeline
from .tracking import SalientObjectTracker

log = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]


def _no_window_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


class VisualAnalyzer:
    """Analyze the whole video through an adaptive low-resolution proxy."""

    def __init__(self, media: MediaService | None = None):
        self.media = media or MediaService()
        self._cascade: cv2.CascadeClassifier | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze(
        self,
        video_path: str | Path,
        *,
        duration: float = 0.0,
        sample_fps: float = 2.0,
        progress: ProgressCallback | None = None,
        cancel: Event | None = None,
    ) -> VisualTimeline:
        video_path = Path(video_path)
        if not video_path.is_file():
            raise FileNotFoundError(str(video_path))
        sample_fps = max(0.5, min(5.0, float(sample_fps or 2.0)))
        started = time_module.monotonic()
        timeline = VisualTimeline(sample_fps=sample_fps)
        proxy: Path | None = None
        try:
            ffmpeg = find_ffmpeg()
            if ffmpeg:
                proxy = self._build_proxy(
                    video_path, ffmpeg, duration=duration, sample_fps=sample_fps, cancel=cancel
                )
                capture = cv2.VideoCapture(str(proxy))
            else:
                capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise RuntimeError("OpenCV не смог открыть видео для визуального анализа.")
            proxy_fps = capture.get(cv2.CAP_PROP_FPS) or sample_fps
            if not math.isfinite(proxy_fps) or proxy_fps <= 0:
                proxy_fps = sample_fps
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if duration <= 0 and total_frames and proxy_fps:
                duration = total_frames / proxy_fps
            self._load_cascade()
            previous_hist = None
            previous_gray = None
            previous_scene_id = 0
            scene_start = 0.0
            scenes: list[SceneBoundary] = []
            cut_scores: list[tuple[float, float]] = []
            samples: list[FrameSample] = []
            raw_samples: list[FrameSample] = []
            last_face_time = -999.0
            last_sample_time = -999.0
            persisted_interval = 1.0 / max(0.5, min(1.5, sample_fps))
            frame_index = 0
            if progress:
                progress(0.01, "Визуальный анализ видео")

            while True:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("Визуальный анализ отменён")
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                frame_time = frame_index / proxy_fps
                if duration and frame_time > duration + 0.05:
                    break
                if frame.shape[0] < 8 or frame.shape[1] < 8:
                    frame_index += 1
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray_small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
                hist = cv2.calcHist(
                    [cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)], [0, 1], None, [24, 12], [0, 180, 0, 256]
                )
                cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
                scene_score = 0.0
                if previous_hist is not None:
                    correlation = cv2.compareHist(previous_hist, hist, cv2.HISTCMP_CORREL)
                    scene_score = max(0.0, 1.0 - float(correlation))
                motion = 0.0
                if previous_gray is not None:
                    diff = cv2.absdiff(gray_small, previous_gray)
                    motion = float(np.mean(diff)) / 255.0
                # Cut detection is normalised against the local distribution below.
                if previous_hist is not None:
                    cut_scores.append((frame_time, scene_score))

                if frame_time - last_face_time >= 0.35:
                    faces = self._detect_faces(gray)
                    last_face_time = frame_time
                else:
                    faces = []
                saliency_x, saliency_y = self._saliency_center(frame, faces)
                sample = FrameSample(
                    time=round(frame_time, 3),
                    motion=round(min(1.0, motion * 3.5), 4),
                    brightness=round(float(np.mean(gray)) / 255.0, 4),
                    blur=round(float(cv2.Laplacian(gray_small, cv2.CV_64F).var()), 2),
                    faces=faces,
                    scene_id=previous_scene_id,
                    saliency_x=round(saliency_x, 4),
                    saliency_y=round(saliency_y, 4),
                )
                raw_samples.append(sample)
                if frame_time - last_sample_time >= persisted_interval - 0.01:
                    samples.append(sample)
                    last_sample_time = frame_time
                previous_hist = hist
                previous_gray = gray_small
                frame_index += 1
                if progress and frame_index % 20 == 0:
                    fraction = (frame_time / duration) if duration else min(0.95, frame_index / max(1, total_frames))
                    progress(min(0.96, 0.03 + fraction * 0.92), f"Визуальный анализ · {frame_time:.0f} с")
            capture.release()

            # Detect scene boundaries from the distribution of histogram changes.
            cuts = self._detect_cuts(cut_scores)
            if duration <= 0:
                duration = raw_samples[-1].time if raw_samples else 0.0
            cuts = [cut for cut in cuts if 0.0 < cut < max(0.1, duration - 0.2)]
            boundaries = [0.0] + cuts
            if duration > 0:
                boundaries.append(duration)
            for idx in range(len(boundaries) - 1):
                start = boundaries[idx]
                end = boundaries[idx + 1]
                if end - start < 0.05:
                    continue
                score = self._cut_score(cut_scores, start) if idx else 0.0
                scenes.append(SceneBoundary(start=round(start, 3), end=round(end, 3), score=round(score, 4)))
            for sample in samples:
                sample.scene_id = self._scene_for_time(scenes, sample.time)
            timeline.samples = samples
            timeline.scenes = scenes or [SceneBoundary(start=0.0, end=round(duration, 3), score=0.0)]
            timeline.analyzed_seconds = round(duration or (samples[-1].time if samples else 0.0), 2)
            timeline.notes.append("Сцены и лица определяются локально через OpenCV/FFmpeg.")
            if not samples:
                timeline.notes.append("Визуальные сэмплы не получены.")
            log.info(
                "Visual analysis finished in %.1f s: %d samples, %d scenes, %.0f s",
                time_module.monotonic() - started,
                len(samples),
                len(scenes),
                timeline.analyzed_seconds,
            )
            if progress:
                progress(1.0, f"Визуальный анализ готов · {len(scenes)} сцен")
            return timeline
        finally:
            if proxy:
                proxy.unlink(missing_ok=True)

    def extract_keyframes(
        self,
        video_path: str | Path,
        times: Sequence[float],
        output_dir: str | Path,
        *,
        width: int = 768,
        cancel: Event | None = None,
    ) -> list[Path]:
        """Accurately extract selected frames for VLM inspection."""
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            return self._extract_with_opencv(video_path, times, output_dir, width=width)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results: list[Path] = []
        media = self.media
        for idx, at in enumerate(times):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Извлечение кадров отменено")
            destination = output_dir / f"frame_{idx:04d}_{float(at):.2f}.jpg"
            try:
                media.extract_frame(video_path, max(0.0, float(at)), destination, width=width)
                if destination.is_file():
                    results.append(destination)
            except Exception:
                log.warning("Failed to extract frame at %.2fs", at, exc_info=True)
        if not results:
            return self._extract_with_opencv(video_path, times, output_dir, width=width)
        return results

    @staticmethod
    def generate_crop_samples(
        video_path: str | Path,
        start: float,
        end: float,
        *,
        sample_fps: float = 3.0,
        cancel: Event | None = None,
        object_tracking: bool = True,
    ) -> list[FrameSample]:
        """Detailed face/object sampling for the selected clip's crop path."""
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            return []
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        start = max(0.0, start)
        end = max(start, end)
        step = max(1, int(round(fps / max(0.5, sample_fps))))
        capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
        cascade = _load_haar_cascade()
        tracker = SalientObjectTracker() if object_tracking else None
        samples: list[FrameSample] = []
        index = 0
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    break
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                current = float(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
                if current > end + 0.1:
                    break
                if index % step == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = _detect_faces_with(cascade, gray)
                    tracked = None
                    if tracker is not None:
                        if faces:
                            tracker.reset()
                        else:
                            tracked = tracker.update(frame)
                    if tracked is not None:
                        sx, sy = tracked
                    else:
                        sx, sy = VisualAnalyzer._saliency_center(frame, faces)
                    samples.append(
                        FrameSample(
                            time=max(0.0, current - start),
                            faces=faces,
                            saliency_x=round(sx, 4),
                            saliency_y=round(sy, 4),
                        )
                    )
                elif tracker is not None:
                    tracker.update(frame)
                index += 1
        finally:
            capture.release()
        return samples

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _build_proxy(
        self,
        source: Path,
        ffmpeg: Path,
        *,
        duration: float,
        sample_fps: float,
        cancel: Event | None,
    ) -> Path:
        target = cache_dir("analysis_proxies") / f"proxy_{os.getpid()}_{int(time_module.time()*1000)}.avi"
        duration_args = ["-t", f"{max(1.0, duration):.3f}"] if duration > 0 else []
        command = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(source),
            *duration_args,
            "-vf",
            f"fps={sample_fps:.3f},scale=480:-2:flags=fast_bilinear",
            "-an",
            "-sn",
            "-dn",
            "-c:v",
            "mjpeg",
            "-q:v",
            "7",
            "-pix_fmt",
            "yuvj420p",
            "-y",
            str(target),
        ]
        try:
            process = subprocess.run(
                command,
                capture_output=True,
                timeout=max(120, int((duration or 3600) / 8)),
                creationflags=_no_window_flags(),
                text=True,
                errors="replace",
            )
            if process.returncode != 0 or not target.is_file() or target.stat().st_size < 1024:
                raise RuntimeError((process.stderr or "FFmpeg proxy failed")[-800:])
            return target
        except Exception as exc:
            target.unlink(missing_ok=True)
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Визуальный анализ отменён") from exc
            log.warning("Proxy generation failed; falling back to direct OpenCV decode: %s", exc)
            return self._direct_proxy_fallback(source, duration)

    def _direct_proxy_fallback(self, source: Path, duration: float) -> Path:
        # No FFmpeg: write a lightweight lower-FPS MJPEG proxy with OpenCV.
        target = cache_dir("analysis_proxies") / f"proxy_cv_{os.getpid()}_{int(time_module.time()*1000)}.avi"
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError("Не удалось открыть видео.")
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(fps / 2.0)))
        writer = cv2.VideoWriter(
            str(target), cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (480, 270)
        )
        try:
            idx = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if idx % step == 0:
                    writer.write(cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA))
                idx += 1
                if duration and idx / fps > duration:
                    break
        finally:
            capture.release()
            writer.release()
        if not target.is_file() or target.stat().st_size < 1024:
            raise RuntimeError("Не удалось подготовить видео для визуального анализа.")
        return target

    def _load_cascade(self) -> None:
        if self._cascade is None:
            self._cascade = _load_haar_cascade()

    def _detect_faces(self, gray: np.ndarray) -> list[FaceBox]:
        return _detect_faces_with(self._cascade, gray)

    @staticmethod
    def _saliency_center(frame: np.ndarray, faces: Sequence[FaceBox]) -> tuple[float, float]:
        if faces:
            # Favour the largest/most confident face; a group's union is handled during crop.
            best = max(faces, key=lambda f: (f.area * (0.5 + f.confidence), f.cy > 0.2))
            return best.cx, best.cy
        # Edge-density saliency for gameplay / screen recordings.
        try:
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 60, 160)
            m = cv2.moments(edges)
            if m["m00"] > 40:
                return float(m["m10"] / m["m00"]) / 160.0, float(m["m01"] / m["m00"]) / 90.0
        except Exception:
            pass
        return 0.5, 0.5

    @staticmethod
    def _detect_cuts(scores: list[tuple[float, float]]) -> list[float]:
        if not scores:
            return []
        values = np.array([s for _, s in scores], dtype=np.float32)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median))) + 1e-6
        threshold = max(0.23, median + 5.0 * mad)
        cuts: list[float] = []
        for at, score in scores:
            if score < threshold:
                continue
            if cuts and at - cuts[-1] < 0.55:
                continue
            cuts.append(round(float(at), 3))
        return cuts

    @staticmethod
    def _cut_score(scores: list[tuple[float, float]], at: float) -> float:
        for t, value in scores:
            if abs(t - at) < 0.4:
                return float(value)
        return 0.0

    @staticmethod
    def _scene_for_time(scenes: Sequence[SceneBoundary], at: float) -> int:
        for idx, scene in enumerate(scenes):
            if scene.start <= at < scene.end:
                return idx
        return max(0, len(scenes) - 1)

    def _extract_with_opencv(
        self,
        video_path: str | Path,
        times: Sequence[float],
        output_dir: str | Path,
        *,
        width: int = 768,
    ) -> list[Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            return []
        results: list[Path] = []
        try:
            for idx, at in enumerate(times):
                capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(at)) * 1000.0)
                ok, frame = capture.read()
                if not ok or frame is None:
                    continue
                height = int(frame.shape[0] * (width / frame.shape[1]))
                resized = cv2.resize(frame, (width, max(2, height)), interpolation=cv2.INTER_AREA)
                destination = output_dir / f"frame_{idx:04d}_{float(at):.2f}.jpg"
                cv2.imwrite(str(destination), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if destination.is_file():
                    results.append(destination)
        finally:
            capture.release()
        return results


def _load_haar_cascade() -> cv2.CascadeClassifier:
    from ..paths import resources_dir

    candidates = [
        resources_dir() / "models" / "haarcascade_frontalface_default.xml",
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml",
    ]
    for path in candidates:
        if path.is_file():
            if str(path).isascii():
                cascade = cv2.CascadeClassifier(str(path))
                if not cascade.empty():
                    return cascade
            # OpenCV's FileStorage cannot open non-ASCII paths.  The project
            # may live under a Cyrillic folder (and portable builds follow it),
            # so retry from the ASCII system temp directory.
            try:
                import shutil
                import tempfile

                fallback = (
                    Path(tempfile.gettempdir())
                    / "drearcut_haarcascade_frontalface_default.xml"
                )
                if (
                    not fallback.is_file()
                    or fallback.stat().st_size != path.stat().st_size
                ):
                    shutil.copyfile(path, fallback)
                cascade = cv2.CascadeClassifier(str(fallback))
                if not cascade.empty():
                    return cascade
            except OSError:
                log.debug("Could not stage face cascade in temp", exc_info=True)
    log.warning("Haar face cascade not found; face tracking disabled")
    return cv2.CascadeClassifier()


def _detect_faces_with(cascade: cv2.CascadeClassifier, gray: np.ndarray) -> list[FaceBox]:
    if cascade is None or cascade.empty():
        return []
    height, width = gray.shape[:2]
    try:
        detections = cascade.detectMultiScale(
            gray,
            scaleFactor=1.12,
            minNeighbors=5,
            minSize=(max(24, int(height * 0.06)), max(24, int(height * 0.06))),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
    except Exception:
        return []
    faces: list[FaceBox] = []
    for x, y, w, h in detections:
        conf = 0.72
        faces.append(
            FaceBox(
                x=float(x) / width,
                y=float(y) / height,
                w=float(w) / width,
                h=float(h) / height,
                confidence=conf,
            )
        )
    faces.sort(key=lambda f: f.area, reverse=True)
    return faces[:8]


def visual_salience(
    samples: Sequence[FrameSample], start: float, end: float
) -> float:
    """Return 0..1 visual activity/saliency for a time range."""
    relevant = [s for s in samples if start <= s.time <= end]
    if not relevant:
        return 0.0
    motion = np.mean([s.motion for s in relevant])
    faces = np.mean([len(s.faces) for s in relevant]) / 3.0
    scene_ids = len({s.scene_id for s in relevant})
    score = motion * 0.55 + min(1.0, faces) * 0.25 + min(1.0, scene_ids / 5.0) * 0.2
    return float(np.clip(score, 0.0, 1.0))


def crop_centers(samples: Sequence[FrameSample]) -> list[tuple[float, float]]:
    """Time → normalised horizontal centre trajectory for previews/cropping."""
    return [(s.time, s.faces[0].cx if s.faces else s.saliency_x) for s in samples]

