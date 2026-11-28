"""SQLite persistence for projects, clips, feedback, exports and checkpoints."""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from ..paths import data_root
from .database_migrations import SCHEMA_VERSION, migrate
from .models import (
    AnalysisBundle,
    ClipCandidate,
    ClipRecord,
    ExportRecord,
    FeedbackEntry,
    JobRecord,
    MediaInfo,
    ProjectRecord,
    new_id,
    utc_now,
)

log = logging.getLogger(__name__)

JSON_FIELDS = {
    "tags_json",
    "feedback_reasons_json",
    "payload_json",
    "clip_ids_json",
    "files_json",
    "analysis_json",
    "value_json",
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _load_json(value: str | None, default: Any = None) -> Any:
    if value in (None, ""):
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


class Database:
    """A small thread-safe repository. Every operation uses its own connection."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else data_root() / "drearcut.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_lock = threading.Lock()
        self._initialized = False
        self.initialize()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 30000")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self._init_lock:
            if self._initialized:
                return
            with self.connection() as conn:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = NORMAL")
                migrate(conn)
                conn.execute(
                    "INSERT OR IGNORE INTO app_meta(key, value) VALUES('created_at', ?)",
                    (utc_now(),),
                )
            self._initialized = True
            log.info("Database ready at %s (schema %s)", self.path, SCHEMA_VERSION)

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------
    def create_project(self, project: ProjectRecord) -> ProjectRecord:
        project.updated_at = project.updated_at or utc_now()
        project.last_opened_at = project.last_opened_at or utc_now()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO projects(
                    id, name, source_path, duration, width, height, fps, has_audio,
                    thumbnail_path, status, progress, stage, error, preset_id,
                    clip_count, analysis_json, created_at, updated_at, last_opened_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    project.id,
                    project.name,
                    project.source_path,
                    project.duration,
                    project.width,
                    project.height,
                    project.fps,
                    int(project.has_audio),
                    project.thumbnail_path,
                    project.status,
                    project.progress,
                    project.stage,
                    project.error,
                    project.preset_id,
                    project.clip_count,
                    project.analysis_json,
                    project.created_at,
                    project.updated_at,
                    project.last_opened_at,
                ),
            )
        return project

    @staticmethod
    def _project_from_row(row: sqlite3.Row) -> ProjectRecord:
        return ProjectRecord(
            id=row["id"],
            name=row["name"] or "",
            source_path=row["source_path"] or "",
            duration=float(row["duration"] or 0),
            width=int(row["width"] or 0),
            height=int(row["height"] or 0),
            fps=float(row["fps"] or 0),
            has_audio=bool(row["has_audio"]),
            thumbnail_path=row["thumbnail_path"] or "",
            status=row["status"] or "new",
            progress=float(row["progress"] or 0),
            stage=row["stage"] or "",
            error=row["error"] or "",
            preset_id=row["preset_id"] or "tiktok",
            clip_count=int(row["clip_count"] or 0),
            analysis_json=row["analysis_json"] or "",
            created_at=row["created_at"] or "",
            updated_at=row["updated_at"] or "",
            last_opened_at=row["last_opened_at"] or "",
        )

    def list_projects(self, limit: int = 100, search: str = "") -> list[ProjectRecord]:
        query = "SELECT * FROM projects"
        args: list[Any] = []
        if search:
            query += " WHERE name LIKE ? OR source_path LIKE ?"
            args.extend([f"%{search}%", f"%{search}%"])
        query += " ORDER BY last_opened_at DESC, created_at DESC LIMIT ?"
        args.append(int(limit))
        with self.connection() as conn:
            return [self._project_from_row(r) for r in conn.execute(query, args)]

    def get_project(self, project_id: str) -> ProjectRecord | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            return self._project_from_row(row) if row else None

    def update_project(self, project: ProjectRecord) -> None:
        project.updated_at = utc_now()
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE projects SET name=?, source_path=?, duration=?, width=?, height=?,
                    fps=?, has_audio=?, thumbnail_path=?, status=?, progress=?, stage=?,
                    error=?, preset_id=?, clip_count=?, analysis_json=?, updated_at=?,
                    last_opened_at=?
                WHERE id=?
                """,
                (
                    project.name,
                    project.source_path,
                    project.duration,
                    project.width,
                    project.height,
                    project.fps,
                    int(project.has_audio),
                    project.thumbnail_path,
                    project.status,
                    project.progress,
                    project.stage,
                    project.error,
                    project.preset_id,
                    project.clip_count,
                    project.analysis_json,
                    project.updated_at,
                    project.last_opened_at,
                    project.id,
                ),
            )

    def update_project_fields(self, project_id: str, **fields: Any) -> None:
        allowed = {
            "name",
            "source_path",
            "duration",
            "width",
            "height",
            "fps",
            "has_audio",
            "thumbnail_path",
            "status",
            "progress",
            "stage",
            "error",
            "preset_id",
            "clip_count",
            "analysis_json",
            "last_opened_at",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        updates["updated_at"] = utc_now()
        if "has_audio" in updates:
            updates["has_audio"] = int(bool(updates["has_audio"]))
        assignments = ", ".join(f"{key}=?" for key in updates)
        with self.connection() as conn:
            conn.execute(
                f"UPDATE projects SET {assignments} WHERE id=?",
                list(updates.values()) + [project_id],
            )

    def touch_project(self, project_id: str) -> None:
        now = utc_now()
        with self.connection() as conn:
            conn.execute(
                "UPDATE projects SET last_opened_at=?, updated_at=? WHERE id=?",
                (now, now, project_id),
            )

    def delete_project(self, project_id: str) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))

    # ------------------------------------------------------------------
    # Analysis / clips
    # ------------------------------------------------------------------
    def save_analysis(
        self,
        project_id: str,
        bundle: AnalysisBundle,
        clips: Sequence[ClipRecord],
        status: str = "ready",
    ) -> None:
        now = utc_now()
        analysis_json = bundle.to_json()
        with self.connection() as conn:
            conn.execute("DELETE FROM clips WHERE project_id = ?", (project_id,))
            for idx, clip in enumerate(clips):
                clip.project_id = project_id
                clip.ordinal = idx
                clip.duration = clip.duration_from_bounds
                conn.execute(
                    """
                    INSERT INTO clips(
                        id, project_id, ordinal, title, summary, explanation, category,
                        tags_json, start, end, ai_start, ai_end, duration, emotion,
                        surprise, interest, context_score, total_score, transcript,
                        thumbnail_path, preview_path, subtitle_path, cleanup_json, analysis_model,
                        crop_mode, crop_center, crop_zoom, feedback, feedback_reasons_json,
                        feedback_note, edited, created_at, updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    self._clip_params(clip),
                )
            conn.execute(
                """
                UPDATE projects SET status=?, progress=1.0, stage='Готово', error='',
                    analysis_json=?, clip_count=?, updated_at=?, last_opened_at=?
                WHERE id=?
                """,
                (status, analysis_json, len(clips), now, now, project_id),
            )
        log.info("Saved %d clips for project %s", len(clips), project_id)

    @staticmethod
    def _clip_params(clip: ClipRecord) -> tuple[Any, ...]:
        return (
            clip.id,
            clip.project_id,
            clip.ordinal,
            clip.title,
            clip.summary,
            clip.explanation,
            clip.category,
            _json(clip.tags),
            clip.start,
            clip.end,
            clip.ai_start,
            clip.ai_end,
            clip.duration,
            clip.emotion,
            clip.surprise,
            clip.interest,
            clip.context_score,
            clip.total_score,
            clip.transcript,
            clip.thumbnail_path,
            clip.preview_path,
            clip.subtitle_path,
            clip.cleanup_json,
            clip.analysis_model,
            clip.crop_mode,
            clip.crop_center,
            clip.crop_zoom,
            clip.feedback,
            _json(clip.feedback_reasons),
            clip.feedback_note,
            int(clip.edited),
            clip.created_at,
            clip.updated_at,
        )

    @staticmethod
    def _clip_from_row(row: sqlite3.Row) -> ClipRecord:
        return ClipRecord(
            id=row["id"],
            project_id=row["project_id"],
            ordinal=int(row["ordinal"] or 0),
            title=row["title"] or "",
            summary=row["summary"] or "",
            explanation=row["explanation"] or "",
            category=row["category"] or "highlight",
            tags=list(_load_json(row["tags_json"], [])),
            start=float(row["start"] or 0),
            end=float(row["end"] or 0),
            ai_start=float(row["ai_start"] or 0),
            ai_end=float(row["ai_end"] or 0),
            duration=float(row["duration"] or 0),
            emotion=float(row["emotion"] or 0),
            surprise=float(row["surprise"] or 0),
            interest=float(row["interest"] or 0),
            context_score=float(row["context_score"] or 0),
            total_score=float(row["total_score"] or 0),
            transcript=row["transcript"] or "",
            thumbnail_path=row["thumbnail_path"] or "",
            preview_path=row["preview_path"] or "",
            subtitle_path=row["subtitle_path"] or "",
            cleanup_json=row["cleanup_json"] or "",
            analysis_model=row["analysis_model"] or "",
            crop_mode=row["crop_mode"] or "auto",
            crop_center=float(row["crop_center"] or 0.5),
            crop_zoom=float(row["crop_zoom"] or 1.0),
            feedback=int(row["feedback"] or 0),
            feedback_reasons=list(_load_json(row["feedback_reasons_json"], [])),
            feedback_note=row["feedback_note"] or "",
            edited=bool(row["edited"]),
            created_at=row["created_at"] or "",
            updated_at=row["updated_at"] or "",
        )

    def list_clips(self, project_id: str, order: str = "score") -> list[ClipRecord]:
        order_sql = {
            "score": "total_score DESC, start ASC",
            "timeline": "start ASC",
            "created": "created_at ASC",
        }.get(order, "total_score DESC, start ASC")
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM clips WHERE project_id=? ORDER BY {order_sql}",
                (project_id,),
            ).fetchall()
            return [self._clip_from_row(row) for row in rows]

    def get_clip(self, clip_id: str) -> ClipRecord | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
            return self._clip_from_row(row) if row else None

    def replace_clips(self, project_id: str, clips: Sequence[ClipRecord]) -> None:
        """Replace clip rows while preserving the project analysis payload."""
        with self.connection() as conn:
            # Preserve ids/feedback by updating existing rows where possible.
            existing = {
                row["id"]: row
                for row in conn.execute(
                    "SELECT * FROM clips WHERE project_id=?", (project_id,)
                ).fetchall()
            }
            conn.execute("DELETE FROM clips WHERE project_id=?", (project_id,))
            for idx, clip in enumerate(clips):
                clip.project_id = project_id
                clip.ordinal = idx
                clip.duration = clip.duration_from_bounds
                conn.execute(
                    """
                    INSERT INTO clips(
                        id, project_id, ordinal, title, summary, explanation, category,
                        tags_json, start, end, ai_start, ai_end, duration, emotion,
                        surprise, interest, context_score, total_score, transcript,
                        thumbnail_path, preview_path, subtitle_path, cleanup_json, analysis_model,
                        crop_mode, crop_center, crop_zoom, feedback, feedback_reasons_json,
                        feedback_note, edited, created_at, updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    self._clip_params(clip),
                )
            conn.execute(
                "UPDATE projects SET clip_count=?, updated_at=?, status='ready' WHERE id=?",
                (len(clips), utc_now(), project_id),
            )

    def update_clip(self, clip: ClipRecord) -> None:
        clip.updated_at = utc_now()
        clip.duration = clip.duration_from_bounds
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE clips SET title=?, summary=?, explanation=?, category=?, tags_json=?,
                    start=?, end=?, ai_start=?, ai_end=?, duration=?, emotion=?, surprise=?,
                    interest=?, context_score=?, total_score=?, transcript=?,
                    thumbnail_path=?, preview_path=?, subtitle_path=?, cleanup_json=?,
                    analysis_model=?,
                    crop_mode=?, crop_center=?, crop_zoom=?, feedback=?,
                    feedback_reasons_json=?, feedback_note=?, edited=?, updated_at=?
                WHERE id=?
                """,
                (
                    clip.title,
                    clip.summary,
                    clip.explanation,
                    clip.category,
                    _json(clip.tags),
                    clip.start,
                    clip.end,
                    clip.ai_start,
                    clip.ai_end,
                    clip.duration,
                    clip.emotion,
                    clip.surprise,
                    clip.interest,
                    clip.context_score,
                    clip.total_score,
                    clip.transcript,
                    clip.thumbnail_path,
                    clip.preview_path,
                    clip.subtitle_path,
                    clip.cleanup_json,
                    clip.analysis_model,
                    clip.crop_mode,
                    clip.crop_center,
                    clip.crop_zoom,
                    clip.feedback,
                    _json(clip.feedback_reasons),
                    clip.feedback_note,
                    int(clip.edited),
                    clip.updated_at,
                    clip.id,
                ),
            )

    def delete_clip(self, clip_id: str) -> None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT project_id FROM clips WHERE id=?", (clip_id,)
            ).fetchone()
            if not row:
                return
            project_id = row["project_id"]
            conn.execute("DELETE FROM clips WHERE id=?", (clip_id,))
            conn.execute(
                "UPDATE projects SET clip_count=(SELECT COUNT(*) FROM clips WHERE project_id=?) "
                "WHERE id=?",
                (project_id, project_id),
            )
        try:
            from .subtitle_track import delete_clip_cues

            delete_clip_cues(project_id, clip_id)
        except Exception:
            log.debug("Could not remove edited subtitles", exc_info=True)

    def duplicate_clip(self, clip_id: str) -> ClipRecord | None:
        """Copy a clip with new identity, keeping its content and crop settings."""
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
            if row is None:
                return None
            clip = self._clip_from_row(row)
            project_id = clip.project_id
            highest = conn.execute(
                "SELECT COALESCE(MAX(ordinal), -1) FROM clips WHERE project_id=?",
                (project_id,),
            ).fetchone()[0]
            clip.id = new_id("clip_")
            clip.title = f"{clip.title or 'Без названия'} (копия)"
            clip.ordinal = int(highest) + 1
            if clip.subtitle_path and Path(clip.subtitle_path).is_file():
                try:
                    from .subtitle_track import clip_subtitle_path

                    target = clip_subtitle_path(project_id, clip.id)
                    shutil.copy2(clip.subtitle_path, target)
                    clip.subtitle_path = str(target)
                except Exception:
                    log.warning(
                        "Could not copy edited subtitles for duplicate",
                        exc_info=True,
                    )
                    clip.subtitle_path = ""
            clip.feedback = 0
            clip.feedback_reasons = []
            clip.feedback_note = ""
            clip.created_at = utc_now()
            clip.updated_at = clip.created_at
            clip.duration = clip.duration_from_bounds
            conn.execute(
                """
                INSERT INTO clips(
                    id, project_id, ordinal, title, summary, explanation, category,
                    tags_json, start, end, ai_start, ai_end, duration, emotion,
                    surprise, interest, context_score, total_score, transcript,
                    thumbnail_path, preview_path, subtitle_path, cleanup_json, analysis_model,
                    crop_mode, crop_center, crop_zoom, feedback, feedback_reasons_json,
                    feedback_note, edited, created_at, updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                self._clip_params(clip),
            )
            conn.execute(
                "UPDATE projects SET clip_count=(SELECT COUNT(*) FROM clips WHERE project_id=?), "
                "updated_at=? WHERE id=?",
                (project_id, utc_now(), project_id),
            )
        log.info("Duplicated clip %s -> %s", clip_id, clip.id)
        return clip

    # ------------------------------------------------------------------
    # Feedback & preferences
    # ------------------------------------------------------------------
    def save_feedback(self, entry: FeedbackEntry) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO feedback(
                    id, clip_id, project_id, rating, reasons_json, note, category,
                    tags_json, duration, start, end, created_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    entry.id,
                    entry.clip_id,
                    entry.project_id,
                    entry.rating,
                    _json(entry.reasons),
                    entry.note,
                    entry.category,
                    _json(entry.tags),
                    entry.duration,
                    entry.start,
                    entry.end,
                    entry.created_at,
                ),
            )
            conn.execute(
                """
                UPDATE clips SET feedback=?, feedback_reasons_json=?, feedback_note=?,
                    updated_at=? WHERE id=?
                """,
                (
                    entry.rating,
                    _json(entry.reasons),
                    entry.note,
                    utc_now(),
                    entry.clip_id,
                ),
            )

    def list_feedback(self, project_id: str | None = None) -> list[FeedbackEntry]:
        query = "SELECT * FROM feedback"
        args: tuple[Any, ...] = ()
        if project_id:
            query += " WHERE project_id=?"
            args = (project_id,)
        query += " ORDER BY created_at DESC"
        with self.connection() as conn:
            return [
                FeedbackEntry(
                    id=row["id"],
                    clip_id=row["clip_id"],
                    project_id=row["project_id"],
                    rating=int(row["rating"] or 0),
                    reasons=list(_load_json(row["reasons_json"], [])),
                    note=row["note"] or "",
                    category=row["category"] or "",
                    tags=list(_load_json(row["tags_json"], [])),
                    duration=float(row["duration"] or 0),
                    start=float(row["start"] or 0),
                    end=float(row["end"] or 0),
                    created_at=row["created_at"] or "",
                )
                for row in conn.execute(query, args).fetchall()
            ]

    def clear_feedback(self) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM feedback")
            conn.execute(
                "UPDATE clips SET feedback=0, feedback_reasons_json='[]', feedback_note=''"
            )

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------
    def save_checkpoint(self, project_id: str, stage: str, payload: Any) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO analysis_checkpoints(project_id, stage, payload_json, updated_at)
                VALUES(?,?,?,?)
                ON CONFLICT(project_id, stage) DO UPDATE SET
                    payload_json=excluded.payload_json, updated_at=excluded.updated_at
                """,
                (project_id, stage, _json(payload), utc_now()),
            )

    def load_checkpoint(self, project_id: str, stage: str) -> Any | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM analysis_checkpoints WHERE project_id=? AND stage=?",
                (project_id, stage),
            ).fetchone()
            return _load_json(row["payload_json"]) if row else None

    def clear_checkpoints(self, project_id: str) -> None:
        with self.connection() as conn:
            conn.execute(
                "DELETE FROM analysis_checkpoints WHERE project_id=?", (project_id,)
            )

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key=?", (key,)
            ).fetchone()
            return _load_json(row["value_json"], default) if row else default

    def set_setting(self, key: str, value: Any) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO app_settings(key, value_json, updated_at) VALUES(?,?,?)
                ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,
                    updated_at=excluded.updated_at
                """,
                (key, _json(value), utc_now()),
            )

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------
    def create_job(self, job: JobRecord) -> JobRecord:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO jobs(id, kind, project_id, payload_json, status, progress,
                    stage, message, error, created_at, updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    job.id,
                    job.kind,
                    job.project_id,
                    _json(job.payload),
                    job.status,
                    job.progress,
                    job.stage,
                    job.message,
                    job.error,
                    job.created_at,
                    job.updated_at,
                ),
            )
        return job

    def update_job(self, job_id: str, **fields: Any) -> None:
        allowed = {"status", "progress", "stage", "message", "error", "payload"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        if "payload" in updates:
            updates["payload_json"] = _json(updates.pop("payload"))
        updates["updated_at"] = utc_now()
        assignments = ", ".join(f"{key}=?" for key in updates)
        with self.connection() as conn:
            conn.execute(
                f"UPDATE jobs SET {assignments} WHERE id=?",
                list(updates.values()) + [job_id],
            )

    def list_jobs(self, statuses: Sequence[str] | None = None, limit: int = 100) -> list[JobRecord]:
        query = "SELECT * FROM jobs"
        args: list[Any] = []
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            query += f" WHERE status IN ({placeholders})"
            args.extend(statuses)
        query += " ORDER BY created_at DESC LIMIT ?"
        args.append(limit)
        with self.connection() as conn:
            rows = conn.execute(query, args).fetchall()
        result = []
        for row in rows:
            result.append(
                JobRecord(
                    id=row["id"],
                    kind=row["kind"],
                    project_id=row["project_id"],
                    payload=dict(_load_json(row["payload_json"], {})),
                    status=row["status"],
                    progress=float(row["progress"] or 0),
                    stage=row["stage"] or "",
                    message=row["message"] or "",
                    error=row["error"] or "",
                    created_at=row["created_at"] or "",
                    updated_at=row["updated_at"] or "",
                )
            )
        return result

    def recover_interrupted_jobs(self) -> int:
        """Mark jobs left running by an app crash/close as interrupted."""
        with self.connection() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET status='interrupted', updated_at=?, "
                "message='Приложение было закрыто во время обработки' "
                "WHERE status IN ('running','paused')",
                (utc_now(),),
            )
            return int(cursor.rowcount or 0)

    # ------------------------------------------------------------------
    # Exports
    # ------------------------------------------------------------------
    def create_export(self, record: ExportRecord) -> ExportRecord:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO exports(id, project_id, clip_ids_json, preset_id, resolution,
                    output_dir, files_json, status, progress, error, created_at, finished_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    record.id,
                    record.project_id,
                    _json(record.clip_ids),
                    record.preset_id,
                    record.resolution,
                    record.output_dir,
                    _json(record.files),
                    record.status,
                    record.progress,
                    record.error,
                    record.created_at,
                    record.finished_at,
                ),
            )
        return record

    def update_export(self, export_id: str, **fields: Any) -> None:
        allowed = {"status", "progress", "error", "files", "finished_at", "output_dir"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return
        if "files" in updates:
            updates["files_json"] = _json(updates.pop("files"))
        assignments = ", ".join(f"{key}=?" for key in updates)
        with self.connection() as conn:
            conn.execute(
                f"UPDATE exports SET {assignments} WHERE id=?",
                list(updates.values()) + [export_id],
            )

    def list_exports(self, project_id: str | None = None, limit: int = 100) -> list[ExportRecord]:
        query = "SELECT * FROM exports"
        args: list[Any] = []
        if project_id:
            query += " WHERE project_id=?"
            args.append(project_id)
        query += " ORDER BY created_at DESC LIMIT ?"
        args.append(limit)
        with self.connection() as conn:
            rows = conn.execute(query, args).fetchall()
        return [
            ExportRecord(
                id=row["id"],
                project_id=row["project_id"],
                clip_ids=list(_load_json(row["clip_ids_json"], [])),
                preset_id=row["preset_id"] or "",
                resolution=row["resolution"] or "",
                output_dir=row["output_dir"] or "",
                files=list(_load_json(row["files_json"], [])),
                status=row["status"] or "queued",
                progress=float(row["progress"] or 0),
                error=row["error"] or "",
                created_at=row["created_at"] or "",
                finished_at=row["finished_at"] or "",
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Request assembly helpers used by UI/project opening
    # ------------------------------------------------------------------
    def build_clip_record(self, project_id: str, candidate: ClipCandidate, ordinal: int = 0) -> ClipRecord:
        return ClipRecord(
            project_id=project_id,
            ordinal=ordinal,
            title=candidate.title or "Интересный момент",
            summary=candidate.summary,
            explanation=candidate.explanation,
            category=candidate.category,
            tags=list(candidate.tags),
            start=candidate.start,
            end=candidate.end,
            ai_start=candidate.start,
            ai_end=candidate.end,
            duration=candidate.duration,
            emotion=candidate.emotion,
            surprise=candidate.surprise,
            interest=candidate.interest,
            context_score=candidate.context_score,
            total_score=candidate.total_score,
            transcript=candidate.transcript,
            analysis_model=candidate.model,
        )

    def stats(self) -> dict[str, int]:
        with self.connection() as conn:
            return {
                "projects": int(conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]),
                "clips": int(conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0]),
                "feedback": int(conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]),
                "exports": int(conn.execute("SELECT COUNT(*) FROM exports").fetchone()[0]),
            }
