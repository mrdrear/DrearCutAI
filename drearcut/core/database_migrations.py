"""Versioned SQLite schema for DrearCut AI."""

from __future__ import annotations

import sqlite3

SCHEMA_VERSION = 2


def migrate(conn: sqlite3.Connection) -> None:
    current = int(conn.execute("PRAGMA user_version").fetchone()[0] or 0)
    if current < 1:
        _schema_v1(conn)
    if current < 2:
        _schema_v2(conn)
    if current < SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    elif current > SCHEMA_VERSION:
        raise RuntimeError(
            f"Database schema {current} is newer than supported {SCHEMA_VERSION}."
        )


def _schema_v1(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS app_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL DEFAULT '',
            source_path TEXT NOT NULL DEFAULT '',
            duration REAL NOT NULL DEFAULT 0,
            width INTEGER NOT NULL DEFAULT 0,
            height INTEGER NOT NULL DEFAULT 0,
            fps REAL NOT NULL DEFAULT 0,
            has_audio INTEGER NOT NULL DEFAULT 0,
            thumbnail_path TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'new',
            progress REAL NOT NULL DEFAULT 0,
            stage TEXT NOT NULL DEFAULT '',
            error TEXT NOT NULL DEFAULT '',
            preset_id TEXT NOT NULL DEFAULT 'tiktok',
            clip_count INTEGER NOT NULL DEFAULT 0,
            analysis_json TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT '',
            last_opened_at TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_projects_updated ON projects(updated_at DESC);

        CREATE TABLE IF NOT EXISTS clips (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            ordinal INTEGER NOT NULL DEFAULT 0,
            title TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            explanation TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL DEFAULT 'highlight',
            tags_json TEXT NOT NULL DEFAULT '[]',
            start REAL NOT NULL DEFAULT 0,
            end REAL NOT NULL DEFAULT 0,
            ai_start REAL NOT NULL DEFAULT 0,
            ai_end REAL NOT NULL DEFAULT 0,
            duration REAL NOT NULL DEFAULT 0,
            emotion REAL NOT NULL DEFAULT 0,
            surprise REAL NOT NULL DEFAULT 0,
            interest REAL NOT NULL DEFAULT 0,
            context_score REAL NOT NULL DEFAULT 0,
            total_score REAL NOT NULL DEFAULT 0,
            transcript TEXT NOT NULL DEFAULT '',
            thumbnail_path TEXT NOT NULL DEFAULT '',
            preview_path TEXT NOT NULL DEFAULT '',
            subtitle_path TEXT NOT NULL DEFAULT '',
            cleanup_json TEXT NOT NULL DEFAULT '',
            analysis_model TEXT NOT NULL DEFAULT '',
            crop_mode TEXT NOT NULL DEFAULT 'auto',
            crop_center REAL NOT NULL DEFAULT 0.5,
            crop_zoom REAL NOT NULL DEFAULT 1.0,
            feedback INTEGER NOT NULL DEFAULT 0,
            feedback_reasons_json TEXT NOT NULL DEFAULT '[]',
            feedback_note TEXT NOT NULL DEFAULT '',
            edited INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_clips_project_score
            ON clips(project_id, total_score DESC, start);
        CREATE INDEX IF NOT EXISTS idx_clips_project_start ON clips(project_id, start);

        CREATE TABLE IF NOT EXISTS feedback (
            id TEXT PRIMARY KEY,
            clip_id TEXT NOT NULL,
            project_id TEXT NOT NULL,
            rating INTEGER NOT NULL DEFAULT 0,
            reasons_json TEXT NOT NULL DEFAULT '[]',
            note TEXT NOT NULL DEFAULT '',
            category TEXT NOT NULL DEFAULT '',
            tags_json TEXT NOT NULL DEFAULT '[]',
            duration REAL NOT NULL DEFAULT 0,
            start REAL NOT NULL DEFAULT 0,
            end REAL NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_feedback_created ON feedback(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_feedback_project ON feedback(project_id);

        CREATE TABLE IF NOT EXISTS analysis_checkpoints (
            project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            stage TEXT NOT NULL,
            payload_json TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL DEFAULT '',
            PRIMARY KEY(project_id, stage)
        );

        CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL DEFAULT 'analysis',
            project_id TEXT NOT NULL DEFAULT '',
            payload_json TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'queued',
            progress REAL NOT NULL DEFAULT 0,
            stage TEXT NOT NULL DEFAULT '',
            message TEXT NOT NULL DEFAULT '',
            error TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at);

        CREATE TABLE IF NOT EXISTS exports (
            id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL DEFAULT '',
            clip_ids_json TEXT NOT NULL DEFAULT '[]',
            preset_id TEXT NOT NULL DEFAULT '',
            resolution TEXT NOT NULL DEFAULT '',
            output_dir TEXT NOT NULL DEFAULT '',
            files_json TEXT NOT NULL DEFAULT '[]',
            status TEXT NOT NULL DEFAULT 'queued',
            progress REAL NOT NULL DEFAULT 0,
            error TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT '',
            finished_at TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_exports_project ON exports(project_id, created_at DESC);

        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL DEFAULT 'null',
            updated_at TEXT NOT NULL DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS model_assets (
            model_id TEXT PRIMARY KEY,
            kind TEXT NOT NULL DEFAULT 'vlm',
            display_name TEXT NOT NULL DEFAULT '',
            repo_id TEXT NOT NULL DEFAULT '',
            files_json TEXT NOT NULL DEFAULT '[]',
            installed_paths_json TEXT NOT NULL DEFAULT '[]',
            size_bytes INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'not_installed',
            updated_at TEXT NOT NULL DEFAULT ''
        );
        """
    )


def _schema_v2(conn: sqlite3.Connection) -> None:
    """Add per-clip cleanup configuration without rebuilding the table."""
    columns = {
        str(row[1])
        for row in conn.execute("PRAGMA table_info(clips)").fetchall()
    }
    if "cleanup_json" not in columns:
        conn.execute(
            "ALTER TABLE clips ADD COLUMN cleanup_json TEXT NOT NULL DEFAULT ''"
        )
