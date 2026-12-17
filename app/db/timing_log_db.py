import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Optional

from app.config import get_settings

logger = logging.getLogger(__name__)

_BACKEND_ROOT = Path(__file__).resolve().parents[2]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS face_analysis_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    operation TEXT NOT NULL,
    outcome TEXT NOT NULL,
    workspace_id TEXT,
    kiosk_id TEXT,
    member_id TEXT,
    frame_count INTEGER DEFAULT 0,
    match_score REAL,
    liveness_score REAL,
    antispoof_score REAL,
    blink_detected INTEGER,
    decode_ms REAL,
    detection_embedding_ms REAL,
    quality_ms REAL,
    antispoof_ms REAL,
    liveness_ms REAL,
    face_engine_ms REAL,
    face_search_ms REAL,
    cooldown_check_ms REAL,
    photo_upload_ms REAL,
    db_write_ms REAL,
    total_ms REAL NOT NULL,
    error_message TEXT,
    step_breakdown_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_face_analysis_logs_created_at
    ON face_analysis_logs (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_face_analysis_logs_workspace_op
    ON face_analysis_logs (workspace_id, operation, created_at DESC);

CREATE TABLE IF NOT EXISTS process_timing_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    duration_ms REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_process_timing_logs_created_at
    ON process_timing_logs (created_at DESC);
"""


def resolve_timing_db_path(custom_path: Optional[str] = None) -> Path:
    raw = custom_path or get_settings().timing_db_path
    path = Path(raw)
    if not path.is_absolute():
        path = _BACKEND_ROOT / path
    return path


class TimingLogDB:
    """Thread-safe local SQLite3 store inside `attendance/backend/db/` for process & face search timings."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or resolve_timing_db_path()
        self._lock = Lock()
        self._conn: Optional[sqlite3.Connection] = None

    def _ensure_conn(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=3000;")
        conn.executescript(_SCHEMA_SQL)
        conn.commit()
        self._conn = conn
        return conn

    def init_schema(self) -> None:
        with self._lock:
            self._ensure_conn()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def log_face_analysis(
        self,
        *,
        operation: str,
        outcome: str,
        total_ms: float,
        workspace_id: Optional[str] = None,
        kiosk_id: Optional[str] = None,
        member_id: Optional[str] = None,
        frame_count: int = 0,
        match_score: Optional[float] = None,
        liveness_score: Optional[float] = None,
        antispoof_score: Optional[float] = None,
        blink_detected: Optional[bool] = None,
        timings_ms: Optional[dict[str, Any]] = None,
        error_message: Optional[str] = None,
    ) -> None:
        if not get_settings().timing_logs_enabled:
            return
        steps = timings_ms or {}
        now_iso = datetime.now(timezone.utc).isoformat()
        blink_int = None if blink_detected is None else (1 if blink_detected else 0)
        try:
            with self._lock:
                conn = self._ensure_conn()
                conn.execute(
                    """
                    INSERT INTO face_analysis_logs (
                        created_at, operation, outcome, workspace_id, kiosk_id, member_id,
                        frame_count, match_score, liveness_score, antispoof_score, blink_detected,
                        decode_ms, detection_embedding_ms, quality_ms, antispoof_ms, liveness_ms,
                        face_engine_ms, face_search_ms, cooldown_check_ms, photo_upload_ms, db_write_ms,
                        total_ms, error_message, step_breakdown_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now_iso,
                        operation,
                        outcome,
                        workspace_id,
                        kiosk_id,
                        member_id,
                        frame_count,
                        match_score,
                        liveness_score,
                        antispoof_score,
                        blink_int,
                        steps.get("decode_ms"),
                        steps.get("detection_embedding_ms"),
                        steps.get("quality_ms"),
                        steps.get("antispoof_ms"),
                        steps.get("liveness_ms"),
                        steps.get("face_engine_ms"),
                        steps.get("face_search_ms"),
                        steps.get("cooldown_check_ms"),
                        steps.get("photo_upload_ms"),
                        steps.get("db_write_ms"),
                        round(float(total_ms), 2),
                        error_message,
                        json.dumps(steps, sort_keys=True),
                    ),
                )
                conn.commit()
        except Exception:
            logger.exception("Failed to write face_analysis_logs entry to SQLite")

    def log_process(
        self,
        *,
        method: str,
        path: str,
        status_code: int,
        duration_ms: float,
    ) -> None:
        if not get_settings().timing_logs_enabled:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            with self._lock:
                conn = self._ensure_conn()
                conn.execute(
                    """
                    INSERT INTO process_timing_logs (created_at, method, path, status_code, duration_ms)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (now_iso, method, path, int(status_code), round(float(duration_ms), 2)),
                )
                conn.commit()
        except Exception:
            logger.exception("Failed to write process_timing_logs entry to SQLite")

    def fetch_recent_face_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(
                "SELECT * FROM face_analysis_logs ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
            return [dict(r) for r in rows]

    def fetch_recent_process_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._ensure_conn()
            rows = conn.execute(
                "SELECT * FROM process_timing_logs ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 500)),),
            ).fetchall()
            return [dict(r) for r in rows]


_timing_db_lock = Lock()
_timing_db: Optional[TimingLogDB] = None
_timing_db_path_str: Optional[str] = None


def get_timing_log_db() -> TimingLogDB:
    global _timing_db, _timing_db_path_str
    target_path = resolve_timing_db_path()
    target_str = str(target_path)
    with _timing_db_lock:
        if _timing_db is None or _timing_db_path_str != target_str:
            if _timing_db is not None:
                _timing_db.close()
            _timing_db = TimingLogDB(target_path)
            _timing_db_path_str = target_str
        return _timing_db


def reset_timing_log_db() -> None:
    global _timing_db, _timing_db_path_str
    with _timing_db_lock:
        if _timing_db is not None:
            _timing_db.close()
        _timing_db = None
        _timing_db_path_str = None
