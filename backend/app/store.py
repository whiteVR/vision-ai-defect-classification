from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from backend.app.schemas import PredictResponse


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class InspectionStore:
    """SQLite-backed PoC store for sessions, line events, and inspections."""

    def __init__(self, path: str | None = None) -> None:
        configured = path or os.environ.get("VISION_DB_PATH", "")
        self.path = Path(configured) if configured else Path(__file__).with_name(".data") / "vision.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT
                );
                CREATE TABLE IF NOT EXISTS line_events (
                    event_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    product_id TEXT,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_line_events_session
                    ON line_events(session_id, created_at);
                CREATE TABLE IF NOT EXISTS inspections (
                    inspection_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    result TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(session_id, product_id)
                );
                CREATE INDEX IF NOT EXISTS idx_inspections_session
                    ON inspections(session_id, created_at);
                """
            )

    def create_session(self) -> str:
        session_id = f"session-{uuid4().hex[:12]}"
        with self._connect() as db:
            db.execute("UPDATE sessions SET status = 'closed' WHERE status = 'active'")
            db.execute(
                "INSERT INTO sessions(session_id, status, started_at) VALUES (?, 'active', ?)",
                (session_id, utc_now()),
            )
        return session_id

    def current_session(self) -> str:
        with self._connect() as db:
            row = db.execute(
                "SELECT session_id FROM sessions WHERE status = 'active' ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        return str(row["session_id"]) if row else self.create_session()

    def reset_session(self) -> tuple[str, int]:
        old_session = self.current_session()
        with self._connect() as db:
            cleared = db.execute(
                "SELECT COUNT(*) AS count FROM inspections WHERE session_id = ?", (old_session,)
            ).fetchone()["count"]
            db.execute(
                "UPDATE sessions SET status = 'closed', ended_at = ? WHERE session_id = ?",
                (utc_now(), old_session),
            )
        return self.create_session(), int(cleared)

    def record_event(
        self,
        session_id: str,
        event_type: str,
        product_id: str | None,
        payload: dict[str, Any],
    ) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO line_events(event_id, session_id, event_type, product_id, payload, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (uuid4().hex, session_id, event_type, product_id, json.dumps(payload), utc_now()),
            )

    def record_inspection(self, session_id: str, result: PredictResponse) -> None:
        payload = result.model_dump(mode="json")
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO inspections(inspection_id, session_id, product_id, status, result, created_at)
                VALUES (?, ?, ?, 'completed', ?, ?)
                ON CONFLICT(session_id, product_id) DO UPDATE SET
                    status = excluded.status,
                    result = excluded.result,
                    created_at = excluded.created_at
                """,
                (uuid4().hex, session_id, result.image_id, json.dumps(payload), utc_now()),
            )

    def load_history(self, session_id: str, limit: int = 500) -> list[PredictResponse]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT result FROM inspections WHERE session_id = ? ORDER BY created_at ASC LIMIT ?",
                (session_id, max(1, min(limit, 500))),
            ).fetchall()
        return [PredictResponse.model_validate(json.loads(row["result"])) for row in rows]

    def counts(self, session_id: str) -> dict[str, int]:
        with self._connect() as db:
            spawned = db.execute(
                "SELECT COUNT(*) AS count FROM line_events WHERE session_id = ? AND event_type = 'spawned'",
                (session_id,),
            ).fetchone()["count"]
            completed = db.execute(
                "SELECT COUNT(*) AS count FROM inspections WHERE session_id = ? AND status = 'completed'",
                (session_id,),
            ).fetchone()["count"]
        return {
            "spawned_count": int(spawned),
            "inspection_completed_count": int(completed),
            "in_flight_count": max(0, int(spawned) - int(completed)),
        }

    def events_after(self, session_id: str, after: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as db:
            if after:
                rows = db.execute(
                    "SELECT event_id, event_type, product_id, payload, created_at FROM line_events WHERE session_id = ? AND created_at > ? ORDER BY created_at ASC",
                    (session_id, after),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT event_id, event_type, product_id, payload, created_at FROM line_events WHERE session_id = ? ORDER BY created_at ASC",
                    (session_id,),
                ).fetchall()
        return [
            {
                "event_id": row["event_id"],
                "event": row["event_type"],
                "product_id": row["product_id"],
                "payload": json.loads(row["payload"]),
                "timestamp": row["created_at"],
            }
            for row in rows
        ]
