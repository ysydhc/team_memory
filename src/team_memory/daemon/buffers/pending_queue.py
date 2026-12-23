"""PendingQueue — SQLite-backed retry queue for failed operations.

When PostgreSQL or LiteLLM is unavailable, operations are queued here
instead of being discarded. RefinementWorker retries with backoff on each tick.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

_SQLITE_TIMEOUT_SECONDS = 15.0
_SQLITE_BUSY_TIMEOUT_MS = 15000

_CREATE_TABLE = """CREATE TABLE IF NOT EXISTS pending_ops (
    id TEXT PRIMARY KEY,
    op_type TEXT NOT NULL,
    session_id TEXT,
    payload_json TEXT NOT NULL,
    retries INTEGER DEFAULT 0,
    next_retry_at TEXT NOT NULL,
    last_error TEXT,
    checkpoint_json TEXT,
    status TEXT DEFAULT 'pending',
    created_at TEXT DEFAULT (datetime('now'))
)"""

_BACKOFF_SECONDS = [30, 60, 120]
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_QUEUE_SIZE = 200


class PendingQueue:
    """SQLite-backed retry queue / SQLite 重试队列。"""

    BACKOFF_SECONDS = _BACKOFF_SECONDS
    MAX_RETRIES = DEFAULT_MAX_RETRIES
    MAX_QUEUE_SIZE = DEFAULT_MAX_QUEUE_SIZE

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(
            db_path,
            timeout=_SQLITE_TIMEOUT_SECONDS,
            check_same_thread=False,
        )
        try:
            self._db.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
            if db_path != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
                self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute(_CREATE_TABLE)
            # Migration: add checkpoint column (safe no-op if already exists)
            try:
                self._db.execute("ALTER TABLE pending_ops ADD COLUMN checkpoint_json TEXT")
            except sqlite3.OperationalError:
                pass  # column already exists
            self._db.commit()
        except BaseException:
            try:
                self._db.rollback()
            except Exception:
                pass
            self._db.close()
            raise

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Serialize SQLite writes across threads and guarantee rollback on abort."""
        with self._lock:
            try:
                yield self._db
                self._db.commit()
            except BaseException:
                try:
                    self._db.rollback()
                except Exception:
                    pass
                raise

    def close(self) -> None:
        """Close the underlying SQLite connection safely."""
        with self._lock:
            self._db.close()

    def enqueue(self, op_type: str, session_id: str, payload: dict[str, Any]) -> str | None:
        """Enqueue operation. Returns op_id or None if duplicate/full.

        入队操作。返回 op_id，若重复或队列满则返回 None。
        """
        with self._write_tx() as db:
            # Dedup check / 去重检查
            row = db.execute(
                "SELECT id FROM pending_ops WHERE session_id = ? AND status != 'failed'",
                (session_id,),
            ).fetchone()
            if row:
                return None

            # Size check / 容量检查
            count = db.execute(
                "SELECT COUNT(*) FROM pending_ops WHERE status != 'failed'",
            ).fetchone()[0]
            if count >= self.MAX_QUEUE_SIZE:
                return None

            op_id = str(uuid.uuid4())[:12]
            now = datetime.now(timezone.utc).isoformat()
            next_retry = datetime.now(timezone.utc).isoformat()
            db.execute(
                "INSERT INTO pending_ops (id, op_type, session_id, payload_json, next_retry_at, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (op_id, op_type, session_id, json.dumps(payload), next_retry, now),
            )
            return op_id

    def get_due_ops(self) -> list[dict[str, Any]]:
        """Return ops whose next_retry_at has passed / 返回已到重试时间的操作。"""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM pending_ops WHERE next_retry_at <= ? AND status != 'failed' ORDER BY created_at",
                (now,),
            ).fetchall()

        cols = [
            "id",
            "op_type",
            "session_id",
            "payload_json",
            "retries",
            "next_retry_at",
            "last_error",
            "status",
            "created_at",
        ]
        results = []
        for row in rows:
            d = dict(zip(cols, row))
            d["payload"] = json.loads(d.pop("payload_json"))
            results.append(d)
        return results

    def dequeue(self, op_id: str) -> None:
        """Remove a successfully retried op / 移除成功重试的操作。"""
        with self._write_tx() as db:
            db.execute("DELETE FROM pending_ops WHERE id = ?", (op_id,))

    def dequeue_by_session(self, session_id: str) -> None:
        """Remove any non-failed pending ops for a session once published."""
        with self._write_tx() as db:
            db.execute(
                "DELETE FROM pending_ops WHERE session_id = ? AND status != 'failed'",
                (session_id,),
            )

    def bump_retry(self, op_id: str, error: str, backoff_seconds: int) -> None:
        """Increment retries and push next_retry_at forward / 递增重试计数，推迟重试时间。"""
        next_retry = (datetime.now(timezone.utc) + timedelta(seconds=backoff_seconds)).isoformat()
        with self._write_tx() as db:
            db.execute(
                "UPDATE pending_ops SET retries = retries + 1, next_retry_at = ?, "
                "last_error = ?, status = 'pending' WHERE id = ?",
                (next_retry, error[:500], op_id),
            )

    def mark_failed(self, op_id: str) -> None:
        """Mark an op as permanently failed / 标记为永久失败。"""
        with self._write_tx() as db:
            db.execute(
                "UPDATE pending_ops SET status = 'failed' WHERE id = ?",
                (op_id,),
            )

    def stats(self) -> dict[str, int]:
        """Return summary counts / 返回汇总统计。"""
        with self._lock:
            rows = self._db.execute("SELECT status, COUNT(*) FROM pending_ops GROUP BY status").fetchall()
        result = {"pending": 0, "retrying": 0, "failed": 0}
        for status, count in rows:
            if status in result:
                result[status] = count
        return result

    def save_checkpoint(self, op_id: str, data: dict[str, Any]) -> None:
        """Save intermediate progress for long-running tasks.

        Call periodically during batch operations.  On recovery, the
        task can read ``checkpoint`` from the op dict and skip already
        completed items.
        """
        with self._write_tx() as db:
            db.execute(
                "UPDATE pending_ops SET checkpoint_json = ? WHERE id = ?",
                (json.dumps(data), op_id),
            )

    def load_checkpoint(self, op_id: str) -> dict[str, Any] | None:
        """Read the last saved checkpoint. Returns None if none exists."""
        with self._lock:
            row = self._db.execute(
                "SELECT checkpoint_json FROM pending_ops WHERE id = ?",
                (op_id,),
            ).fetchone()
        if row and row[0]:
            return json.loads(row[0])
        return None

    def list_ops(self, op_type: str | None = None) -> list[dict[str, Any]]:
        """List all queued ops, optionally filtered by type / 列出所有队列操作。"""
        with self._lock:
            if op_type:
                rows = self._db.execute(
                    "SELECT * FROM pending_ops WHERE op_type = ? AND status != 'failed' ORDER BY created_at",
                    (op_type,),
                ).fetchall()
            else:
                rows = self._db.execute(
                    "SELECT * FROM pending_ops WHERE status != 'failed' ORDER BY created_at"
                ).fetchall()

        cols = [
            "id",
            "op_type",
            "session_id",
            "payload_json",
            "retries",
            "next_retry_at",
            "last_error",
            "checkpoint_json",
            "status",
            "created_at",
        ]
        results = []
        for row in rows:
            d = dict(zip(cols, row))
            d.pop("payload_json")
            if "checkpoint_json" in d:
                raw = d.pop("checkpoint_json")
                d["checkpoint"] = json.loads(raw) if raw else None
            results.append(d)
        return results
