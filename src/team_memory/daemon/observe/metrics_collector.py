"""MetricsCollector — SQLite-backed metrics storage.

Records system metrics and provides query/summary/cleanup.
Supports cross-DB snapshots for metrics stored in PostgreSQL.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

_SQLITE_TIMEOUT_SECONDS = 15.0
_SQLITE_BUSY_TIMEOUT_MS = 15000

_CREATE_TABLE = """CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    value REAL NOT NULL,
    labels TEXT DEFAULT '{}',
    recorded_at TEXT DEFAULT (datetime('now'))
)"""

_CREATE_INDEX = """CREATE INDEX IF NOT EXISTS idx_metrics_name ON metrics(name)"""


class MetricsCollector:
    """Collects and queries system metrics from SQLite."""

    MAX_DAYS = 7

    def __init__(self, db_path: str, pg_url: str | None = None) -> None:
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
            self._db.execute(_CREATE_INDEX)
            self._db.commit()
        except BaseException:
            try:
                self._db.rollback()
            except Exception:
                pass
            self._db.close()
            raise
        self._pg_url = pg_url

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Serialize writes across threads and always rollback on abort."""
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

    def record(self, name: str, value: float, labels: dict | None = None) -> None:
        """Record a metric value. Disk full -> log error, no raise."""
        try:
            labels_json = json.dumps(labels or {})
            with self._write_tx() as db:
                db.execute(
                    "INSERT INTO metrics (name, value, labels, recorded_at) VALUES (?, ?, ?, ?)",
                    (name, value, labels_json, datetime.now(timezone.utc).isoformat()),
                )
        except sqlite3.Error as e:
            logger.error("metrics_record_failed name=%s error=%s", name, e)

    def record_search_telemetry(
        self,
        *,
        returned_tokens: int | None = None,
        saved_tokens_pct: float | None = None,
        stage_metrics: dict | None = None,
        stage_counts: dict | None = None,
    ) -> None:
        """Record search pipeline telemetry metrics."""
        if returned_tokens is not None:
            self.record("recall_returned_tokens", float(returned_tokens))
        if saved_tokens_pct is not None:
            self.record("recall_saved_tokens_pct", float(saved_tokens_pct))
        if isinstance(stage_metrics, dict) and stage_metrics.get("total_ms") is not None:
            self.record("pipeline_total_ms", float(stage_metrics["total_ms"]))
        if isinstance(stage_counts, dict) and stage_counts.get("graph_unique_added") is not None:
            self.record("graph_unique_added", float(stage_counts["graph_unique_added"]))

    def record_mutation_action(self, action: str, project: str = "default") -> None:
        """Record a memory mutation state machine action (ADD/MERGE/SUPERSEDE/NOOP)."""
        self.record("memory_mutation_action", 1.0, labels={"action": action, "project": project})

    def query(self, name: str | None = None, hours: int = 24) -> list[dict]:
        """Query recent metrics (pinned to MAX_DAYS max)."""
        hours = min(hours, self.MAX_DAYS * 24)
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        cols = ["name", "value", "labels", "recorded_at"]
        with self._lock:
            if name:
                rows = self._db.execute(
                    "SELECT name, value, labels, recorded_at FROM metrics "
                    "WHERE name = ? AND recorded_at > ? ORDER BY recorded_at DESC",
                    (name, cutoff),
                ).fetchall()
            else:
                rows = self._db.execute(
                    "SELECT name, value, labels, recorded_at FROM metrics "
                    "WHERE recorded_at > ? ORDER BY recorded_at DESC",
                    (cutoff,),
                ).fetchall()

        results = []
        seen = set()
        for row in rows:
            d = dict(zip(cols, row))
            key = (d["name"], d["labels"])
            if key not in seen:  # dedup: return latest per name+labels
                d["value"] = float(d["value"])
                seen.add(key)
                results.append(d)
        return results

    def summary(self, hours: int = 24) -> dict:
        """Aggregated summary. Returns {metric_name: {label_key: sum_value}}."""
        hours = min(hours, self.MAX_DAYS * 24)
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        with self._lock:
            rows = self._db.execute(
                "SELECT name, labels, SUM(value) as total FROM metrics WHERE recorded_at > ? GROUP BY name, labels",
                (cutoff,),
            ).fetchall()

        result: dict = {}
        for name, labels_json, total in rows:
            labels = json.loads(labels_json) if labels_json else {}
            label_key = "_".join(f"{k}={v}" for k, v in sorted(labels.items())) or "_total"
            if name not in result:
                result[name] = {}
            result[name][label_key] = float(total)
        return result

    def cleanup(self, retention_days: int | None = None) -> int:
        """Delete records older than retention_days (default MAX_DAYS). Returns count of deleted rows."""
        days = self.MAX_DAYS if retention_days is None else max(1, int(retention_days))
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._write_tx() as db:
            cursor = db.execute("DELETE FROM metrics WHERE recorded_at < ?", (cutoff,))
            return cursor.rowcount

    async def cross_db_snapshot(self) -> None:
        """Snapshot cross-DB metrics from PostgreSQL. No-op if no pg_url."""
        if not self._pg_url:
            return
        try:
            import asyncpg

            conn = await asyncpg.connect(self._pg_url)
            try:
                # search_hit_rate
                row = await conn.fetchrow(
                    "SELECT COUNT(*) FILTER (WHERE was_used = true) AS used, COUNT(*) AS total FROM search_logs"
                )
                if row and row["total"] > 0:
                    rate = row["used"] / row["total"]
                    await asyncio.to_thread(self.record, "search_hit_rate", rate)

                try:
                    tok_row = await conn.fetchrow(
                        "SELECT AVG(returned_tokens) AS avg_tokens FROM search_logs WHERE returned_tokens IS NOT NULL"
                    )
                    if tok_row and tok_row["avg_tokens"] is not None:
                        await asyncio.to_thread(self.record, "avg_returned_tokens", float(tok_row["avg_tokens"]))

                    sup_row = await conn.fetchrow(
                        "SELECT COUNT(*) FILTER (WHERE valid_until IS NOT NULL) AS superseded_count FROM experiences"
                    )
                    if sup_row and sup_row["superseded_count"] is not None:
                        await asyncio.to_thread(
                            self.record,
                            "superseded_experiences_count",
                            float(sup_row["superseded_count"]),
                        )
                except Exception:
                    pass
            finally:
                await conn.close()
        except Exception as e:
            logger.warning("cross_db_snapshot failed (non-critical): %s", e)
