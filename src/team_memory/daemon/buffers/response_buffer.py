"""Response Buffer — temporary storage for pending faithfulness evaluations.

Stores (query, agent_response, result_ids) tuples until a batch threshold
is reached, then triggers LLM judge evaluation.

Uses raw asyncpg for performance (same pattern as search_log_writer).
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import asyncpg

from team_memory.services.analysis.implicit_feedback import resolve_effective_tenant_id

logger = logging.getLogger("daemon.response_buffer")


class ResponseBuffer:
    """Async buffer for pending faithfulness/attribution evaluations."""

    def __init__(
        self,
        dsn: str,
        batch_threshold: int = 5,
        tenant_id: str | None = None,
    ) -> None:
        self._dsn = dsn
        self._pool: asyncpg.Pool | None = None
        self._batch_threshold = batch_threshold
        self._tenant_id = str(tenant_id) if tenant_id else str(resolve_effective_tenant_id())

    async def _ensure_pool(self) -> asyncpg.Pool:
        if self._pool is None or self._pool._closed:
            self._pool = await asyncpg.create_pool(
                self._dsn,
                min_size=1,
                max_size=3,
                server_settings={"app.current_tenant_id": self._tenant_id},
            )
        return self._pool

    async def add(
        self,
        *,
        query: str,
        agent_response: str,
        result_ids: list[dict[str, Any]] | None = None,
        search_log_id: str | None = None,
    ) -> str | None:
        """Add an entry to the buffer. Returns the buffer entry ID.

        Skips insertion when:
          - there are no retrieval results (nothing to evaluate usage against —
            these are the bulk of the noise: meta-chat and log pastes that
            matched nothing), or
          - the query is rule-level noise (slash command / test cmd /
            confirmation), or
          - search_log_id already exists (dedup).

        Faithfulness only makes sense for "real query that DID recall something",
        so gating here keeps non-retrieval traffic out of the buffer entirely.
        """
        try:
            # Gate 1: no results → not a judgeable recall.
            if not result_ids:
                logger.debug("no result_ids, not buffering: %s", (query or "")[:40])
                return None

            # Gate 2: obvious rule-level noise.
            from team_memory.daemon.refinement.query_noise import classify_noise_rule

            if classify_noise_rule(query) is not None:
                logger.debug("query is noise, not buffering: %s", (query or "")[:40])
                return None

            # Dedup: skip if search_log_id already buffered
            if search_log_id and await self.has_search_log(search_log_id):
                logger.debug("search_log %s already buffered, skipping", search_log_id[:8])
                return None

            pool = await self._ensure_pool()
            entry_id = uuid.uuid4()
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO response_buffer
                        (id, query, agent_response, result_ids, search_log_id, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6)
                    """,
                    entry_id,
                    query[:2000],
                    agent_response[:10000],
                    json.dumps(result_ids) if result_ids else None,
                    uuid.UUID(search_log_id) if search_log_id else None,
                    datetime.now(timezone.utc),
                )
            logger.debug("Buffered response for evaluation: %s", entry_id)
            return str(entry_id)
        except Exception as e:
            logger.debug("response_buffer.add failed: %s", e)
            return None

    async def pending_count(self) -> int:
        """Return number of unevaluated, non-noise entries.

        Must use the same noise filter as fetch_pending — otherwise noise rows
        that are never evaluated would keep pending_count above the threshold
        and retrigger batches forever.
        """
        try:
            pool = await self._ensure_pool()
            async with pool.acquire() as conn:
                count = await conn.fetchval(
                    """
                    SELECT count(*)
                    FROM response_buffer rb
                    LEFT JOIN search_logs sl ON rb.search_log_id = sl.id
                    WHERE rb.evaluated = FALSE
                      AND sl.is_noise IS NOT TRUE
                      AND NOT (char_length(rb.query) < 12 AND rb.query !~ '[A-Za-z]{4,}')
                    """
                )
            return count or 0
        except Exception as e:
            logger.debug("response_buffer.pending_count failed: %s", e)
            return 0

    async def should_batch(self) -> bool:
        """Return True if pending count >= batch threshold."""
        count = await self.pending_count()
        return count >= self._batch_threshold

    async def has_search_log(self, search_log_id: str) -> bool:
        """Check if a search_log_id already exists in the buffer (dedup)."""
        try:
            pool = await self._ensure_pool()
            async with pool.acquire() as conn:
                exists = await conn.fetchval(
                    "SELECT 1 FROM response_buffer WHERE search_log_id = $1 LIMIT 1",
                    uuid.UUID(search_log_id),
                )
            return exists is not None
        except Exception as e:
            logger.debug("response_buffer.has_search_log failed: %s", e)
            return False

    async def fetch_pending(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch unevaluated entries for batch processing (oldest first).

        Skips entries whose query is noise (no real retrieval intent), so the
        LLM judge isn't spent scoring "Kill test 1" / confirmations / multi-step
        instructions. Two filters, mirroring the stats layer:
          1. linked search_log flagged is_noise (rule/llm gate), and
          2. legacy fallback for unflagged rows: short query (<12 chars) with no
             4+ letter identifier.
        """
        try:
            pool = await self._ensure_pool()
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT rb.id, rb.query, rb.agent_response, rb.result_ids,
                           rb.search_log_id, rb.created_at
                    FROM response_buffer rb
                    LEFT JOIN search_logs sl ON rb.search_log_id = sl.id
                    WHERE rb.evaluated = FALSE
                      AND sl.is_noise IS NOT TRUE
                      AND NOT (char_length(rb.query) < 12 AND rb.query !~ '[A-Za-z]{4,}')
                    ORDER BY rb.created_at DESC
                    LIMIT $1
                    """,
                    limit,
                )
            return [
                {
                    "id": str(r["id"]),
                    "query": r["query"],
                    "agent_response": r["agent_response"],
                    "result_ids": json.loads(r["result_ids"]) if r["result_ids"] else None,
                    "search_log_id": str(r["search_log_id"]) if r["search_log_id"] else None,
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
        except Exception as e:
            logger.debug("response_buffer.fetch_pending failed: %s", e)
            return []

    async def mark_evaluated(
        self,
        entry_id: str,
        *,
        faithfulness_score: float,
        judge_reasoning: str = "",
    ) -> None:
        """Mark an entry as evaluated with its score."""
        try:
            pool = await self._ensure_pool()
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE response_buffer
                    SET evaluated = TRUE,
                        faithfulness_score = $2,
                        judge_reasoning = $3
                    WHERE id = $1
                    """,
                    uuid.UUID(entry_id),
                    faithfulness_score,
                    judge_reasoning[:5000],
                )
        except Exception as e:
            logger.debug("response_buffer.mark_evaluated failed: %s", e)

    async def sync_to_search_log(
        self,
        entry_id: str,
        *,
        faithfulness_score: float,
        relevance_score: float | None = None,
        helpfulness_score: float | None = None,
        was_used: bool | None = None,
        judgment_source: str = "attribution",
    ) -> None:
        """Write attribution/faithfulness verdict back to the linked search_log.

        Records ``faithfulness_score``, ``relevance_score``, ``helpfulness_score``,
        ``was_used``, and ``judgment_source`` in BOTH directions so negative verdicts
        are never left as NULL.
        """
        if faithfulness_score < 0:
            logger.debug(
                "response_buffer.sync_to_search_log skipped for negative error sentinel score=%.2f entry=%s",
                faithfulness_score,
                entry_id,
            )
            return

        try:
            pool = await self._ensure_pool()
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT search_log_id FROM response_buffer WHERE id = $1",
                    uuid.UUID(entry_id),
                )
                if row and row["search_log_id"]:
                    eff_was_used = was_used if was_used is not None else (faithfulness_score >= 0.5)
                    await conn.execute(
                        """
                        UPDATE search_logs
                        SET faithfulness_score = $2,
                            relevance_score = COALESCE($3, relevance_score),
                            was_used = $4,
                            judgment_source = $5,
                            updated_at = $6,
                            helpfulness_score = COALESCE($7, helpfulness_score)
                        WHERE id = $1
                        """,
                        row["search_log_id"],
                        faithfulness_score,
                        relevance_score,
                        eff_was_used,
                        judgment_source,
                        datetime.now(timezone.utc),
                        helpfulness_score,
                    )
        except Exception as e:
            logger.warning("response_buffer.sync_to_search_log failed for entry=%s: %s", entry_id, e)

    async def get_stats(self, days: int = 7) -> dict[str, Any]:
        """Return buffer stats for the last N days."""
        try:
            pool = await self._ensure_pool()
            async with pool.acquire() as conn:
                total = await conn.fetchval(
                    "SELECT count(*) FROM response_buffer WHERE created_at > NOW() - make_interval(days => $1)",
                    days,
                )
                evaluated = await conn.fetchval(
                    "SELECT count(*) FROM response_buffer "
                    "WHERE evaluated = TRUE AND created_at > NOW() - make_interval(days => $1)",
                    days,
                )
                avg_score = await conn.fetchval(
                    "SELECT avg(faithfulness_score) FROM response_buffer "
                    "WHERE evaluated = TRUE AND faithfulness_score >= 0 "
                    "AND created_at > NOW() - make_interval(days => $1)",
                    days,
                )
            return {
                "total": total or 0,
                "evaluated": evaluated or 0,
                "pending": (total or 0) - (evaluated or 0),
                "avg_faithfulness": round(float(avg_score), 3) if avg_score else None,
            }
        except Exception as e:
            logger.debug("response_buffer.get_stats failed: %s", e)
            return {"total": 0, "evaluated": 0, "pending": 0, "avg_faithfulness": None}

    async def close(self) -> None:
        """Close the connection pool."""
        if self._pool and not self._pool._closed:
            await self._pool.close()
