"""Regression tests for 2026-12-17 TeamMemory inspection fixes (P0-1, P0-2, P1)."""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.dialects import postgresql

from team_memory import __version__
from team_memory.daemon.buffers.conversation_buffer import ConversationBuffer
from team_memory.daemon.buffers.pending_queue import PendingQueue
from team_memory.daemon.refinement.refinement_worker import RefinementWorker
from team_memory.daemon.runtime.config import DaemonConfig
from team_memory.services.analysis.observability import (
    _collect_quality_probes,
    evaluate_subsystem_statuses,
    format_ops_digest,
)
from team_memory.services.entity.entity_extractor import _upsert_entity
from team_memory.services.memory.ops.recall import _maybe_write_search_log
from team_memory.storage.tenant_context import DEFAULT_TENANT_ID
from team_memory.web import app as web_app

pytestmark = pytest.mark.unit


class TestEntityConstraintAndGraphStallAlert:
    @pytest.mark.asyncio
    async def test_upsert_entity_uses_tenant_unique_constraint(self) -> None:
        captured_stmt = None
        expected_id = uuid.uuid4()

        async def _fake_execute(stmt):
            nonlocal captured_stmt
            captured_stmt = stmt
            row_mock = MagicMock()
            row_mock.fetchone.return_value = (expected_id,)
            return row_mock

        session = MagicMock()
        session.execute = AsyncMock(side_effect=_fake_execute)

        eid = await _upsert_entity(
            session,
            name="PostgreSQL",
            entity_type="tool",
            description="Relational DB",
            aliases=["pg"],
            project="team_memory",
            tenant_id=DEFAULT_TENANT_ID,
        )
        assert eid == expected_id
        compiled = str(captured_stmt.compile(dialect=postgresql.dialect()))
        assert "ON CONFLICT ON CONSTRAINT uq_entity_tenant_name_project" in compiled
        assert "uq_entity_name_project" not in compiled
        assert "tenant_id" in compiled

    def test_knowledge_graph_silent_stall_triggers_yellow_alert(self) -> None:
        ing = {"today_total": 2, "avg_7d": 15.7, "prev_7d_avg": 20.0, "zero_write_workdays": 0, "queue_pending": 0, "queue_failed": 0}
        maint = {"autodream": {"age_hours": 10.0, "total_output": 2, "zero_output_streak": 0}, "janitor": {"age_hours": 5.0}}
        kg = {
            "entities": 4120,
            "relationships": 7571,
            "isolated_rate": 0.009,
            "graph_assist_rate_7d": 0.126,
            "latest_graph_lift": 0.0188,
            "new_experiences_7d": 13,
            "new_entities_7d": 0,
        }
        ret = {"searches_7d": 500, "hit_rate_7d": 0.8, "p50_ms_7d": 500.0, "p95_ms_7d": 2000.0}
        inf = {"total_experiences": 745, "embedded_experiences": 745, "embedding_coverage": 1.0, "pg_status": "up", "pg_latency_ms": 10.0, "daemon_status": "up"}

        overall, alerts = evaluate_subsystem_statuses(
            ingestion=ing,
            maintenance=maint,
            knowledge_graph=kg,
            retrieval=ret,
            infra=inf,
        )
        assert overall == "yellow"
        assert kg["status"] == "yellow"
        assert any(
            a["subsystem"] == "knowledge_graph"
            and a["level"] == "yellow"
            and "静默断流" in a["message"]
            for a in alerts
        )
        digest = format_ops_digest(
            {
                "overall_status": overall,
                "alerts": alerts,
                "subsystems": {
                    "ingestion": ing,
                    "maintenance": maint,
                    "knowledge_graph": kg,
                    "retrieval": ret,
                    "infra": inf,
                },
            }
        )
        assert "🟡图谱" in digest
        assert "静默断流" in digest


class TestWebVersionAndAsyncHealthProbe:
    def test_app_version_matches_package_version(self) -> None:
        assert __version__ == "0.4.7"
        assert web_app.app.version == __version__

    @pytest.mark.asyncio
    async def test_embedding_health_decouples_slow_remote_probe(self) -> None:
        old_settings = web_app._settings
        old_state = dict(web_app._embedding_health_state)
        try:
            mock_settings = MagicMock()
            mock_settings.embedding.provider = "openai"
            mock_settings.embedding.openai.base_url = "http://slow-embedding.test/v1"
            mock_settings.embedding.openai.model = "Qwen/Qwen3-Embedding-8B"
            mock_settings.embedding.openai.resolved_api_key = "k"
            web_app._settings = mock_settings
            web_app._embedding_health_state.update({"key": None, "result": None, "updated_at": 0.0, "task": None})

            async def _slow_probe(*_args, **_kwargs):
                await asyncio.sleep(2.0)
                res = {"status": "up", "provider": "openai", "latency_ms": 2000.0, "cached": True}
                web_app._embedding_health_state["key"] = ("http://slow-embedding.test/v1", "Qwen/Qwen3-Embedding-8B")
                web_app._embedding_health_state["result"] = res
                web_app._embedding_health_state["updated_at"] = time.monotonic()
                return res

            with patch.object(web_app, "_probe_embedding_health_remote", side_effect=_slow_probe):
                t0 = time.monotonic()
                first = await web_app._check_embedding_health()
                elapsed = time.monotonic() - t0
                assert elapsed < 1.2
                assert first["status"] == "up"
                assert first.get("note") == "warming_up_async"
                web_app._cancel_embedding_health_refresh()
        finally:
            web_app._cancel_embedding_health_refresh()
            web_app._settings = old_settings
            web_app._embedding_health_state.update(old_state)


class TestHollowDraftZombieAndProbes:
    @pytest.mark.asyncio
    async def test_hollow_draft_converges_to_skipped_without_queue_retry(self) -> None:
        cfg = DaemonConfig()
        async with ConversationBuffer(":memory:") as buf:
            queue = PendingQueue(":memory:")
            sink = AsyncMock()
            sink.recall = AsyncMock(return_value=[])
            sink.draft_save = AsyncMock(
                return_value={
                    "error": True,
                    "code": "validation_error",
                    "message": "Refusing to save hollow draft (empty or placeholder title: '')",
                }
            )

            await buf.add_message("sess-hollow", "assistant", "ok", project="team_doc")
            await buf.mark_needs_refinement("sess-hollow")

            worker = RefinementWorker(cfg, buf, sink, queue=queue)
            await worker._tick()

            sess = await buf.get_session("sess-hollow")
            assert sess is not None
            assert sess["status"] == "skipped"
            assert queue.stats() == {"pending": 0, "retrying": 0, "failed": 0}

    @pytest.mark.asyncio
    async def test_queued_hollow_draft_retry_converges_to_skipped(self) -> None:
        cfg = DaemonConfig()
        async with ConversationBuffer(":memory:") as buf:
            queue = PendingQueue(":memory:")
            sink = AsyncMock()
            sink.recall = AsyncMock(return_value=[])
            sink.draft_save = AsyncMock(
                return_value={
                    "error": True,
                    "code": "validation_error",
                    "message": "Refusing to save hollow draft (empty or placeholder title: '')",
                }
            )

            await buf.ensure_session("sess-q-hollow", project="team_doc")
            await buf.mark_refining("sess-q-hollow")
            op_id = queue.enqueue(
                "refine",
                "sess-q-hollow",
                {"draft_id": "sess-q-hollow", "title": "", "content": "some text", "project": "team_doc"},
            )
            assert op_id is not None

            worker = RefinementWorker(cfg, buf, sink, queue=queue)
            await worker._tick()

            sess = await buf.get_session("sess-q-hollow")
            assert sess is not None
            assert sess["status"] == "skipped"
            assert queue.stats() == {"pending": 0, "retrying": 0, "failed": 0}

    @pytest.mark.asyncio
    async def test_expire_zombie_active_sessions_over_7d_only(self) -> None:
        async with ConversationBuffer(":memory:") as buf:
            await buf.add_message("zombie-old", "user", "hello?", project="learning_more")
            old_ts = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()
            await buf._db.execute("UPDATE sessions SET updated_at = ?, created_at = ? WHERE id = 'zombie-old'", (old_ts, old_ts))

            await buf.add_message("active-recent", "user", "recent?", project="learning_more")
            await buf.add_message("active-with-reply", "user", "q", project="learning_more")
            await buf.add_message("active-with-reply", "assistant", "a", project="learning_more")
            await buf._db.execute("UPDATE sessions SET updated_at = ?, created_at = ? WHERE id = 'active-with-reply'", (old_ts, old_ts))
            await buf._db.commit()

            expired = await buf.expire_zombie_active_sessions(max_age_days=7)
            assert expired == 1
            assert (await buf.get_session("zombie-old"))["status"] == "skipped"
            assert (await buf.get_session("active-recent"))["status"] == "active"
            assert (await buf.get_session("active-with-reply"))["status"] == "active"

    @pytest.mark.asyncio
    async def test_probe2_filters_implicit_source_and_mcp_recall_flags_long_query(self) -> None:
        executed_sqls: list[str] = []

        async def _fake_exec(clause, params=None):
            executed_sqls.append(str(clause))
            res = MagicMock()
            res.fetchall.return_value = []
            res.fetchone.return_value = (0,)
            return res

        fake_sess = MagicMock()
        fake_sess.execute = AsyncMock(side_effect=_fake_exec)
        await _collect_quality_probes(fake_sess, datetime.now(timezone.utc) - timedelta(days=7))
        dup_queries = [q for q in executed_sqls if "GROUP BY experience_id, source" in q]
        assert len(dup_queries) == 2
        for q in dup_queries:
            assert "source LIKE 'implicit%'" in q

        long_query = "Milestone M1 summary " + ("x" * 305)
        mock_repo = MagicMock()
        mock_log = MagicMock()
        mock_log.id = uuid.uuid4()
        mock_repo.create = AsyncMock(return_value=mock_log)
        mock_session = AsyncMock()
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__.return_value = mock_session
        mock_ctx.__aexit__.return_value = False
        with (
            patch("team_memory.services.memory.memory_operations.get_session", return_value=mock_ctx),
            patch("team_memory.services.memory.memory_operations.SearchLogRepository", return_value=mock_repo),
        ):
            payload = {"results": [], "intent_type": "general"}
            await _maybe_write_search_log(payload, "postgresql://test", "team_doc", query=long_query)
            assert payload.get("search_log_id") == str(mock_log.id)
            assert mock_repo.create.await_args.kwargs.get("is_noise") is True
            assert mock_repo.create.await_args.kwargs.get("noise_reason") == "rule"

        hollow_queries = [q for q in executed_sqls if "char_length(trim(COALESCE(title, ''))) < 5" in q]
        assert len(hollow_queries) == 1
        assert "exp_status IN ('published', 'promoted')" in hollow_queries[0]

    @pytest.mark.asyncio
    async def test_skip_llm_hollow_payload_guard_and_quality_gate_no_stale_payload(self) -> None:
        cfg = DaemonConfig()
        cfg.refinement.quality_gate_enabled = True
        async with ConversationBuffer(":memory:") as buf:
            sink = AsyncMock()
            sink.recall = AsyncMock(return_value=[])
            sink.draft_save = AsyncMock(return_value={"id": "exp-discarded"})
            sink.draft_publish = AsyncMock(return_value={})
            sink.update_experience = AsyncMock(return_value={})

            await buf.add_message("sess-noise", "assistant", "short noise response", project="team_doc")
            await buf.mark_needs_refinement("sess-noise")

            worker = RefinementWorker(cfg, buf, sink)
            with patch.object(
                worker,
                "_call_llm",
                new=AsyncMock(return_value={"title": "", "problem": "", "solution": ""}),
            ):
                await worker._tick()

            sess = await buf.get_session("sess-noise")
            assert sess is not None
            assert sess["status"] == "skipped"
            assert sess["refined_payload"] is None
            sink.delete_experience.assert_awaited_once_with("exp-discarded")
            sink.draft_publish.assert_not_awaited()

            # Even if legacy stale hollow refined_payload exists, skip_llm must skip instead of publishing
            import json as _json

            await buf.ensure_session("sess-stale-skip", project="team_doc")
            await buf._db.execute(
                "UPDATE sessions SET status='needs_refinement', refined_payload=? WHERE id='sess-stale-skip'",
                (_json.dumps({"experience_id": "exp-ghost", "structured": {"title": ""}}),),
            )
            await buf._db.commit()

            await worker._tick()
            stale_sess = await buf.get_session("sess-stale-skip")
            assert stale_sess is not None
            assert stale_sess["status"] == "skipped"
            assert stale_sess["refined_payload"] is None
            sink.draft_publish.assert_not_awaited()
            sink.update_experience.assert_not_awaited()
