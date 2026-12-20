"""Regression tests for T7 (2026-12-18): Orphan draft isolation, discard soft-delete,
session re-entry guard, observability probes, system helper short-circuit, and
idempotent orphan draft cleanup.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from team_memory.config.search import CacheConfig, RetrievalConfig, SearchConfig
from team_memory.daemon.buffers.conversation_buffer import ConversationBuffer, _derive_provisional_title
from team_memory.daemon.integration.intent_gate import IntentResult, fast_screen_intent
from team_memory.daemon.integration.tm_sink import LocalTMSink, RemoteTMSink
from team_memory.daemon.observe.agy_transcript_watcher import evaluate_agy_trajectory, import_agy_sessions
from team_memory.daemon.observe.codex_transcript_watcher import evaluate_codex_trajectory
from team_memory.daemon.quality.convergence_detector import ConvergenceDetector
from team_memory.daemon.refinement.chatgpt_importer import evaluate_chatgpt_session_value
from team_memory.daemon.refinement.draft_refiner import DraftRefiner
from team_memory.daemon.refinement.pipeline import (
    process_after_response,
    process_before_prompt,
    process_session_end,
    process_session_start,
)
from team_memory.daemon.refinement.query_noise import (
    NoiseReason,
    classify_noise_rule,
    has_technical_retrieval_signal,
    is_system_helper_session,
)
from team_memory.daemon.refinement.refinement_worker import RefinementWorker
from team_memory.daemon.runtime.config import DaemonConfig
from team_memory.services.analysis.observability import (
    _collect_quality_probes,
    evaluate_quality_probes,
    format_ops_digest,
)
from team_memory.services.maintenance.batch_ops import BatchOpsService
from team_memory.services.maintenance.janitor.orchestrator import MemoryJanitor
from team_memory.services.search.search_orchestrator import SearchOrchestrator
from team_memory.services.search.search_pipeline import SearchPipeline, SearchRequest, SearchResultItem
from team_memory.storage.models import DB_VECTOR_DIM
from team_memory.storage.query_builders import active_filter, build_fts_search, build_vector_search

# ---------------------------------------------------------------------------
# TC-01: RefinementWorker discard soft-delete + Local/Remote TMSink + non-reentry
# ---------------------------------------------------------------------------


class TestRefinementWorkerOrphanDraftCleanup:
    @pytest.mark.asyncio
    async def test_all_three_discard_branches_soft_delete_pg_draft_and_mark_skipped(self) -> None:
        """Structural fail, low quality score, and hard empty-title guard all soft-delete PG draft."""
        cfg = DaemonConfig()
        cfg.refinement.quality_gate_enabled = True
        cfg.refinement.quality_min_score = 60

        async with ConversationBuffer(":memory:") as buf:
            sink = AsyncMock()
            sink.recall = AsyncMock(return_value=[])
            sink.draft_publish = AsyncMock(return_value={})
            sink.update_experience = AsyncMock(return_value={})
            sink.delete_experience = AsyncMock(return_value={"deleted": True})

            worker = RefinementWorker(cfg, buf, sink)

            # 1) Structural check rejection
            await buf.add_message("sess-struct", "assistant", "trivial reply", project="team_memory")
            await buf.mark_needs_refinement("sess-struct")
            sink.draft_save = AsyncMock(return_value={"id": "exp-orphan-1"})
            with patch.object(worker, "_call_llm", new=AsyncMock(return_value={"title": "bad"})):
                await worker._tick()

            assert (await buf.get_session("sess-struct"))["status"] == "skipped"
            sink.delete_experience.assert_awaited_once_with("exp-orphan-1")

            # 2) Low quality score rejection
            sink.delete_experience.reset_mock()
            await buf.add_message("sess-lowscore", "assistant", "low quality reply", project="team_memory")
            await buf.mark_needs_refinement("sess-lowscore")
            sink.draft_save = AsyncMock(return_value={"id": "exp-orphan-2"})
            valid_struct = {
                "title": "Valid structural title",
                "problem": "x" * 60,
                "solution": "y" * 60,
                "tags": ["python"],
                "experience_type": "bugfix",
            }
            with (
                patch.object(worker, "_call_llm", new=AsyncMock(return_value=valid_struct)),
                patch.object(worker, "_quality_score", new=AsyncMock(return_value=25)),
            ):
                await worker._tick()

            assert (await buf.get_session("sess-lowscore"))["status"] == "skipped"
            sink.delete_experience.assert_awaited_once_with("exp-orphan-2")

            # 3) Hard placeholder/empty title guard (even when quality_gate_enabled=False)
            cfg_nogate = DaemonConfig()
            cfg_nogate.refinement.quality_gate_enabled = False
            worker_nogate = RefinementWorker(cfg_nogate, buf, sink)
            sink.delete_experience.reset_mock()
            await buf.add_message("sess-placeholder", "assistant", "placeholder reply", project="team_memory")
            await buf.mark_needs_refinement("sess-placeholder")
            sink.draft_save = AsyncMock(return_value={"id": "exp-orphan-3"})
            with patch.object(
                worker_nogate,
                "_call_llm",
                new=AsyncMock(return_value={"title": "Draft abcdef12", "problem": "p", "solution": "s"}),
            ):
                await worker_nogate._tick()

            assert (await buf.get_session("sess-placeholder"))["status"] == "skipped"
            sink.delete_experience.assert_awaited_once_with("exp-orphan-3")
            sink.draft_publish.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_duplicate_detected_candidate_is_never_deleted_on_discard(self) -> None:
        """When draft_save reuses an existing candidate via duplicate_detected, discard must NOT delete it."""
        cfg = DaemonConfig()
        cfg.refinement.quality_gate_enabled = True

        async with ConversationBuffer(":memory:") as buf:
            sink = AsyncMock()
            sink.recall = AsyncMock(return_value=[])
            sink.draft_save = AsyncMock(
                return_value={
                    "code": "duplicate_detected",
                    "candidates": [{"id": "existing-published-exp"}],
                }
            )
            sink.delete_experience = AsyncMock(return_value={"deleted": True})
            worker = RefinementWorker(cfg, buf, sink)

            await buf.add_message("sess-dedup-cand", "assistant", "some text", project="team_memory")
            await buf.mark_needs_refinement("sess-dedup-cand")
            with patch.object(worker, "_call_llm", new=AsyncMock(return_value={"title": "x"})):
                await worker._tick()

            assert (await buf.get_session("sess-dedup-cand"))["status"] == "skipped"
            sink.delete_experience.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_multi_turn_skipped_session_does_not_reenter_or_inflate_drafts(self) -> None:
        """Once rejected ('skipped'), subsequent turns must not reset to 'active' or create new PG drafts."""
        cfg = DaemonConfig()
        cfg.refinement.quality_gate_enabled = True

        async with ConversationBuffer(":memory:") as buf:
            sink = AsyncMock()
            sink.recall = AsyncMock(return_value=[])
            sink.draft_save = AsyncMock(return_value={"id": "exp-ku-1"})
            sink.delete_experience = AsyncMock(return_value={"deleted": True})
            sink.draft_publish = AsyncMock(return_value={})
            detector = ConvergenceDetector()
            refiner = DraftRefiner(sink, buf)
            worker = RefinementWorker(cfg, buf, sink)

            # Turn 1..3 converge and get rejected by quality gate -> status='skipped'
            for idx in range(3):
                res = await process_after_response(
                    {
                        "conversation_id": "conv-ku-loop",
                        "user_prompt": "https://wiki.example.com/doc/123" if idx == 0 else "继续看看",
                        "response_text": f"收到第 {idx + 1} 轮测试回复，已处理完成。",
                        "workspace_roots": [],
                    },
                    cfg,
                    sink,
                    buf,
                    detector,
                    refiner,
                )
            assert res["action"] == "needs_refinement"

            with patch.object(worker, "_call_llm", new=AsyncMock(return_value={"title": "https://ku"})):
                await worker._tick()

            assert sink.draft_save.await_count == 1
            sink.delete_experience.assert_awaited_once_with("exp-ku-1")
            assert (await buf.get_session("conv-ku-loop"))["status"] == "skipped"

            # Turn 4 & 5 & session_end on the same long session MUST NOT re-enter refinement
            for turn in (4, 5):
                res_later = await process_after_response(
                    {
                        "conversation_id": "conv-ku-loop",
                        "user_prompt": f"第 {turn} 轮追问",
                        "response_text": f"第 {turn} 轮已完成修复并通过验证。",
                        "workspace_roots": [],
                        "fully_idle": True,
                    },
                    cfg,
                    sink,
                    buf,
                    detector,
                    refiner,
                )
                assert res_later["convergence"] is False
                assert (await buf.get_session("conv-ku-loop"))["status"] == "skipped"

            end_res = await process_session_end(
                {"conversation_id": "conv-ku-loop"},
                cfg,
                sink,
                buf,
                refiner,
            )
            assert end_res["flushed"] is False
            await worker._tick()
            # Still only 1 draft_save ever executed across all 5 turns!
            assert sink.draft_save.await_count == 1

    @pytest.mark.asyncio
    async def test_local_and_remote_tmsink_delete_experience(self) -> None:
        """LocalTMSink delegates to service.soft_delete; RemoteTMSink calls DELETE and handles 404."""
        fake_ctx = SimpleNamespace(service=SimpleNamespace(soft_delete=AsyncMock(return_value=True)))
        with patch("team_memory.daemon.integration.tm_sink._daemon_context", return_value=fake_ctx):
            local_sink = LocalTMSink(user="daemon")
            out = await local_sink.delete_experience("exp-local-1")
            assert out == {"deleted": True, "id": "exp-local-1"}
            fake_ctx.service.soft_delete.assert_awaited_once_with("exp-local-1")

        remote_sink = RemoteTMSink(base_url="http://localhost:9111", user="daemon")
        req = httpx.Request("DELETE", "http://localhost:9111/api/v1/experiences/exp-404")
        resp_404 = httpx.Response(404, request=req, json={"detail": "Not found"})
        with patch.object(
            remote_sink,
            "_request",
            new=AsyncMock(side_effect=httpx.HTTPStatusError("404", request=req, response=resp_404)),
        ):
            out_404 = await remote_sink.delete_experience("exp-404")
            assert out_404["deleted"] is False
            assert out_404["not_found"] is True


# ---------------------------------------------------------------------------
# TC-02: SearchOrchestrator & SearchPipeline & SQL query_builders draft isolation
# ---------------------------------------------------------------------------


class TestSearchDraftIsolation:
    def test_query_builders_exclude_drafts_by_default_even_with_current_user(self) -> None:
        """build_vector_search and build_fts_search exclude draft rows even when current_user is set."""
        clauses_no_drafts = active_filter(current_user="admin", include_drafts=False)
        second_sql = str(clauses_no_drafts[1].compile(compile_kwargs={"literal_binds": True}))
        assert "created_by" not in second_sql
        assert "published" in second_sql

        vec_stmt = build_vector_search([0.1] * DB_VECTOR_DIM, current_user="admin", binary_quantize=False)
        vec_where = str(vec_stmt.compile(compile_kwargs={"literal_binds": True})).split("WHERE", 1)[1]
        assert "created_by" not in vec_where

        vec_with_drafts = build_vector_search(
            [0.1] * DB_VECTOR_DIM,
            current_user="admin",
            include_drafts=True,
            binary_quantize=False,
        )
        vec_drafts_where = str(vec_with_drafts.compile(compile_kwargs={"literal_binds": True})).split("WHERE", 1)[1]
        assert "created_by" in vec_drafts_where

        fts_stmt = build_fts_search("orphan draft", current_user="admin")
        assert "created_by" not in str(fts_stmt.compile()).split("WHERE", 1)[1]

    @pytest.mark.asyncio
    async def test_search_orchestrator_excludes_draft_by_default_and_skips_recall_count(self) -> None:
        """Default search drops status='draft' and never increments recall_count on excluded drafts."""
        draft_uid = str(uuid.uuid4())
        pub_uid = str(uuid.uuid4())
        mock_pipeline = MagicMock()
        mock_pipeline_result = MagicMock()
        mock_pipeline_result.results = [
            {"id": draft_uid, "title": "Orphan Draft", "score": 0.95, "status": "draft"},
            {"id": pub_uid, "title": "Published Fix", "score": 0.82, "status": "published"},
        ]
        mock_pipeline_result.search_type = "hybrid"
        mock_pipeline_result.reranked = False
        mock_pipeline_result.cached = False
        mock_pipeline_result.stage_metrics = {}
        mock_pipeline_result.stage_counts = {}
        mock_pipeline_result.degraded = False
        mock_pipeline_result.degraded_reason = None
        mock_pipeline_result.low_confidence = False
        mock_pipeline.search = AsyncMock(return_value=mock_pipeline_result)

        orchestrator = SearchOrchestrator(
            search_pipeline=mock_pipeline,
            embedding_provider=MagicMock(),
            db_url="sqlite://",
        )
        mock_session = AsyncMock()
        mock_repo = MagicMock()
        mock_repo.increment_recall_count = AsyncMock()

        with (
            patch("team_memory.storage.database.get_session") as mock_gs,
            patch(
                "team_memory.services.search.search_orchestrator.ExperienceRepository",
                return_value=mock_repo,
            ),
        ):
            mock_gs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_gs.return_value.__aexit__ = AsyncMock(return_value=False)

            res_default = await orchestrator.search(query="fix", user_name="admin")
            assert [r["id"] for r in res_default.results] == [pub_uid]
            mock_repo.increment_recall_count.assert_awaited_once_with(uuid.UUID(pub_uid))

            # Explicit include_drafts=True allows draft with 0.7x score penalty
            mock_repo.increment_recall_count.reset_mock()
            res_with_drafts = await orchestrator.search(
                query="fix",
                user_name="admin",
                include_drafts=True,
            )
            by_id = {r["id"]: r for r in res_with_drafts.results}
            assert draft_uid in by_id
            assert by_id[draft_uid]["score"] == pytest.approx(round(0.95 * 0.7, 4))
            assert mock_repo.increment_recall_count.await_count == 2

    @pytest.mark.asyncio
    async def test_search_pipeline_filters_draft_before_top_k_truncation(self) -> None:
        """Draft candidates cannot crowd out published candidates before max_results truncation."""
        pipeline = SearchPipeline(
            embedding_provider=MagicMock(),
            search_config=SearchConfig(
                mode="fts",
                adaptive_filter=False,
                enable_graph=False,
                enable_exact_boost=False,
                popularity_enabled=False,
            ),
            retrieval_config=RetrievalConfig(),
            cache_config=CacheConfig(enabled=False),
            db_url="",
        )
        fused_items = [
            SearchResultItem(data={"id": "d1", "title": "Draft 1", "exp_status": "draft"}, score=0.99),
            SearchResultItem(data={"id": "d2", "title": "Draft 2", "exp_status": "draft"}, score=0.98),
            SearchResultItem(data={"id": "p1", "title": "Pub 1", "exp_status": "published"}, score=0.70),
        ]
        pipeline._run_parallel_prefetch = AsyncMock(
            return_value=(([], [], 0), (None, 0, False, None), (None, 0), 0)
        )
        pipeline._retrieve_and_fuse = AsyncMock(return_value=list(fused_items))

        out_default = await pipeline.search(AsyncMock(), SearchRequest(query="test", max_results=1))
        assert [r["id"] for r in out_default.results] == ["p1"]

        pipeline._retrieve_and_fuse = AsyncMock(return_value=list(fused_items))
        out_inc = await pipeline.search(
            AsyncMock(),
            SearchRequest(query="test", max_results=2, include_drafts=True),
        )
        assert [r["id"] for r in out_inc.results] == ["d1", "d2"]


# ---------------------------------------------------------------------------
# TC-03: Observability vector coverage denominator & 2h orphan draft yellow probe
# ---------------------------------------------------------------------------


class TestObservabilityAndBatchOpsCalibration:
    @pytest.mark.asyncio
    async def test_batch_ops_missing_embedding_excludes_draft(self) -> None:
        svc = BatchOpsService(db_url="postgresql+asyncpg://test/test")
        mock_session = AsyncMock()
        mappings_mock = MagicMock()
        mappings_mock.all.return_value = []
        exec_res = MagicMock()
        exec_res.mappings.return_value = mappings_mock
        mock_session.execute = AsyncMock(return_value=exec_res)

        @asynccontextmanager
        async def _cm(_url):
            yield mock_session

        with patch("team_memory.services.maintenance.batch_ops.get_session", _cm):
            await svc.list_experiences_missing_embedding(limit=10)

        sql_str = str(mock_session.execute.call_args[0][0])
        assert "exp_status IN ('published', 'promoted')" in sql_str

    @pytest.mark.asyncio
    async def test_orphan_drafts_2h_probe_triggers_yellow_alert_in_ops_digest(self) -> None:
        executed_sqls: list[str] = []

        async def _fake_exec(clause, params=None):
            sql = str(clause)
            executed_sqls.append(sql)
            res = MagicMock()
            if "exp_status = 'draft'" in sql and "SELECT COUNT(*)" in sql:
                res.fetchone.return_value = (12,)
                res.fetchall.return_value = []
            elif "exp_status = 'draft'" in sql and "LIMIT 3" in sql:
                res.fetchall.return_value = [("1e1f5e09-1fa2", "sample_hub", "你是 Agent Observatory 的执行轨迹分析员")]
                res.fetchone.return_value = None
            else:
                res.fetchone.return_value = (0,)
                res.fetchall.return_value = []
            return res

        fake_sess = MagicMock()
        fake_sess.execute = AsyncMock(side_effect=_fake_exec)
        probes = await _collect_quality_probes(fake_sess, datetime.now(timezone.utc) - timedelta(days=7))
        assert probes["orphan_drafts_2h"] == 12
        assert probes["samples"]["orphan_drafts_2h"][0]["experience_id"] == "1e1f5e09"

        status, alerts = evaluate_quality_probes(probes)
        assert status == "yellow"
        assert any("孤儿草稿堆积: 12 条" in a["message"] for a in alerts)

        digest = format_ops_digest(
            {
                "overall_status": "yellow",
                "alerts": alerts,
                "quality_probes": probes,
                "subsystems": {},
            }
        )
        assert "孤儿草稿堆积: 12 条" in digest


# ---------------------------------------------------------------------------
# TC-04: System helper prompt short-circuit across Noise / IntentGate / Pipeline / Watchers
# ---------------------------------------------------------------------------


class TestSystemHelperPromptShortCircuit:
    @pytest.mark.parametrize(
        ("prompt", "project"),
        [
            ("任意用户输入内容", "title_helper"),
            ("Generate a concise, specific task title from the supplied conversation", "team_memory"),
            ("<USER_REQUEST>\nGenerate a concise, specific task title from the conversation\n</USER_REQUEST>", "default"),
            ("你是 Agent Observatory 的执行轨迹分析员，请输出 JSON", "sample_hub"),
            ("<USER_REQUEST>\n你是 Agent Observatory 的执行轨迹分析员\n</USER_REQUEST>", "sample_hub"),
            ("【PASEO-HUB-v1 | 5f92133a | 仅覆盖下文所有通知与退出路径】", "team_memory"),
        ],
    )
    def test_helper_detection_and_fast_gates(self, prompt: str, project: str) -> None:
        assert is_system_helper_session(prompt, project=project) is True
        if project != "title_helper":
            assert classify_noise_rule(prompt) is NoiseReason.RULE
            assert has_technical_retrieval_signal(prompt) is False
            assert fast_screen_intent(prompt) is IntentResult.NONE

    @pytest.mark.asyncio
    async def test_pipeline_short_circuits_helper_sessions_without_creating_drafts(self) -> None:
        cfg = DaemonConfig()
        async with ConversationBuffer(":memory:") as buf:
            sink = AsyncMock()
            sink.recall = AsyncMock(return_value=[{"id": "1", "title": "Should not recall"}])
            detector = ConvergenceDetector()
            refiner = DraftRefiner(sink, buf)

            # 1) session_start with project=title_helper -> no session created, no recall
            s_res = await process_session_start(
                {"conversation_id": "conv-title-1", "project": "title_helper", "workspace_roots": []},
                cfg,
                sink,
                buf,
            )
            assert s_res["l0_manifest"] == ""
            assert await buf.get_session("conv-title-1") is None
            sink.recall.assert_not_awaited()

            # 2) before_prompt with Agent Observatory prompt -> no message buffered, no recall
            b_res = await process_before_prompt(
                {
                    "conversation_id": "conv-obs-1",
                    "prompt": "<USER_REQUEST>\n你是 Agent Observatory 的执行轨迹分析员，分析轨迹 JSON\n</USER_REQUEST>",
                    "workspace_roots": [],
                },
                cfg,
                sink,
                buf,
            )
            assert b_res["is_noise"] is True
            assert await buf.get_session("conv-obs-1") is None
            sink.recall.assert_not_awaited()

            # 3) after_response with PASEO-HUB-v1 prompt -> no messages buffered, no convergence
            a_res = await process_after_response(
                {
                    "conversation_id": "conv-paseo-1",
                    "user_prompt": "【PASEO-HUB-v1 | 5f92133a | 仅覆盖下文所有通知与退出路径】",
                    "response_text": "已收到通知并完成全部状态同步。",
                    "workspace_roots": [],
                    "fully_idle": True,
                },
                cfg,
                sink,
                buf,
                detector,
                refiner,
            )
            assert a_res["convergence"] is False
            assert await buf.get_session("conv-paseo-1") is None

    def test_provisional_title_strips_user_request_xml_wrapper(self) -> None:
        title = _derive_provisional_title("<USER_REQUEST>\n修复 PostgreSQL 连接池泄漏问题\n</USER_REQUEST>", "")
        assert title == "修复 PostgreSQL 连接池泄漏问题"

    @pytest.mark.asyncio
    async def test_watchers_skip_helper_prompts_and_skipped_sessions(self, tmp_path) -> None:
        helper_parsed = {
            "turns": [
                {"role": "user", "content": "你是 Agent Observatory 的执行轨迹分析员"},
                {"role": "assistant", "content": '{"summary": "trajectory analysis"}'},
            ],
            "recent_tools": [{"tool": "read_file"}],
        }
        assert evaluate_agy_trajectory(helper_parsed) == (False, "system_helper_prompt")
        assert evaluate_codex_trajectory(helper_parsed) == (False, "system_helper_prompt")
        assert evaluate_chatgpt_session_value(helper_parsed["turns"])[0] is False

        # Verify import_agy_sessions does not re-queue a session already marked 'skipped'
        async with ConversationBuffer(":memory:") as buf:
            await buf.ensure_session("agy-conv-skip", "team_memory")
            await buf.mark_session("agy-conv-skip", "skipped")
            t_file = tmp_path / "brain" / "conv-skip" / ".system_generated" / "logs" / "transcript.jsonl"
            t_file.parent.mkdir(parents=True)
            t_file.write_text("{}", encoding="utf-8")
            real_parsed = {
                "turns": [
                    {"role": "user", "content": "排查 pytest 报错问题"},
                    {"role": "assistant", "content": "定位到 async fixture 未关闭导致异常" * 10},
                ],
                "recent_tools": [{"tool": "run_command", "target_files": []}],
            }
            with patch(
                "team_memory.daemon.observe.agy_transcript_watcher.parse_antigravity_transcript",
                return_value=real_parsed,
            ):
                res = await import_agy_sessions(buf=buf, file_path=t_file, project="team_memory")
            assert res["imported"] == 0
            assert res["skipped"] == 1
            assert res["skipped_details"][0]["reason"] == "already_skipped"
            assert (await buf.get_session("agy-conv-skip"))["status"] == "skipped"


# ---------------------------------------------------------------------------
# TC-05: Idempotent cleanup_orphan_drafts (--dry-run preview + idempotent soft-delete)
# ---------------------------------------------------------------------------


class TestCleanupOrphanDrafts:
    @pytest.mark.asyncio
    async def test_dry_run_is_read_only_and_live_run_is_idempotent(self) -> None:
        old_ts = datetime.now(timezone.utc) - timedelta(hours=3)
        orphan1 = SimpleNamespace(
            id=uuid.uuid4(),
            project="sample_hub",
            title="你是 Agent Observatory 的执行轨迹分析员",
            solution="",
            exp_status="draft",
            is_deleted=False,
            deleted_at=None,
            recall_count=2,
            created_at=old_ts,
        )
        orphan2 = SimpleNamespace(
            id=uuid.uuid4(),
            project="title_helper",
            title="Generate a concise, specific task title",
            solution=None,
            exp_status="draft",
            is_deleted=False,
            deleted_at=None,
            recall_count=0,
            created_at=old_ts,
        )
        active_rows = [orphan1, orphan2]

        mock_session = AsyncMock()

        async def _fake_execute(_query):
            live = [r for r in active_rows if not r.is_deleted]
            scalars_mock = MagicMock()
            scalars_mock.all.return_value = live
            res = MagicMock()
            res.scalars.return_value = scalars_mock
            return res

        mock_session.execute = AsyncMock(side_effect=_fake_execute)
        mock_session.commit = AsyncMock()

        janitor = MemoryJanitor(db_url="postgresql+asyncpg://localhost/test")

        @asynccontextmanager
        async def _fake_sess_cm():
            yield mock_session

        with patch.object(janitor, "_session", _fake_sess_cm):
            # 1) Dry-run: strictly read-only, zero commit, exact preview counts
            preview = await janitor.cleanup_orphan_drafts(older_than_minutes=120, dry_run=True)
            assert preview["dry_run"] is True
            assert preview["matched_count"] == 2
            assert preview["soft_deleted_count"] == 0
            assert len(preview["samples"]) == 2
            assert orphan1.is_deleted is False
            mock_session.commit.assert_not_awaited()

            # 2) First live run: soft-deletes both orphans
            live1 = await janitor.cleanup_orphan_drafts(older_than_minutes=120, dry_run=False)
            assert live1["dry_run"] is False
            assert live1["matched_count"] == 2
            assert live1["soft_deleted_count"] == 2
            assert orphan1.is_deleted is True and orphan1.deleted_at is not None
            assert orphan2.is_deleted is True and orphan2.deleted_at is not None
            mock_session.commit.assert_awaited_once()

            # 3) Second live run: idempotent (0 matched, 0 commits)
            mock_session.commit.reset_mock()
            live2 = await janitor.cleanup_orphan_drafts(older_than_minutes=120, dry_run=False)
            assert live2["matched_count"] == 0
            assert live2["soft_deleted_count"] == 0
            mock_session.commit.assert_not_awaited()
