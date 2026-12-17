"""Tests for TeamMemory Closed-Loop Feedback & Attribution Optimizations (P0-1, P0-2, P1-1, P1-2, P2)."""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from team_memory.hooks.platforms.antigravity.pre_invocation import is_noise_prompt
from team_memory.services.analysis.implicit_feedback import (
    evaluate_negative_candidates,
    record_implicit_positive_feedback,
)
from team_memory.services.memory.experience.lifecycle import ExperienceLifecycleMixin
from team_memory.services.memory.ops.save import _process_piggybacked_feedback
from team_memory.services.search.search_log_writer import evaluate_rule_based_adoption


class TestP12PreInvocationNoiseFilter:
    """P1-2: 0ms local noise filter for PreInvocation."""

    def test_noise_prompts_detected(self):
        noise_cases = [
            "好的",
            "好的，收到",
            "继续",
            "继续吧",
            "ok",
            "OK",
            "yes",
            "proceed",
            "明白了",
            "知道了",
            "可以",
            "行",
            "没问题",
            "/compact",
            "   /compact   ",
            "/clear",
            "continue",
            "  ",
            "",
            "???",
            "。。。\n",
            "/Users/dev/Work/agent/team_doc/src/main.py",
            "src/team_memory/server.py",
            "cd /path/to/project && git status",
            "============================= test session starts ==============================",
            "=== test session starts ===",
            "Traceback (most recent call last):\n  File \"app.py\", line 1",
            "fast-syntax-check failed on mobile-sdk-ios",
            "[工作区锁定: /Users/dev/Work/worktrees/mobile-sdk-ios (fix/test)]",
            "diff --git a/src/foo.py b/src/foo.py",
        ]
        for prompt in noise_cases:
            assert is_noise_prompt(prompt) is True, f"Expected '{prompt}' to be detected as noise"

    def test_substantive_prompts_preserved(self):
        substantive_cases = [
            "如何优化 PostgreSQL 向量检索的召回率？",
            "修复 test_attribution_scoring.py 中的空指针异常",
            "好的，现在帮我把这个函数重构成支持异步调用的版本",
            "为什么 search_logs 中 is_noise 字段总是为 True？",
            "查看当前系统的 P95 延迟并给出分析报告",
        ]
        for prompt in substantive_cases:
            assert is_noise_prompt(prompt) is False, f"Expected '{prompt}' to be preserved as substantive"


class TestP01StrongRuleAdoptionAndPruning:
    """P0-1: Strong rule adoption, memory_get signal, and response buffer pruning."""

    def test_memory_get_strong_rule_adoption(self):
        exp_id = "018f3a5b-9c2d-7e1f-8a0b-123456789abc"
        exp_list = [{"id": exp_id, "title": "Postgres Vector Index Fix", "problem": "Slow search"}]

        # Tool observation with memory_get and matching exp_id
        tool_observations = [
            {
                "tool_name": "memory_get",
                "tool_input": {"experience_id": exp_id},
                "status": "success",
            }
        ]

        res = evaluate_rule_based_adoption(
            exp_list, "Here is the plan.", tool_observations=tool_observations
        )
        assert res.was_used is True
        assert exp_id in res.matched_exp_ids
        assert res.is_strong is True

    def test_explicit_id_and_uri_strong_rule(self):
        exp_id = "018f3a5b-9c2d-7e1f-8a0b-123456789abc"
        exp_list = [{"id": exp_id, "title": "Memory System Cache", "problem": "High latency"}]

        # URI mention
        response = f"Refer to tm://exp/{exp_id} for details."
        res_uri = evaluate_rule_based_adoption(exp_list, response)
        assert res_uri.was_used is True
        assert exp_id in res_uri.matched_exp_ids
        assert res_uri.is_strong is True

        # 8-char hex prefix mention
        short_id = exp_id[:8]
        response_short = f"Based on exp {short_id}, we apply the fix."
        res_short = evaluate_rule_based_adoption(exp_list, response_short)
        assert res_short.was_used is True
        assert exp_id in res_short.matched_exp_ids
        assert res_short.is_strong is True

    def test_technical_token_strong_rule(self):
        exp_id = str(uuid.uuid4())
        exp_list = [
            {
                "id": exp_id,
                "title": "Fixing Postgres ivfflat_probes_config",
                "solution": "Adjust ivfflat_probes_config to 10 in postgresql.conf",
            }
        ]
        response = "We set ivfflat_probes_config in postgresql.conf to optimize search."
        res = evaluate_rule_based_adoption(exp_list, response)
        assert res.was_used is True
        assert exp_id in res.matched_exp_ids
        assert res.is_strong is True

    def test_response_buffer_pruning(self):
        from team_memory.daemon.runtime.routes.hooks import _should_prune_from_response_buffer

        assert _should_prune_from_response_buffer("") is True
        assert _should_prune_from_response_buffer("好的") is True
        assert _should_prune_from_response_buffer("继续。") is True
        assert _should_prune_from_response_buffer("OK，收到。") is True

        # Substantive responses should not be pruned
        assert _should_prune_from_response_buffer("Here is the updated implementation of the feedback loop.") is False


class TestP02TieredPositiveFeedbackWeights:
    """P0-2: Decoupled was_used and tiered positive feedback weights."""

    @pytest.mark.asyncio
    async def test_tiered_weights_strong_rule_vs_localized(self):
        from contextlib import asynccontextmanager

        exp_id = str(uuid.uuid4())
        tenant_id = str(uuid.uuid4())

        mock_result = MagicMock()
        mock_result.fetchone = MagicMock(
            side_effect=[
                (uuid.UUID(exp_id),),  # case 1 exp exists
                (0,),                  # case 1 daily cap
                (uuid.uuid4(),),       # case 1 insert returning id
                (uuid.UUID(exp_id),),  # case 2 exp exists
                (0,),                  # case 2 daily cap
                (uuid.uuid4(),),       # case 2 insert returning id
            ]
        )

        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(return_value=mock_result)

        @asynccontextmanager
        async def mock_get_session(*args, **kwargs):
            yield mock_session

        with patch("team_memory.services.analysis.implicit_feedback.get_session", side_effect=mock_get_session):
            # Case 1: Strong rule -> weight 0.5
            res_rule = await record_implicit_positive_feedback(
                db_url="sqlite+aiosqlite:///:memory:",
                result_ids=[{"id": exp_id}],
                adopted_ids=[exp_id],
                faithfulness_score=0.9,
                was_used=True,
                source="implicit_rule",
                tenant_id=tenant_id,
            )
            assert res_rule["recorded"] == 1

            # Case 2: Localized adoption (faithfulness 0.4 < 0.7) with adopted_ids -> weight 0.3
            res_local = await record_implicit_positive_feedback(
                db_url="sqlite+aiosqlite:///:memory:",
                result_ids=[{"id": exp_id}],
                adopted_ids=[exp_id],
                faithfulness_score=0.4,
                was_used=True,
                source="implicit_judge",
                tenant_id=tenant_id,
            )
            assert res_local["recorded"] == 1

            # Case 3: Low faithfulness without adopted_ids -> below threshold
            res_below = await record_implicit_positive_feedback(
                db_url="sqlite+aiosqlite:///:memory:",
                result_ids=[{"id": exp_id}],
                adopted_ids=None,
                faithfulness_score=0.4,
                was_used=True,
                source="implicit_judge",
                tenant_id=tenant_id,
            )
            assert res_below["recorded"] == 0
            assert res_below["skipped_reason"] == "below_threshold"


class TestP11SessionAggregateAttributionAndDeduplication:
    """P1-1: Multi-turn recall deduplication across conversation."""

    def test_evaluate_negative_candidates_deduplicates_by_conversation(self):
        tenant_id = str(uuid.uuid4())
        exp_id = str(uuid.uuid4())
        conv_id = "test-conv-123"

        # 3 searches in the SAME conversation, all with was_used=False
        log_rows = [
            {
                "tenant_id": tenant_id,
                "result_ids": [exp_id],
                "was_used": False,
                "relevance_score": 0.85,
                "is_noise": False,
                "stage_metrics": {"conversation_id": conv_id},
            },
            {
                "tenant_id": tenant_id,
                "result_ids": [exp_id],
                "was_used": False,
                "relevance_score": 0.85,
                "is_noise": False,
                "stage_metrics": {"conversation_id": conv_id},
            },
            {
                "tenant_id": tenant_id,
                "result_ids": [exp_id],
                "was_used": False,
                "relevance_score": 0.85,
                "is_noise": False,
                "stage_metrics": {"conversation_id": conv_id},
            },
        ]

        # With min_recalls=3: because they share the same conversation_id,
        # it counts as 1 conversation session, not 3 independent rejections!
        candidates = evaluate_negative_candidates(log_rows, min_recalls=3)
        assert len(candidates) == 0, "Same conversation multiple recalls must NOT be counted 3 times"

        # If they come from 3 DIFFERENT conversations
        log_rows_multi_conv = [
            {
                "tenant_id": tenant_id,
                "result_ids": [exp_id],
                "was_used": False,
                "relevance_score": 0.85,
                "is_noise": False,
                "stage_metrics": {"conversation_id": f"conv-{i}"},
            }
            for i in range(3)
        ]
        candidates_multi = evaluate_negative_candidates(log_rows_multi_conv, min_recalls=3)
        assert len(candidates_multi) == 1
        assert candidates_multi[0][1] == exp_id


class TestP2PiggybackedExplicitFeedback:
    """P2: Piggybacked explicit feedback on memory_save."""

    @pytest.mark.asyncio
    async def test_process_piggybacked_feedback_calls_service_feedback(self):
        helpful_id = str(uuid.uuid4())
        outdated_id = str(uuid.uuid4())

        mock_service = AsyncMock()

        counts = await _process_piggybacked_feedback(
            service=mock_service,
            user="test-agent",
            helpful_ids=[helpful_id],
            outdated_ids=[outdated_id],
        )

        assert counts == {"helpful": 1, "outdated": 1}

        # Check positive feedback recorded (rating=5, source="explicit_agent")
        mock_service.feedback.assert_any_call(
            experience_id=helpful_id,
            rating=5,
            feedback_by="test-agent",
            comment="piggybacked helpful feedback via memory_save",
            source="explicit_agent",
        )

        # Check negative feedback recorded (rating=1, source="explicit_agent")
        mock_service.feedback.assert_any_call(
            experience_id=outdated_id,
            rating=1,
            feedback_by="test-agent",
            comment="piggybacked outdated feedback via memory_save",
            source="explicit_agent",
        )

    @pytest.mark.asyncio
    async def test_pinned_and_verified_cards_protected_from_stale_on_negative_feedback(self):
        """Verify that rating <= 2 does not mark pinned or verified experiences as possibly_stale."""
        from contextlib import asynccontextmanager

        exp_id = str(uuid.uuid4())

        mock_repo = AsyncMock()
        mock_experience = MagicMock()
        mock_experience.is_pinned = True
        mock_experience.epistemic_tier = "verified"
        mock_repo.get_by_id.return_value = mock_experience

        class DummyService(ExperienceLifecycleMixin):
            def __init__(self):
                self._event_bus = None

            @asynccontextmanager
            async def _session_or(self, session):
                yield AsyncMock()

        service = DummyService()

        with patch("team_memory.services.memory.experience.lifecycle._experience_repo_cls", return_value=lambda s: mock_repo):
            await service.feedback(
                experience_id=exp_id,
                rating=1,
                feedback_by="test-agent",
                source="explicit_agent",
            )

            # mock_repo.update should NOT be called with staleness_status="possibly_stale"
            for call_args in mock_repo.update.call_args_list:
                assert call_args.kwargs.get("staleness_status") != "possibly_stale"


class TestEmptyGhostCardGuards:
    """Guardrails preventing empty or placeholder ghost cards from being published."""

    @pytest.mark.asyncio
    async def test_op_draft_publish_rejects_empty_and_placeholder_drafts(self):
        from team_memory.services.memory.ops.save import op_draft_publish

        mock_service = AsyncMock()

        # Case 1: empty title
        mock_service.get_by_id.return_value = {
            "id": str(uuid.uuid4()),
            "source": "pipeline",
            "status": "draft",
            "title": "",
            "description": "",
            "solution": None,
        }
        res1 = await op_draft_publish("admin", service=mock_service, draft_id=mock_service.get_by_id.return_value["id"])
        assert res1["error"] is True
        assert res1["code"] == "validation_error"

        # Case 2: placeholder "Draft xxx" title
        mock_service.get_by_id.return_value = {
            "id": str(uuid.uuid4()),
            "source": "pipeline",
            "status": "draft",
            "title": "Draft 5f8a92e9",
            "description": "你好！请问今天有什么我可以帮你的？",
            "solution": None,
        }
        res2 = await op_draft_publish("admin", service=mock_service, draft_id=mock_service.get_by_id.return_value["id"])
        assert res2["error"] is True
        assert res2["code"] == "validation_error"

        # Case 3: valid title but completely empty content
        mock_service.get_by_id.return_value = {
            "id": str(uuid.uuid4()),
            "source": "pipeline",
            "status": "draft",
            "title": "Valid Technical Title",
            "description": "",
            "solution": "",
        }
        res3 = await op_draft_publish("admin", service=mock_service, draft_id=mock_service.get_by_id.return_value["id"])
        assert res3["error"] is True
        assert res3["code"] == "validation_error"


class TestWritebackQualityHardening:
    """Verify isolation of strong_matched_ids, generic CamelCase filtering, and negative caps."""

    def test_strong_matched_ids_excludes_rule3_conceptual_matches(self) -> None:
        exp_strong = str(uuid.uuid4())
        exp_weak = str(uuid.uuid4())
        results = [
            {
                "id": exp_strong,
                "title": "Fix search_log_writer.py attribution bug",
                "tags": ["search"],
            },
            {
                "id": exp_weak,
                "title": "页面布局与自动化重构规范",
                "tags": ["layout"],
            },
        ]
        response = "我们修复了 search_log_writer.py 中的问题，同时调整了页面布局和自动化。"
        res = evaluate_rule_based_adoption(results, response)
        assert res.was_used is True
        assert res.is_strong is True
        assert exp_strong in res.matched_exp_ids
        assert exp_weak in res.matched_exp_ids
        assert res.strong_matched_ids == [exp_strong]
        assert res.strong_score == 0.85

    def test_generic_product_camelcase_does_not_trigger_strong_rule(self) -> None:
        exp_id = str(uuid.uuid4())
        results = [
            {
                "id": exp_id,
                "title": "PhonePilot 五分区文档体系",
                "tags": ["docs"],
            }
        ]
        response = "这个 PhonePilot 页面布局不太合理，需要调整。"
        res = evaluate_rule_based_adoption(results, response)
        assert res.is_strong is False
        assert res.strong_matched_ids == []

    def test_negative_feedback_caps_tightened_to_one(self) -> None:
        from team_memory.services.analysis.implicit_feedback import (
            NEGATIVE_DAILY_CAP,
            NEGATIVE_WEEKLY_CAP,
        )

        assert NEGATIVE_DAILY_CAP == 1
        assert NEGATIVE_WEEKLY_CAP == 1


class TestQualityProbes:
    """Verify data-quality invariant probes in observability."""

    def test_evaluate_quality_probes_all_green(self) -> None:
        from team_memory.services.analysis.observability import evaluate_quality_probes

        probes = {
            "rule_batch_inflation_count": 0,
            "duplicate_negative_exps": 0,
            "counter_drift_exps": 0,
            "hollow_cards_7d": 0,
            "noise_leakage_7d": 2,
        }
        status, alerts = evaluate_quality_probes(probes)
        assert status == "green"
        assert alerts == []
        assert "全部通过" in probes["reason"]

    def test_evaluate_quality_probes_flags_anomalies(self) -> None:
        from team_memory.services.analysis.observability import evaluate_quality_probes

        probes = {
            "rule_batch_inflation_count": 3,
            "duplicate_negative_exps": 2,
            "counter_drift_exps": 1,
            "hollow_cards_7d": 4,
            "noise_leakage_7d": 10,
        }
        status, alerts = evaluate_quality_probes(probes)
        assert status == "yellow"
        assert len(alerts) == 5


class TestRadicalOptimizationGates:
    """Tests for unified QueryGate noise rules, tech whitelist, and session response_buffer dedup."""

    def test_query_noise_blocks_meta_and_bare_projects_but_preserves_tech_signal(self) -> None:
        from team_memory.daemon.refinement.query_noise import (
            classify_noise_rule,
            has_technical_retrieval_signal,
        )

        # Noise blocked at 0ms
        assert classify_noise_rule("本会话做了什么工作？") is not None
        assert classify_noise_rule("本会话还要哪些工作未完成？") is not None
        assert classify_noise_rule("mobile_sdk_android") is not None
        assert classify_noise_rule("app-sdk-999 agent-common") is not None
        assert classify_noise_rule("当前所有工具调用均被本地环境的 pre-tool hook 拦截") is not None
        assert classify_noise_rule("iOS clang syntax check failed AppCrashReportTests.m") is not None

        # Real engineering prompts protected from LLM IntentGate mis-kill
        real_ios = "我需要测试在ios真机上，sdk在启动阶段时，上报的设备指纹特征信息，需要你依次启动 SampleAdSDK 和 Max"
        assert classify_noise_rule(real_ios) is None
        assert has_technical_retrieval_signal(real_ios) is True

    def test_response_buffer_zero_loss_session_dedup_and_noise_gate(self) -> None:
        from types import SimpleNamespace

        from team_memory.daemon.runtime.routes.hooks import _should_buffer_for_attribution

        app = SimpleNamespace(state=SimpleNamespace())
        # Empty results skipped
        ok, reason = _should_buffer_for_attribution(app, "conv-1", "how to fix crash", [])
        assert (ok, reason) == (False, "empty_results")

        # Noise query skipped
        ok, reason = _should_buffer_for_attribution(
            app, "conv-1", "[工作区锁定: /tmp/foo]", [{"id": "exp-1"}]
        )
        assert (ok, reason) == (False, "noise_query")

        # First valid turn passes
        ok, reason = _should_buffer_for_attribution(
            app, "conv-1", "SampleAdSDK crash fix", [{"id": "exp-2"}, {"id": "exp-1"}]
        )
        assert (ok, reason) == (True, "ok")

        # Second turn with identical card set (even in different order) deduplicated
        ok, reason = _should_buffer_for_attribution(
            app, "conv-1", "SampleAdSDK crash follow up", [{"id": "exp-1"}, {"id": "exp-2"}]
        )
        assert (ok, reason) == (False, "session_dedup")

        # Different card set in same conversation still buffered (zero information loss)
        ok, reason = _should_buffer_for_attribution(
            app, "conv-1", "SampleAdSDK banner fix", [{"id": "exp-3"}]
        )
        assert (ok, reason) == (True, "ok")



