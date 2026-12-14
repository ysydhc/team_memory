"""Unit tests for PersonalMemory v2 Next-Gen Upgrade:
1. Admission gatekeeper (one-off UI/color/page drop + platform-specific project downgrade)
2. Time-decay effective priority anchored on last_hit_at + evidence_count buffering
3. Grey-zone lexical + vector hybrid deduplication & post-upsert cap enforcement
4. Counterbalance watchouts + 30d dynamic horizon in PreInvocation [PERSONA] block
5. AutoDream cross-persona consolidation & watchout synthesis
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from team_memory.daemon.integration.auto_dream import AutoDreamWorker
from team_memory.daemon.refinement import pipeline as pipeline_mod
from team_memory.daemon.refinement.pipeline import process_before_prompt
from team_memory.daemon.runtime.config import AutoDreamSettings, DaemonConfig, ProjectMapping
from team_memory.services.memory.personal_memory import (
    PersonalMemoryService,
    classify_memory_admission,
    compute_effective_priority,
    substantive_lexical_jaccard,
)
from team_memory.services.search.progressive_disclosure import get_session_working_set
from team_memory.storage.personal_memory_repository import normalize_scope


@dataclass
class _MemRow:
    id: uuid.UUID
    user_id: str
    content: str
    scope: str = "global"
    project: str | None = None
    profile_kind: str = "static"
    persona: str = "coding"
    priority: int = 80
    evidence_count: int = 1
    last_hit_at: datetime | None = None
    context_hint: str | None = None
    _similarity: float = 0.5
    created_at: datetime | None = None
    updated_at: datetime | None = None


class TestAdmissionGateAndScopeRouting:
    """Verify one-off UI/debug details are dropped and host-specific rules downgrade to project."""

    @pytest.mark.parametrize(
        "one_off_text",
        [
            "调试时喜欢设置醒目的调试颜色如绿色背景、红色热区",
            "管理设置页面支持滑动查看全部配置",
            "交互反馈偏好使用灵动岛提示",
            "将按钮间距设置为 16px 保持紧凑",
            "处理 proj-sdk-588 需求时先验证接口",
        ],
    )
    def test_drops_one_off_ui_and_debug_color_noise(self, one_off_text: str) -> None:
        action, _scope, _proj, _reason = classify_memory_admission(one_off_text, strict=True)
        assert action == "drop"

    def test_downgrades_platform_specific_global_to_project(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TM_PROJECT_DOMAIN_RULES_JSON", raising=False)
        action, scope, proj, reason = classify_memory_admission(
            "修改 iOS 采集逻辑时同步检查 PrivacyInfo.xcprivacy 双处一致性",
            scope="global",
            project=None,
            profile_kind="static",
        )
        assert action == "downgrade_project"
        assert scope == "project"
        assert proj == "mobile-sdk-ios"
        assert "mobile-sdk-ios" in reason

    def test_allows_counterbalance_in_normalize_scope(self) -> None:
        assert normalize_scope("global", profile_kind="counterbalance") == (
            "global",
            None,
            "counterbalance",
        )


class TestTimeDecayAndEvidenceBuffering:
    """Verify 6-month-old unreinforced p=100 decays below fresh/repeated habits."""

    def test_six_month_unreinforced_singleton_decays_sharply(self) -> None:
        now = datetime(2026, 12, 10, tzinfo=timezone.utc)
        stale_hit = datetime(2026, 7, 2, tzinfo=timezone.utc)  # ~161 days ago

        stale_singleton = compute_effective_priority(
            100, "static", stale_hit, evidence_count=1, now=now
        )
        fresh_core = compute_effective_priority(
            82, "static", now - timedelta(days=10), evidence_count=4, now=now
        )
        repeated_old_core = compute_effective_priority(
            90, "static", now - timedelta(days=90), evidence_count=8, now=now
        )

        # 161d old singleton (131d past 30d grace) drops below 50, losing Top-10 spot
        assert stale_singleton < 50.0
        assert fresh_core == 82.0
        assert repeated_old_core > 70.0
        assert fresh_core > repeated_old_core > stale_singleton

    def test_dynamic_decays_fast_with_14d_half_life(self) -> None:
        now = datetime(2026, 12, 10, tzinfo=timezone.utc)
        eff_14d = compute_effective_priority(
            80, "dynamic", now - timedelta(days=14), evidence_count=1, now=now
        )
        assert 39.5 <= eff_14d <= 40.5


class TestGreyZoneDedupAndCapOrder:
    """Verify grey-zone lexical+vector dedup and eviction only on true new inserts."""

    def test_substantive_lexical_jaccard_catches_paraphrases_not_generic_framing(self) -> None:
        sim_same = substantive_lexical_jaccard(
            "倾向于必须真机实测验证，拒绝仅靠单元测试验收",
            "习惯要求真机实测与录屏取证，不接受仅靠单元测试",
        )
        sim_diff = substantive_lexical_jaccard(
            "倾向于在编码前先对齐架构方案",
            "倾向于使用高密度图表展示基准数据",
        )
        assert sim_same >= 0.30
        assert sim_diff < 0.10

    @pytest.mark.asyncio
    async def test_write_does_not_evict_when_semantic_merge_occurs(self) -> None:
        emb_provider = MagicMock()
        emb_provider.encode_single = AsyncMock(return_value=[0.2] * 8)
        svc = PersonalMemoryService(embedding_provider=emb_provider, db_url="sqlite://")

        merged_mem = MagicMock()
        merged_mem._was_merged = True
        merged_mem.to_dict.return_value = {"id": str(uuid.uuid4()), "content": "merged"}

        mock_repo = MagicMock()
        mock_repo.upsert_by_semantic = AsyncMock(return_value=merged_mem)
        mock_repo.count_by_persona = AsyncMock(return_value=20)
        mock_repo.delete_oldest_by_persona = AsyncMock(return_value=True)

        mock_ctx = AsyncMock()
        mock_ctx.__aenter__.return_value = MagicMock()
        mock_ctx.__aexit__.return_value = False

        with (
            patch.object(svc, "_session", return_value=mock_ctx),
            patch(
                "team_memory.services.memory.personal_memory.PersonalMemoryRepository",
                return_value=mock_repo,
            ),
        ):
            res = await svc.write(user_id="admin", content="先方案对齐再改码", persona="coding")

        assert res is not None
        # Merged into existing row -> MUST NOT evict an existing persona item!
        mock_repo.delete_oldest_by_persona.assert_not_awaited()


class TestCounterbalanceAndLayeredPreInvocation:
    """Verify backward-compatible profile shape + layered [PERSONA] Watchouts injection."""

    @pytest.mark.asyncio
    async def test_build_profile_default_excludes_counterbalance_until_opted_in(self) -> None:
        now = datetime.now(timezone.utc)
        rows = [
            _MemRow(
                id=uuid.uuid4(),
                user_id="admin",
                content="编码前先对齐技术方案与边界",
                profile_kind="static",
                persona="coding",
                priority=88,
                evidence_count=6,
                last_hit_at=now,
                _similarity=0.72,
            ),
            _MemRow(
                id=uuid.uuid4(),
                user_id="admin",
                content="近期聚焦 team_doc 个人画像治理升级",
                profile_kind="dynamic",
                persona="general",
                priority=74,
                last_hit_at=now,
                _similarity=0.70,
            ),
            _MemRow(
                id=uuid.uuid4(),
                user_id="admin",
                content="当单次改动跨越多个模块出现大重构苗头时，提醒拆分为最小可回滚闭环",
                profile_kind="counterbalance",
                persona="coding",
                priority=80,
                context_hint="重构 架构 跨模块",
                last_hit_at=now,
                _similarity=0.65,
            ),
        ]
        emb = MagicMock()
        emb.encode_single = AsyncMock(return_value=[0.1] * 8)
        svc = PersonalMemoryService(embedding_provider=emb, db_url="test://")

        mock_repo = MagicMock()
        mock_repo.list_for_pull = AsyncMock(return_value=rows)
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__.return_value = MagicMock()
        mock_ctx.__aexit__.return_value = False

        with (
            patch.object(svc, "_session", return_value=mock_ctx),
            patch(
                "team_memory.services.memory.personal_memory.PersonalMemoryRepository",
                return_value=mock_repo,
            ),
        ):
            legacy = await svc.build_profile_for_user(
                user_id="admin",
                current_context="准备重构整个服务架构",
                max_items=5,
                max_tokens=300,
            )
            assert set(legacy.keys()) == {"static", "dynamic"}

            v2 = await svc.build_profile_for_user(
                user_id="admin",
                current_context="准备重构整个服务架构",
                persona="coding",
                max_items=5,
                max_tokens=300,
                include_counterbalance=True,
            )
            assert set(v2.keys()) == {"static", "dynamic", "counterbalance"}
            assert len(v2["counterbalance"]) == 1
            assert "最小可回滚闭环" in v2["counterbalance"][0]

    @pytest.mark.asyncio
    async def test_pre_invocation_formats_preferences_focus_and_watchouts(self) -> None:
        ws = get_session_working_set()
        ws.clear_session("sess-v2-persona")
        config = DaemonConfig(projects=[ProjectMapping(name="team_doc", path_patterns=["team_doc"])])
        sink = AsyncMock()
        sink.recall = AsyncMock(return_value=[])

        mock_pms = MagicMock()
        mock_pms.build_profile_for_user = AsyncMock(
            return_value={
                "static": ["先对齐架构边界再动手编码"],
                "dynamic": ["近 30 天聚焦记忆底座检索与画像升级"],
                "counterbalance": ["当出现顺手大重构苗头时，主动提醒收敛至最小闭环"],
            }
        )
        try:
            with patch.object(pipeline_mod, "_get_personal_memory_service", return_value=mock_pms):
                res = await process_before_prompt(
                    {
                        "conversation_id": "sess-v2-persona",
                        "workspace_roots": ["/work/team_doc"],
                        "prompt": "请帮我重构整个存储与缓存架构",
                    },
                    config,
                    sink,
                )
            pctx = res["persona_context"]
            assert "[PERSONA: coding]" in pctx
            assert "Preferences:" in pctx
            assert "Current Focus (30d):" in pctx
            assert "Copilot Watchouts:" in pctx
            assert "⚠️ 当出现顺手大重构苗头时" in pctx
        finally:
            ws.clear_session("sess-v2-persona")


class TestAutoDreamPersonaConsolidation:
    """Verify AutoDreamPersonaMixin clusters duplicates and synthesizes watchouts."""

    @pytest.mark.asyncio
    async def test_auto_dream_persona_consolidate_dry_run_and_apply(self) -> None:
        cfg = DaemonConfig()
        cfg.auto_dream = AutoDreamSettings(
            enabled=True,
            persona_consolidate_enabled=True,
            persona_merge_threshold=0.75,
        )
        sink = AsyncMock()
        worker = AutoDreamWorker(config=cfg, sink=sink)

        now_iso = datetime.now(timezone.utc).isoformat()
        fake_rows = [
            {
                "id": str(uuid.uuid4()),
                "tenant_id": "t1",
                "user_id": "admin",
                "content": "调试时喜欢设置醒目的调试颜色如绿色背景",
                "scope": "global",
                "project": None,
                "profile_kind": "static",
                "persona": "debugging",
                "priority": 100,
                "evidence_count": 1,
                "last_hit_at": now_iso,
                "embedding": [0.0, 1.0, 0.0],
            },
            {
                "id": str(uuid.uuid4()),
                "tenant_id": "t1",
                "user_id": "admin",
                "content": "必须经过真机实测验收，拒绝仅靠单测",
                "scope": "global",
                "project": None,
                "profile_kind": "static",
                "persona": "debugging",
                "priority": 85,
                "evidence_count": 2,
                "last_hit_at": now_iso,
                "embedding": [0.95, 0.05, 0.0],
            },
            {
                "id": str(uuid.uuid4()),
                "tenant_id": "t1",
                "user_id": "admin",
                "content": "功能交付要求真机实测与录屏证据，不接受只跑单元测试",
                "scope": "global",
                "project": None,
                "profile_kind": "static",
                "persona": "coding",
                "priority": 80,
                "evidence_count": 3,
                "last_hit_at": now_iso,
                "embedding": [0.94, 0.06, 0.0],
            },
        ]

        mock_pms = MagicMock()
        mock_pms.list_all_for_consolidation = AsyncMock(return_value=fake_rows)
        mock_pms.apply_consolidation_plan = AsyncMock(
            return_value={"updated": 1, "deleted": 2, "upserted": 0}
        )

        with (
            patch.object(worker, "_get_persona_service", return_value=mock_pms),
            patch.object(
                worker,
                "_call_llm_json",
                new_callable=AsyncMock,
                return_value=(
                    {
                        "action": "MERGE",
                        "reason": "Same real-device verification principle",
                        "merged_content": "客户端改动必须真机实测并留存终态证据，拒绝仅靠单测验收",
                        "persona": "debugging",
                    },
                    120,
                    60,
                ),
            ),
        ):
            dry_stats = await worker._phase_consolidate_personas(dry_run=True)
            assert dry_stats["total_before"] == 3
            assert dry_stats["ephemeral_dropped"] == 1
            assert dry_stats["clusters"] == 1
            assert dry_stats["merged"] == 1
            mock_pms.apply_consolidation_plan.assert_not_awaited()

            live_stats = await worker._phase_consolidate_personas(dry_run=False)
            assert live_stats["merged"] == 1
            mock_pms.apply_consolidation_plan.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_autodream_global_conflict_and_residual_reconciliation(self):
        """Step 2.5 reconciles conflicting rules conditionally and merges cross-persona residual duplicates."""
        from team_memory.daemon.integration.auto_dream import AutoDreamWorker

        cfg = MagicMock()
        cfg.persona_consolidate_enabled = True
        cfg.persona_merge_threshold = 0.72
        cfg.persona_counterbalance_cap = 5
        cfg.dream_llm_model = None
        worker = AutoDreamWorker(cfg, MagicMock())

        now_iso = datetime.now(timezone.utc).isoformat()
        ids = [str(uuid.uuid4()) for _ in range(6)]
        # Orthogonal unit embeddings so Step 2 clustering does not group them
        embs = [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
        contents = [
            ("general", 80, "方案设计鼓励激进探索与自主多轮自审，期间免打扰不中断提问，最终落地由用户集中拍板"),
            ("general", 68, "协作沟通中鼓励助手主动就疑问、优化力度与方向提问，以便先对齐预期再推进"),
            ("debugging", 95, "交付验收须坚持真实环境全链路实测，提供闭环实证材料，严禁臆测交付"),
            ("coding", 78, "代码修改或功能补全后，必须进行实际运行与测试验证，严禁未经验证即交付"),
            ("writing", 80, "技术文档追求精炼客观，避免AI味套话与过度抽象"),
            ("research", 85, "重大方案决策前须开展开源竞品调研与基准对比"),
        ]
        fake_rows = [
            {
                "id": ids[i],
                "tenant_id": "t1",
                "user_id": "admin",
                "content": contents[i][2],
                "scope": "global",
                "project": None,
                "profile_kind": "static",
                "persona": contents[i][0],
                "priority": contents[i][1],
                "evidence_count": 2 if i == 2 else 1,
                "last_hit_at": now_iso,
                "embedding": embs[i],
            }
            for i in range(6)
        ]

        mock_pms = MagicMock()
        mock_pms.list_all_for_consolidation = AsyncMock(return_value=fake_rows)
        mock_pms.apply_consolidation_plan = AsyncMock(
            return_value={"updated": 2, "deleted": 2, "upserted": 0}
        )

        # Pretend user already has >=3 watchouts so Step 3 is skipped cleanly
        fake_rows.extend(
            {
                "id": str(uuid.uuid4()),
                "tenant_id": "t1",
                "user_id": "admin",
                "content": f"watchout {k}",
                "scope": "global",
                "project": None,
                "profile_kind": "counterbalance",
                "persona": "coding",
                "priority": 78,
                "evidence_count": 1,
                "last_hit_at": now_iso,
                "embedding": None,
            }
            for k in range(3)
        )

        audit_reply = {
            "merges": [
                {
                    "kind": "conflict",
                    "primary_id": ids[0],
                    "secondary_ids": [ids[1]],
                    "merged_content": "需求边界模糊时先主动提问对齐预期；方案探索与自主自审阶段免打扰不中断，收口时集中拍板",
                    "persona": "general",
                    "reason": "Reconcile conflicting questioning preferences by phase",
                },
                {
                    "kind": "duplicate",
                    "primary_id": ids[2],
                    "secondary_ids": [ids[3]],
                    "merged_content": "代码改动与功能交付须坚持真实环境运行与全链路实测验证，严禁未经实证即交付",
                    "persona": "debugging",
                    "reason": "Cross-persona duplicate verification rule",
                },
                {
                    # Overlapping ID already consumed above -> must be ignored safely
                    "kind": "duplicate",
                    "primary_id": ids[4],
                    "secondary_ids": [ids[3]],
                    "merged_content": "should be ignored",
                    "persona": "writing",
                    "reason": "Invalid overlapping secondary_id",
                },
            ]
        }

        with (
            patch.object(worker, "_get_persona_service", return_value=mock_pms),
            patch.object(
                worker,
                "_call_llm_json",
                new_callable=AsyncMock,
                return_value=(audit_reply, 300, 120),
            ),
        ):
            stats = await worker._phase_consolidate_personas(dry_run=False)
            assert stats["conflicts_reconciled"] == 1
            assert stats["residual_merged"] == 1
            assert stats["merged"] == 2
            mock_pms.apply_consolidation_plan.assert_awaited_once()
            call_kwargs = mock_pms.apply_consolidation_plan.call_args.kwargs
            assert set(call_kwargs["delete_ids"]) == {ids[1], ids[3]}
            assert len(call_kwargs["updates"]) == 2
            by_id = {u["id"]: u for u in call_kwargs["updates"]}
            assert by_id[ids[0]]["evidence_count"] == 2
            assert by_id[ids[2]]["evidence_count"] == 3
