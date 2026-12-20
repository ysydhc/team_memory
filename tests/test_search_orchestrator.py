"""Tests for SearchOrchestrator.

Validates that search delegates to the pipeline and that cache invalidation works.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from team_memory.services.search.search_orchestrator import SearchOrchestrator


class TestSearchOrchestratorSearch:
    """Test SearchOrchestrator.search delegation."""

    @pytest.mark.asyncio
    async def test_delegates_to_pipeline(self):
        """When pipeline is configured, search delegates to it."""
        mock_pipeline = MagicMock()
        mock_pipeline_result = MagicMock()
        mock_pipeline_result.results = [
            {"id": "abc", "title": "Result 1", "score": 0.9},
        ]
        mock_pipeline_result.search_type = "hybrid"
        mock_pipeline.search = AsyncMock(return_value=mock_pipeline_result)

        mock_embedding = MagicMock()
        orchestrator = SearchOrchestrator(
            search_pipeline=mock_pipeline,
            embedding_provider=mock_embedding,
            db_url="sqlite://",
        )

        mock_session = AsyncMock()
        mock_repo = MagicMock()
        mock_repo.increment_recall_count = AsyncMock()

        with (
            patch(
                "team_memory.storage.database.get_session",
            ) as mock_gs,
            patch(
                "team_memory.services.search.search_orchestrator.ExperienceRepository",
                return_value=mock_repo,
            ),
        ):
            mock_gs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_gs.return_value.__aexit__ = AsyncMock(return_value=False)

            o = await orchestrator.search(
                query="test query",
                max_results=5,
                user_name="tester",
            )

        assert len(o.results) == 1
        assert o.results[0]["title"] == "Result 1"
        mock_pipeline.search.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_batches_recall_count_updates_into_single_sql(self):
        """Multiple recalled experiences execute 1 atomic batch UPDATE instead of N serial UPDATEs."""
        import uuid
        from contextlib import asynccontextmanager

        from sqlalchemy import event, text
        from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        update_stmts: list[str] = []

        @event.listens_for(engine.sync_engine, "before_cursor_execute")
        def _count_updates(conn, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith("UPDATE"):
                update_stmts.append(statement)

        ids = [uuid.uuid4() for _ in range(5)]
        try:
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        "CREATE TABLE experiences ("
                        "id CHAR(32) PRIMARY KEY, recall_count INTEGER, updated_at TIMESTAMP)"
                    )
                )
                for idx, eid in enumerate(ids):
                    await conn.execute(
                        text("INSERT INTO experiences (id, recall_count) VALUES (:id, :rc)"),
                        {"id": eid.hex, "rc": None if idx == 0 else idx},
                    )

            factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

            @asynccontextmanager
            async def _fake_get_session(_url: str):
                async with factory() as sess:
                    yield sess
                    await sess.commit()

            mock_pipeline = MagicMock()
            mock_pipeline_result = MagicMock()
            # Include duplicate group_id/id across hits to verify deduplication
            mock_pipeline_result.results = [
                *[
                    {"id": str(eid), "title": f"Hit {i}", "score": 0.9 - i * 0.05, "status": "published"}
                    for i, eid in enumerate(ids)
                ],
                {"group_id": str(ids[0]), "id": str(uuid.uuid4()), "title": "Grouped Hit", "score": 0.5, "status": "published"},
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
                db_url="sqlite+aiosqlite://",
            )
            with patch("team_memory.storage.database.get_session", _fake_get_session):
                out = await orchestrator.search(query="batch recall count", max_results=6)

            assert len(out.results) == 6
            assert len(update_stmts) == 1

            async with engine.connect() as conn:
                counts = dict((await conn.execute(text("SELECT id, recall_count FROM experiences"))).all())
            for idx, eid in enumerate(ids):
                expected = 1 if idx == 0 else idx + 1
                assert counts[eid.hex] == expected
        finally:
            await engine.dispose()

    @pytest.mark.asyncio
    async def test_legacy_fallback_when_no_pipeline(self):
        """When no pipeline is configured, falls back to legacy search."""
        mock_embedding = MagicMock()
        mock_embedding.encode_single = AsyncMock(return_value=[0.1, 0.2, 0.3])

        orchestrator = SearchOrchestrator(
            search_pipeline=None,
            embedding_provider=mock_embedding,
            db_url="sqlite://",
        )

        mock_session = AsyncMock()
        mock_repo = MagicMock()
        mock_repo.search_by_vector = AsyncMock(return_value=[{"id": "xyz", "title": "Legacy result"}])

        with (
            patch(
                "team_memory.storage.database.get_session",
            ) as mock_gs,
            patch(
                "team_memory.services.search.search_orchestrator.ExperienceRepository",
                return_value=mock_repo,
            ),
        ):
            mock_gs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_gs.return_value.__aexit__ = AsyncMock(return_value=False)

            o = await orchestrator.search(
                query="test",
                max_results=3,
            )

        assert len(o.results) == 1
        assert o.results[0]["title"] == "Legacy result"
        assert o.reranked is False
        mock_embedding.encode_single.assert_awaited_once()
        mock_repo.search_by_vector.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_legacy_fallback_to_fts_on_vector_error(self):
        """When vector search fails, falls back to FTS."""
        mock_embedding = MagicMock()
        mock_embedding.encode_single = AsyncMock(side_effect=RuntimeError("embedding down"))

        orchestrator = SearchOrchestrator(
            search_pipeline=None,
            embedding_provider=mock_embedding,
            db_url="sqlite://",
        )

        mock_session = AsyncMock()
        mock_repo = MagicMock()
        mock_repo.search_by_fts = AsyncMock(return_value=[{"id": "fts1", "title": "FTS result"}])

        with (
            patch(
                "team_memory.storage.database.get_session",
            ) as mock_gs,
            patch(
                "team_memory.services.search.search_orchestrator.ExperienceRepository",
                return_value=mock_repo,
            ),
        ):
            mock_gs.return_value.__aenter__ = AsyncMock(return_value=mock_session)
            mock_gs.return_value.__aexit__ = AsyncMock(return_value=False)

            o = await orchestrator.search(query="fallback test")

        assert len(o.results) == 1
        assert o.results[0]["title"] == "FTS result"
        mock_repo.search_by_fts.assert_awaited_once()


class TestSearchOrchestratorInvalidateCache:
    """Test SearchOrchestrator.invalidate_cache."""

    @pytest.mark.asyncio
    async def test_invalidate_cache_delegates_to_pipeline(self):
        """invalidate_cache calls pipeline.invalidate_cache when pipeline exists."""
        mock_pipeline = MagicMock()
        mock_pipeline.invalidate_cache = AsyncMock()

        orchestrator = SearchOrchestrator(
            search_pipeline=mock_pipeline,
            embedding_provider=MagicMock(),
            db_url="sqlite://",
        )

        await orchestrator.invalidate_cache()
        mock_pipeline.invalidate_cache.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_invalidate_cache_noop_without_pipeline(self):
        """invalidate_cache is a no-op when no pipeline is configured."""
        orchestrator = SearchOrchestrator(
            search_pipeline=None,
            embedding_provider=MagicMock(),
            db_url="sqlite://",
        )

        # Should not raise
        await orchestrator.invalidate_cache()


class TestSiblingProjectFallback:
    """Verify cross-platform sibling fallback resolution and sparse primary FTS/vector backfill."""

    def test_resolve_fallback_projects_auto_mobile_siblings(self):
        from team_memory.config.search import SearchConfig
        from team_memory.services.search.search_orchestrator import resolve_fallback_projects

        cfg = SearchConfig(sibling_projects={"ad_exchange": ["bid_engine", "sdk_proto"]})
        assert resolve_fallback_projects("mobile-sdk-ios", source="mcp", search_config=cfg) == [
            "mobile_sdk_android",
            "*",
        ]
        assert resolve_fallback_projects("mobile_sdk_android", source="hook", search_config=cfg) == [
            "mobile_sdk_ios",
            "*",
        ]
        assert resolve_fallback_projects("ad-exchange", source="mcp", search_config=cfg) == [
            "bid_engine",
            "sdk_proto",
            "*",
        ]
        assert resolve_fallback_projects("mobile-sdk-ios", source="web", search_config=cfg) is None
        assert resolve_fallback_projects("*", source="mcp", search_config=cfg) is None

    @pytest.mark.asyncio
    async def test_fts_backfills_from_sibling_when_primary_has_partial_hits(self):
        """Even when mobile_sdk_ios has 1 hit (< max_results=5), sibling mobile_sdk_android hits backfill."""
        from team_memory.config.search import CacheConfig, RetrievalConfig, SearchConfig
        from team_memory.services.search.search_pipeline import SearchPipeline, SearchRequest

        pipeline = SearchPipeline(
            embedding_provider=MagicMock(),
            search_config=SearchConfig(mode="fts", adaptive_filter=False),
            retrieval_config=RetrievalConfig(),
            cache_config=CacheConfig(enabled=False),
            db_url="",
        )

        async def _fake_fts(*, project=None, **_kwargs):
            if project == "mobile_sdk_ios":
                return [{"id": "ios-1", "title": "iOS 猜你喜欢移植", "project": "mobile_sdk_ios", "fts_rank": 1.4}]
            if project == "mobile_sdk_android":
                return [
                    {"id": "and-1", "title": "Android 猜你喜欢 6件套", "project": "mobile_sdk_android", "fts_rank": 1.8},
                    {"id": "and-2", "title": "Android 猜你喜欢 CTR 修复", "project": "mobile_sdk_android", "fts_rank": 1.8},
                    {"id": "and-3", "title": "Android 猜你喜欢安全回滚", "project": "mobile_sdk_android", "fts_rank": 1.6},
                    {"id": "and-4", "title": "Android 猜你喜欢 UI 优化", "project": "mobile_sdk_android", "fts_rank": 1.4},
                ]
            return [{"id": "other-1", "title": "Noise", "project": "other", "fts_rank": 9.9}]

        mock_repo = MagicMock()
        mock_repo.search_by_fts = AsyncMock(side_effect=_fake_fts)

        req = SearchRequest(
            query="猜你喜欢",
            project="mobile_sdk_ios",
            max_results=5,
            fallback_projects=["mobile_sdk_android", "*"],
        )
        items = await pipeline._fts_search(mock_repo, "猜你喜欢", 10, req)
        returned_ids = [it.data["id"] for it in items]
        assert "ios-1" in returned_ids
        assert {"and-1", "and-2", "and-3", "and-4"}.issubset(set(returned_ids))
        # Sibling filled 5 >= max_results=5, so wildcard '*' should not be queried
        assert "other-1" not in returned_ids
        sibling_item = next(it for it in items if it.data["id"] == "and-1")
        assert sibling_item.data.get("cross_project") is True
        assert sibling_item.data.get("sibling_project") is True

