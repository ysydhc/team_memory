"""Tests for search result and embedding caching (D1 refactored)."""

import asyncio
import json
from dataclasses import asdict
from datetime import datetime, timezone
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from team_memory.services.search.cache import MemoryCacheBackend, RedisCacheBackend, SearchCache, create_cache_backend
from team_memory.services.search.search_pipeline import SearchPipelineResult, coerce_cached_search_pipeline_result

# ======================== MemoryCacheBackend ========================


class TestMemoryCacheBackend:
    @pytest.mark.asyncio
    async def test_basic_put_get(self):
        cache = MemoryCacheBackend(max_size=10, ttl_seconds=300)
        await cache.put("key1", "value1")
        assert await cache.get("key1") == "value1"

    @pytest.mark.asyncio
    async def test_missing_key_returns_none(self):
        cache = MemoryCacheBackend(max_size=10, ttl_seconds=300)
        assert await cache.get("nonexistent") is None

    @pytest.mark.asyncio
    async def test_max_size_eviction(self):
        cache = MemoryCacheBackend(max_size=3, ttl_seconds=300)
        await cache.put("a", 1)
        await cache.put("b", 2)
        await cache.put("c", 3)
        await cache.put("d", 4)  # Should evict "a"

        assert await cache.get("a") is None
        assert await cache.get("b") == 2
        assert await cache.get("d") == 4
        assert await cache.size() == 3

    @pytest.mark.asyncio
    async def test_lru_order(self):
        cache = MemoryCacheBackend(max_size=3, ttl_seconds=300)
        await cache.put("a", 1)
        await cache.put("b", 2)
        await cache.put("c", 3)

        # Access "a" to make it most recently used
        await cache.get("a")

        await cache.put("d", 4)  # Should evict "b" (least recently used)
        assert await cache.get("a") == 1
        assert await cache.get("b") is None
        assert await cache.get("d") == 4

    @pytest.mark.asyncio
    async def test_ttl_expiration(self):
        import time

        # Very short TTL
        cache = MemoryCacheBackend(max_size=10, ttl_seconds=0)
        await cache.put("key1", "value1")
        # Should be expired immediately (TTL=0)
        time.sleep(0.01)
        assert await cache.get("key1") is None

    @pytest.mark.asyncio
    async def test_clear(self):
        cache = MemoryCacheBackend(max_size=10, ttl_seconds=300)
        await cache.put("a", 1)
        await cache.put("b", 2)
        await cache.clear()
        assert await cache.size() == 0
        assert await cache.get("a") is None


# ======================== create_cache_backend ========================


class TestCacheFactory:
    def test_create_memory_backend(self):
        backend = create_cache_backend(backend="memory", max_size=50, ttl_seconds=60)
        assert isinstance(backend, MemoryCacheBackend)

    def test_create_redis_backend(self):
        # Should not raise even if Redis is unavailable (lazy connection)
        from team_memory.services.search.cache import RedisCacheBackend

        backend = create_cache_backend(
            backend="redis",
            redis_url="redis://localhost:9999/0",
        )
        assert isinstance(backend, RedisCacheBackend)

    def test_default_is_memory(self):
        backend = create_cache_backend()
        assert isinstance(backend, MemoryCacheBackend)


# ======================== Redis serialization / SearchPipelineResult ========================


class TestRedisSearchPipelineResultSerialization:
    @pytest.mark.asyncio
    async def test_redis_backend_roundtrip_asdict_via_json(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """SearchPipelineResult as dict survives JSON encode/decode used by RedisCacheBackend."""
        store: dict[str, str] = {}

        fake_client = AsyncMock()

        async def fake_setex(key: str, _ttl: int, val: str) -> None:
            store[key] = val

        fake_client.setex = AsyncMock(side_effect=fake_setex)
        fake_client.get = AsyncMock(side_effect=lambda k: store.get(k))

        async def fake_get_client(_self: RedisCacheBackend) -> AsyncMock:
            return fake_client

        monkeypatch.setattr(RedisCacheBackend, "_get_client", fake_get_client)

        backend = RedisCacheBackend(redis_url="redis://mock:6379/0", ttl_seconds=300, prefix="tst:")

        uid = uuid4()
        ts = datetime(2026, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
        original = SearchPipelineResult(
            results=[{"id": uid, "title": "hello", "created_at": ts}],
            total_candidates=3,
            search_type="hybrid",
            reranked=True,
            cached=False,
            duration_ms=10,
            stage_metrics={"embedding_ms": 5},
        )

        await backend.put("roundtrip-key", asdict(original))

        wired_key = backend._key("roundtrip-key")
        assert wired_key in store
        assert json.loads(store[wired_key])["total_candidates"] == 3

        loaded = await backend.get("roundtrip-key")
        assert isinstance(loaded, dict)
        restored = coerce_cached_search_pipeline_result(loaded)

        assert restored.total_candidates == original.total_candidates
        assert restored.search_type == original.search_type
        assert restored.reranked is original.reranked
        assert restored.duration_ms == original.duration_ms
        assert restored.stage_metrics == {"embedding_ms": 5}
        assert restored.results[0]["title"] == "hello"
        assert restored.results[0]["id"] == str(uid)
        assert restored.results[0]["created_at"] == ts.isoformat()

    @pytest.mark.asyncio
    async def test_memory_backend_keeps_search_pipeline_dataclass_reference(self) -> None:
        """Memory backend continues to store the live object (no JSON round-trip)."""
        backend = MemoryCacheBackend(max_size=10, ttl_seconds=300)
        obj = SearchPipelineResult(results=[{"title": "m"}])
        await backend.put("mem-key", obj)
        out = await backend.get("mem-key")
        assert out is obj

    @pytest.mark.asyncio
    async def test_redis_roundtrip_preserves_string_rank_intent_and_mixed_stage_values(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression for :9111 HTTP 500 on Redis cache hit when stage_counts['rank_intent'] == 'semantic_qa'."""
        store: dict[str, str] = {}
        fake_client = AsyncMock()
        fake_client.setex = AsyncMock(side_effect=lambda k, _ttl, v: store.__setitem__(k, v))
        fake_client.get = AsyncMock(side_effect=lambda k: store.get(k))
        monkeypatch.setattr(RedisCacheBackend, "_get_client", AsyncMock(return_value=fake_client))

        backend = RedisCacheBackend(redis_url="redis://mock:6379/0", ttl_seconds=300, prefix="tst:")
        original = SearchPipelineResult(
            results=[{"id": str(uuid4()), "title": "TM_REMOTE_MODE"}],
            total_candidates=4,
            search_type="hybrid",
            reranked=True,
            cached=False,
            duration_ms=42,
            stage_metrics={"embedding_ms": 12, "rerank_ms": "7", "ratio": 1.25},
            stage_counts={
                "vec_count": 3,
                "fts_count": 2,
                "rank_intent": "semantic_qa",
                "fused_count": "4",
                "rerank_smart_gate_skipped": False,
            },
        )

        await backend.put("semantic-qa-hit", asdict(original))
        loaded = await backend.get("semantic-qa-hit")
        assert isinstance(loaded, dict)

        restored = coerce_cached_search_pipeline_result(loaded)
        assert restored.stage_counts["rank_intent"] == "semantic_qa"
        assert restored.stage_counts["vec_count"] == 3
        assert restored.stage_counts["fused_count"] == 4
        assert restored.stage_counts["rerank_smart_gate_skipped"] is False
        assert restored.stage_metrics == {"embedding_ms": 12, "rerank_ms": 7, "ratio": 1.25}

    def test_coerce_memory_cache_hit_isolates_downstream_mutations(self) -> None:
        """Coercing an in-memory SearchPipelineResult clones containers so per-request mutations don't leak."""
        cached_obj = SearchPipelineResult(
            results=[{"id": "exp-1", "title": "Original"}],
            cached=False,
            duration_ms=85,
            stage_metrics={"total_ms": 85},
            stage_counts={"rank_intent": "exact_identifier", "vec_count": 1},
        )

        hit = coerce_cached_search_pipeline_result(cached_obj)
        hit.cached = True
        hit.duration_ms = 1
        hit.results[0]["title"] = "Mutated by progressive disclosure"
        hit.stage_counts["rank_intent"] = "semantic_qa"

        assert cached_obj.cached is False
        assert cached_obj.duration_ms == 85
        assert cached_obj.results[0]["title"] == "Original"
        assert cached_obj.stage_counts["rank_intent"] == "exact_identifier"

    @pytest.mark.asyncio
    async def test_pipeline_corrupted_cache_entry_falls_back_without_500(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If SearchCache returns an uncoercible legacy payload, SearchPipeline degrades to live search."""
        import team_memory.services.search.search_pipeline as sp_pkg
        from team_memory.config import CacheConfig, RetrievalConfig, SearchConfig
        from team_memory.services.search.search_pipeline import SearchPipeline, SearchRequest

        emb = AsyncMock()
        emb.encode_single = AsyncMock(return_value=[0.1, 0.2, 0.3])
        pipeline = SearchPipeline(
            embedding_provider=emb,
            search_config=SearchConfig(mode="fts", enable_graph=False),
            retrieval_config=RetrievalConfig(),
            cache_config=CacheConfig(enabled=True),
        )
        pipeline._cache.get = AsyncMock(return_value=["unexpected-corrupt-list"])
        pipeline._cache.put = AsyncMock()

        fake_repo = AsyncMock()
        fake_repo.search_by_fts = AsyncMock(
            return_value=[{"id": str(uuid4()), "title": "Fallback OK", "fts_rank": 0.8}]
        )
        fake_arch_repo = AsyncMock()
        fake_arch_repo.get_archive_ids_for_experiences = AsyncMock(return_value={})
        monkeypatch.setattr(sp_pkg, "ExperienceRepository", lambda _s: fake_repo)
        monkeypatch.setattr(sp_pkg, "ArchiveRepository", lambda _s: fake_arch_repo)

        res = await pipeline.search(AsyncMock(), SearchRequest(query="corrupt cache test", max_results=3))
        assert res.cached is False
        assert len(res.results) == 1
        assert res.results[0]["title"] == "Fallback OK"

    @pytest.mark.asyncio
    async def test_pipeline_second_call_redis_cache_hit_with_semantic_qa(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """2-call regression: Call 1 stores rank_intent='semantic_qa' in Redis, Call 2 hits cleanly."""
        import team_memory.services.search.search_pipeline as sp_pkg
        from team_memory.config import CacheConfig, RetrievalConfig, SearchConfig
        from team_memory.services.search.search_pipeline import SearchPipeline, SearchRequest

        store: dict[str, str] = {}
        fake_redis = AsyncMock()
        fake_redis.setex = AsyncMock(side_effect=lambda k, _ttl, v: store.__setitem__(k, v))
        fake_redis.get = AsyncMock(side_effect=lambda k: store.get(k))
        monkeypatch.setattr(RedisCacheBackend, "_get_client", AsyncMock(return_value=fake_redis))

        emb = AsyncMock()
        emb.encode_single = AsyncMock(return_value=[0.2, 0.3, 0.4])
        pipeline = SearchPipeline(
            embedding_provider=emb,
            search_config=SearchConfig(mode="hybrid", enable_graph=False, enable_topic=False),
            retrieval_config=RetrievalConfig(),
            cache_config=CacheConfig(enabled=True, backend="redis", redis_url="redis://mock:6379/0"),
        )

        exp_id = str(uuid4())
        fake_repo = AsyncMock()
        fake_repo.search_by_vector = AsyncMock(
            return_value=[{"id": exp_id, "title": "TM_REMOTE_MODE guide", "similarity": 0.91}]
        )
        fake_repo.search_by_fts = AsyncMock(return_value=[])
        fake_arch_repo = AsyncMock()
        fake_arch_repo.get_archive_ids_for_experiences = AsyncMock(return_value={})
        monkeypatch.setattr(sp_pkg, "ExperienceRepository", lambda _s: fake_repo)
        monkeypatch.setattr(sp_pkg, "ArchiveRepository", lambda _s: fake_arch_repo)

        req = SearchRequest(query="终端怎么解决粘贴无响应", max_results=2, intent_type="semantic_qa")
        first = await pipeline.search(AsyncMock(), req)
        assert first.cached is False
        assert first.stage_counts.get("rank_intent") == "semantic_qa"

        second = await pipeline.search(AsyncMock(), req)
        assert second.cached is True
        assert second.stage_counts.get("rank_intent") == "semantic_qa"
        assert second.results[0]["id"] == exp_id
        assert fake_repo.search_by_vector.call_count == 1


class TestSearchCache:
    @pytest.mark.asyncio
    async def test_disabled_cache_returns_none(self):
        cache = SearchCache(enabled=False)
        await cache.put("query", None, {"results": []})
        assert await cache.get("query") is None

    @pytest.mark.asyncio
    async def test_basic_result_caching(self):
        cache = SearchCache(enabled=True, ttl_seconds=300)
        data = {"results": [{"title": "test"}]}
        await cache.put("my query", None, data)
        assert await cache.get("my query") == data

    @pytest.mark.asyncio
    async def test_cache_with_tags(self):
        cache = SearchCache(enabled=True, ttl_seconds=300)
        data1 = {"results": [{"title": "no tags"}]}
        data2 = {"results": [{"title": "with tags"}]}

        await cache.put("query", None, data1)
        await cache.put("query", ["python"], data2)

        assert await cache.get("query", None) == data1
        assert await cache.get("query", ["python"]) == data2

    @pytest.mark.asyncio
    async def test_cache_key_normalization(self):
        cache = SearchCache(enabled=True, ttl_seconds=300)
        data = {"test": True}
        await cache.put("  Hello World  ", None, data)
        assert await cache.get("hello world") == data

    @pytest.mark.asyncio
    async def test_embedding_cache(self):
        cache = SearchCache(enabled=True, ttl_seconds=300, embedding_cache_size=10)

        mock_provider = AsyncMock()
        mock_provider.encode_single = AsyncMock(return_value=[0.1, 0.2, 0.3])

        # First call: should compute
        result1 = await cache.get_or_compute_embedding("test text", mock_provider)
        assert result1 == [0.1, 0.2, 0.3]
        assert mock_provider.encode_single.call_count == 1

        # Second call: should use cache
        result2 = await cache.get_or_compute_embedding("test text", mock_provider)
        assert result2 == [0.1, 0.2, 0.3]
        assert mock_provider.encode_single.call_count == 1  # Not called again

    @pytest.mark.asyncio
    async def test_embedding_cache_disabled(self):
        cache = SearchCache(enabled=False)

        mock_provider = AsyncMock()
        mock_provider.encode_single = AsyncMock(return_value=[0.1, 0.2])

        await cache.get_or_compute_embedding("test", mock_provider)
        await cache.get_or_compute_embedding("test", mock_provider)
        assert mock_provider.encode_single.call_count == 2  # Called twice

    @pytest.mark.asyncio
    async def test_clear(self):
        cache = SearchCache(enabled=True)
        await cache.put("q1", None, {"data": 1})
        await cache.clear()
        assert await cache.get("q1") is None

    @pytest.mark.asyncio
    async def test_stats(self):
        cache = SearchCache(enabled=True)
        await cache.put("q1", None, {"data": 1})
        stats = await cache.stats
        assert stats["enabled"] is True
        assert stats["result_cache_size"] == 1
        assert stats["backend"] == "memory"


# ======================== Cache Stampede Protection ========================


class TestCacheStampedeProtection:
    @pytest.mark.asyncio
    async def test_concurrent_same_key_computes_once(self):
        """Multiple concurrent get_or_compute_embedding calls for the same key
        should only invoke the embedding provider once (stampede prevention)."""
        cache = SearchCache(enabled=True, ttl_seconds=300, embedding_cache_size=10)

        call_count = 0
        compute_started = asyncio.Event()
        proceed = asyncio.Event()

        async def slow_encode(text: str) -> list[float]:
            nonlocal call_count
            call_count += 1
            compute_started.set()
            await proceed.wait()
            return [0.1, 0.2, 0.3]

        mock_provider = AsyncMock()
        mock_provider.encode_single = slow_encode

        async def requester() -> list[float]:
            return await cache.get_or_compute_embedding("same text", mock_provider)

        # Launch multiple concurrent requests
        tasks = [asyncio.create_task(requester()) for _ in range(5)]

        # Wait until at least one computation starts
        await asyncio.wait_for(compute_started.wait(), timeout=2.0)

        # Let the computation complete
        proceed.set()

        results = await asyncio.gather(*tasks)

        # All results should be identical
        for r in results:
            assert r == [0.1, 0.2, 0.3]

        # The provider should only have been called once
        assert call_count == 1

    @pytest.mark.asyncio
    async def test_different_keys_compute_independently(self):
        """Different cache keys should not block each other."""
        cache = SearchCache(enabled=True, ttl_seconds=300, embedding_cache_size=10)

        mock_provider = AsyncMock()
        mock_provider.encode_single = AsyncMock(side_effect=lambda t: [hash(t) % 100])

        r1 = await cache.get_or_compute_embedding("text a", mock_provider)
        r2 = await cache.get_or_compute_embedding("text b", mock_provider)

        assert mock_provider.encode_single.call_count == 2
        assert r1 != r2  # Different inputs, different outputs

    @pytest.mark.asyncio
    async def test_lock_cleaned_up_after_compute(self):
        """Per-key locks should be removed after computation to prevent memory leaks."""
        cache = SearchCache(enabled=True, ttl_seconds=300, embedding_cache_size=10)

        mock_provider = AsyncMock()
        mock_provider.encode_single = AsyncMock(return_value=[0.5])

        await cache.get_or_compute_embedding("cleanup test", mock_provider)

        # The lock for this key should have been cleaned up
        import hashlib

        key = hashlib.md5("cleanup test".encode()).hexdigest()
        assert key not in cache._locks

    @pytest.mark.asyncio
    async def test_lock_cleaned_up_on_cache_hit_after_lock(self):
        """Lock should be cleaned up even on cache hit after acquiring lock."""
        cache = SearchCache(enabled=True, ttl_seconds=300, embedding_cache_size=10)

        mock_provider = AsyncMock()
        mock_provider.encode_single = AsyncMock(return_value=[0.5])

        # Warm the cache
        await cache.get_or_compute_embedding("warm key", mock_provider)
        assert mock_provider.encode_single.call_count == 1

        # Second call hits cache on fast path, no lock needed
        result = await cache.get_or_compute_embedding("warm key", mock_provider)
        assert result == [0.5]
        assert mock_provider.encode_single.call_count == 1
