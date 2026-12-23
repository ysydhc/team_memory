"""Search result and embedding caching with pluggable backends.

Supports two backends:
  - "memory": In-process LRU cache (default). Zero dependencies. Lost on restart.
  - "redis": Redis-backed cache. Survives restarts, shared across instances.

Both backends expose the same CacheBackend interface, so SearchCache
doesn't need to know which one it's using.

Cache is invalidated when experiences are created/updated/deleted
(via the EventBus, see D5).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict
from datetime import date, datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

if TYPE_CHECKING:
    from team_memory.embedding.base import EmbeddingProvider

from team_memory import io_logger
from team_memory.storage.tenant_context import get_current_tenant_id

logger = logging.getLogger("team_memory.cache")

# Rate-limited Redis warning to avoid log storms
_last_redis_warning: float = 0.0
_REDIS_WARNING_INTERVAL = 300  # seconds


def _redis_json_default(obj: object) -> str:
    """JSON encoder hook for Redis cache values (nested experience rows may include these)."""
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    if isinstance(obj, UUID):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _warn_redis_once(msg: str, *args: object) -> None:
    """Log a Redis warning at most once per _REDIS_WARNING_INTERVAL seconds."""
    global _last_redis_warning
    now = time.monotonic()
    if now - _last_redis_warning >= _REDIS_WARNING_INTERVAL:
        logger.warning(msg, *args)
        _last_redis_warning = now


# ============================================================
# Abstract Cache Backend
# ============================================================


class CacheBackend(ABC):
    """Abstract cache backend interface.

    All implementations must provide async get/put/clear/size operations.
    """

    @abstractmethod
    async def get(self, key: str) -> Any | None:
        """Get a value by key. Returns None if missing or expired."""
        ...

    @abstractmethod
    async def put(self, key: str, value: Any, ttl: int | None = None) -> None:
        """Store a value with optional TTL override."""
        ...

    @abstractmethod
    async def clear(self) -> None:
        """Clear all cached entries."""
        ...

    @abstractmethod
    async def size(self) -> int:
        """Return current number of cached entries."""
        ...


# ============================================================
# Memory Backend (default)
# ============================================================


class MemoryCacheBackend(CacheBackend):
    """In-process LRU cache with TTL expiration.

    Items are evicted when:
    - The cache exceeds max_size (least recently used item is evicted).
    - An item's TTL has expired (checked on access).
    """

    def __init__(self, max_size: int = 100, ttl_seconds: int = 300):
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()

    async def get(self, key: str) -> Any | None:
        if key not in self._cache:
            return None

        timestamp, value = self._cache[key]
        if time.monotonic() - timestamp > self._ttl:
            del self._cache[key]
            return None

        self._cache.move_to_end(key)
        return value

    async def put(self, key: str, value: Any, ttl: int | None = None) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = (time.monotonic(), value)

        while len(self._cache) > self._max_size:
            self._cache.popitem(last=False)

    async def clear(self) -> None:
        self._cache.clear()

    async def size(self) -> int:
        return len(self._cache)


# ============================================================
# Redis Backend (optional)
# ============================================================


class RedisCacheBackend(CacheBackend):
    """Redis-backed cache using redis.asyncio with automatic in-memory fallback.

    Stores values as JSON-serialized strings with Redis native TTL.
    When Redis is unreachable or errors out, transparently degrades to an
    in-process MemoryCacheBackend with a reconnect cooldown so startup and
    requests are never blocked.
    """

    def __init__(
        self,
        redis_url: str,
        ttl_seconds: int = 300,
        prefix: str = "td:",
        *,
        max_size: int = 100,
        connect_timeout: float = 1.0,
        retry_cooldown_seconds: float = 30.0,
    ):
        self._redis_url = redis_url
        self._ttl = ttl_seconds
        self._prefix = prefix
        self._connect_timeout = connect_timeout
        self._retry_cooldown = retry_cooldown_seconds
        self._redis = None
        self._unavailable_until: float = 0.0
        self._fallback = MemoryCacheBackend(max_size=max_size, ttl_seconds=ttl_seconds)

    @property
    def is_degraded(self) -> bool:
        """True when currently serving from the in-memory fallback backend."""
        return self._redis is None and time.monotonic() < self._unavailable_until

    def _mark_unavailable(self, reason: str) -> None:
        self._redis = None
        self._unavailable_until = time.monotonic() + self._retry_cooldown
        _warn_redis_once(
            "Redis unavailable (%s) at %s — degraded to in-memory cache for %.0fs",
            reason,
            self._redis_url,
            self._retry_cooldown,
        )

    async def _get_client(self):
        """Lazy-initialize Redis connection with fast failure and reconnect backoff."""
        if self._redis is not None:
            return self._redis
        if time.monotonic() < self._unavailable_until:
            return None
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=self._connect_timeout,
                socket_timeout=self._connect_timeout,
            )
            await client.ping()
            self._redis = client
            self._unavailable_until = 0.0
            logger.info("Redis cache connected: %s", self._redis_url)
        except Exception as exc:
            self._mark_unavailable(type(exc).__name__)
        return self._redis

    def _key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    async def get(self, key: str) -> Any | None:
        client = await self._get_client()
        if client is None:
            return await self._fallback.get(key)
        try:
            raw = await client.get(self._key(key))
            if raw is None:
                return None
            return json.loads(raw)
        except Exception as exc:
            self._mark_unavailable(f"GET:{type(exc).__name__}")
            return await self._fallback.get(key)

    async def put(self, key: str, value: Any, ttl: int | None = None) -> None:
        client = await self._get_client()
        if client is None:
            await self._fallback.put(key, value, ttl=ttl)
            return
        try:
            serialized = json.dumps(value, default=_redis_json_default)
            await client.setex(self._key(key), ttl or self._ttl, serialized)
        except Exception as exc:
            self._mark_unavailable(f"SET:{type(exc).__name__}")
            await self._fallback.put(key, value, ttl=ttl)

    async def clear(self) -> None:
        await self._fallback.clear()
        client = await self._get_client()
        if client is None:
            return
        try:
            # Delete all keys with our prefix
            cursor = 0
            while True:
                cursor, keys = await client.scan(cursor=cursor, match=f"{self._prefix}*", count=100)
                if keys:
                    await client.delete(*keys)
                if cursor == 0:
                    break
            logger.info("Redis cache cleared (prefix=%s)", self._prefix)
        except Exception as exc:
            self._mark_unavailable(f"CLEAR:{type(exc).__name__}")

    async def size(self) -> int:
        client = await self._get_client()
        if client is None:
            return await self._fallback.size()
        try:
            cursor = 0
            count = 0
            while True:
                cursor, keys = await client.scan(cursor=cursor, match=f"{self._prefix}*", count=100)
                count += len(keys)
                if cursor == 0:
                    break
            return count
        except Exception:
            return await self._fallback.size()


# ============================================================
# Backend Factory
# ============================================================


def create_cache_backend(
    backend: str = "memory",
    redis_url: str = "redis://localhost:6379/0",
    max_size: int = 100,
    ttl_seconds: int = 300,
) -> CacheBackend:
    """Create a cache backend based on configuration.

    Args:
        backend: "memory" or "redis".
        redis_url: Redis connection URL (only used when backend="redis").
        max_size: Maximum entries for memory backend (and Redis fallback).
        ttl_seconds: TTL for cached entries.

    Returns:
        A CacheBackend instance.
    """
    if backend == "redis":
        logger.info("Using Redis cache backend (with memory fallback): %s", redis_url)
        return RedisCacheBackend(
            redis_url=redis_url,
            ttl_seconds=ttl_seconds,
            max_size=max_size,
        )
    else:
        logger.info("Using in-memory cache backend (max_size=%d, ttl=%ds)", max_size, ttl_seconds)
        return MemoryCacheBackend(max_size=max_size, ttl_seconds=ttl_seconds)


# ============================================================
# SearchCache (high-level, uses CacheBackend)
# ============================================================


class SearchCache:
    """Combined cache for embeddings and search results.

    Uses a pluggable CacheBackend for storage. Provides high-level
    methods for caching search results and embeddings.
    """

    def __init__(
        self,
        max_size: int = 100,
        ttl_seconds: int = 300,
        embedding_cache_size: int = 200,
        enabled: bool = True,
        backend: str = "memory",
        redis_url: str = "redis://localhost:6379/0",
    ):
        self.enabled = enabled
        self._backend = backend
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._result_cache = create_cache_backend(
            backend=backend,
            redis_url=redis_url,
            max_size=max_size,
            ttl_seconds=ttl_seconds,
        )
        self._embedding_cache = create_cache_backend(
            backend=backend,
            redis_url=redis_url,
            max_size=embedding_cache_size,
            ttl_seconds=ttl_seconds * 2,
        )

    @staticmethod
    def _make_key(
        query: str,
        tags: list[str] | None = None,
        project: str | None = None,
        current_user: str | None = None,
        include_archives: bool = False,
        reranker_signature: str = "none",
    ) -> str:
        """Create a tenant-prefixed cache key from query, tags, project, and user."""
        from team_memory.utils.query_noise import normalize_ephemeral_paths_in_query

        tid = str(get_current_tenant_id())
        norm_query = normalize_ephemeral_paths_in_query(query or "").strip().lower()
        parts = [f"tenant:{tid}", norm_query]
        if tags:
            parts.extend(sorted(tags))
        if project:
            parts.append(f"project:{project.strip().lower()}")
        if current_user and str(current_user).strip().lower() != "anonymous":
            parts.append(f"user:{current_user.strip().lower()}")
        if include_archives:
            parts.append("archives:1")
        sig = (reranker_signature or "none").strip()
        if sig != "none":
            parts.append(f"rerank:{sig}")
        raw = "|".join(parts)
        digest = hashlib.md5(raw.encode()).hexdigest()
        return f"tenant:{tid}:res:{digest}"

    @staticmethod
    def _make_embedding_key(
        text: str,
        embedding_provider: "EmbeddingProvider | None" = None,
    ) -> str:
        """Create a tenant- and model/dimension-prefixed key for query embeddings."""
        from team_memory.utils.query_noise import normalize_ephemeral_paths_in_query

        tid = str(get_current_tenant_id())
        model_name = (
            getattr(embedding_provider, "model", None)
            or getattr(embedding_provider, "_model", None)
            or ""
        )
        dim = getattr(embedding_provider, "dimension", None)
        model_sig = f"{model_name}:{dim}" if (model_name or dim) else "default"
        model_hash = hashlib.md5(model_sig.encode()).hexdigest()[:8]
        norm_text = normalize_ephemeral_paths_in_query(text or "").strip().lower()
        digest = hashlib.md5(norm_text.encode()).hexdigest()
        return f"tenant:{tid}:emb:{model_hash}:{digest}"

    async def get(
        self,
        query: str,
        tags: list[str] | None = None,
        project: str | None = None,
        current_user: str | None = None,
        include_archives: bool = False,
        reranker_signature: str = "none",
    ) -> Any | None:
        """Get cached search results."""
        if not self.enabled:
            return None
        key = self._make_key(query, tags, project, current_user, include_archives, reranker_signature)
        result = await self._result_cache.get(key)
        query_preview = (query or "")[:50]
        if result is not None:
            io_logger.log_internal("cache_check", {"hit": True, "query_preview": query_preview})
            logger.debug("Search cache hit for: %s", query_preview)
        else:
            io_logger.log_internal("cache_check", {"hit": False, "query_preview": query_preview})
            logger.debug("Search cache miss for: %s", query_preview)
        return result

    async def put(
        self,
        query: str,
        tags: list[str] | None,
        value: Any,
        project: str | None = None,
        current_user: str | None = None,
        include_archives: bool = False,
        reranker_signature: str = "none",
    ) -> None:
        """Cache search results."""
        if not self.enabled:
            return
        key = self._make_key(query, tags, project, current_user, include_archives, reranker_signature)
        await self._result_cache.put(key, value)

    async def get_or_compute_embedding(
        self,
        text: str,
        embedding_provider: "EmbeddingProvider",
        *,
        timeout_seconds: float | None = None,
    ) -> list[float]:
        """Get embedding from cache or compute it.

        Uses per-key locking to prevent cache stampede: when multiple
        concurrent callers request the same embedding, only the first
        caller computes it; the rest wait and reuse the cached result.

        Args:
            text: Text to encode.
            embedding_provider: Provider to use if cache misses.
            timeout_seconds: Optional hard timeout for the provider call.

        Returns:
            The embedding vector.
        """
        key = self._make_embedding_key(text, embedding_provider)
        text_preview = (text or "")[:50]

        # Fast path: cache hit (no lock needed)
        if self.enabled:
            cached = await self._embedding_cache.get(key)
            if cached is not None:
                io_logger.log_internal("embedding", {"hit": True, "text_preview": text_preview})
                logger.debug("Embedding cache hit for: %s", text_preview)
                return cached
            logger.debug("Embedding cache miss for: %s", text_preview)

        # Slow path: acquire per-key lock to prevent stampede
        try:
            async with self._locks[key]:
                # Double-check after acquiring lock
                if self.enabled:
                    cached = await self._embedding_cache.get(key)
                    if cached is not None:
                        io_logger.log_internal("embedding", {"hit": True, "text_preview": text_preview})
                        logger.debug("Embedding cache hit (after lock) for: %s", text_preview)
                        return cached

                # Compute embedding with optional hard timeout
                t0 = time.monotonic()
                coro = embedding_provider.encode_single(text)
                if timeout_seconds is not None and timeout_seconds > 0:
                    embedding = await asyncio.wait_for(coro, timeout=timeout_seconds)
                else:
                    embedding = await coro
                duration_ms = int((time.monotonic() - t0) * 1000)

                if self.enabled:
                    await self._embedding_cache.put(key, embedding)

                io_logger.log_internal(
                    "embedding",
                    {"hit": False, "text_preview": text_preview, "duration_ms": duration_ms},
                    duration_ms=float(duration_ms),
                )

                return embedding
        finally:
            # Clean up lock to prevent memory leak (even on timeout/exception)
            lock = self._locks.get(key)
            if lock is not None and not lock.locked():
                self._locks.pop(key, None)

    async def clear(self) -> None:
        """Clear all caches. Call after data mutations."""
        await self._result_cache.clear()
        await self._embedding_cache.clear()
        logger.info("Search cache cleared")

    @property
    async def stats(self) -> dict:
        """Return cache statistics."""
        result_size = await self._result_cache.size()
        embedding_size = await self._embedding_cache.size()
        return {
            "enabled": self.enabled,
            "backend": self._backend,
            "result_cache_size": result_size,
            "embedding_cache_size": embedding_size,
        }
