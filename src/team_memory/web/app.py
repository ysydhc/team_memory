"""FastAPI web application for TeamMemory management UI.

Provides a REST API and single-page web interface for browsing,
searching, creating, and managing team experiences.

Authentication is via API Key (same keys used for MCP access).
"""

from __future__ import annotations

import asyncio
import sys

if sys.platform != "win32":
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())

import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator

import httpx
import uvicorn
from fastapi import (
    FastAPI,
    Request,
)
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from team_memory import __version__
from team_memory.bootstrap import (
    AppContext,
    bootstrap,
    get_context,
    start_background_tasks,
    stop_background_tasks,
)
from team_memory.config import Settings, load_settings
from team_memory.services.memory.experience import ExperienceService
from team_memory.storage.database import get_session  # noqa: F401 -- used by route modules
from team_memory.web.auth_session import (  # noqa: F401 -- re-exported for backward compat
    _decode_session_token,
    _encode_api_key_cookie,
    _encode_session_token,
    _get_session_secret,
    _get_user_role_from_db,
    get_current_user,
)
from team_memory.web.schemas import (  # noqa: F401 — re-exported for backward compat
    AdminResetPasswordRequest,
    ApiKeyCreateRequest,
    ApiKeyUpdateRequest,
    ChangePasswordRequest,
    ExperienceCreate,
    ExperienceUpdate,
    FeedbackCreate,
    ForgotPasswordResetRequest,
    LoginRequest,
    LoginResponse,
    RegisterRequest,
    SearchRequest,
)

logger = logging.getLogger("team_memory.web")
request_logger = logging.getLogger("team_memory.web.request")

# ============================================================
# Global state -- backed by bootstrap.AppContext singleton
# ============================================================
_settings: Settings | None = None
_service: ExperienceService | None = None
_auth = None  # AuthProvider | None


def _init_from_context(ctx: AppContext) -> None:
    """Populate module-level aliases from AppContext."""
    global _settings, _service, _auth
    _settings = ctx.settings
    _service = ctx.service
    _auth = ctx.auth


def _get_db_url() -> str:
    if _settings is not None:
        env_url = (
            os.environ.get("TEAM_MEMORY_DATABASE__URL")
            or os.environ.get("TEAM_MEMORY_DB_URL")
        )
        return env_url or _settings.database.url
    return get_context().db_url


def _resolve_project(project: str | None) -> str:
    """Resolve project from request > env > config default.

    Rejects malformed project identifiers (e.g. '[') and safely falls back to
    configured default project so invalid slugs can never enter storage.
    """
    from team_memory.project_resolver import is_valid_project_name

    if project and project.strip():
        candidate = project.strip()
        if is_valid_project_name(candidate):
            return candidate
        logger.warning("Ignoring invalid project parameter %r; falling back to default", project)

    env_project = (os.environ.get("TEAM_MEMORY_PROJECT") or "").strip()
    if env_project and is_valid_project_name(env_project):
        return env_project
    try:
        settings = _settings or get_context().settings
        default_project = (settings.default_project or "").strip()
        if default_project and is_valid_project_name(default_project):
            return default_project
    except RuntimeError:
        pass
    return "default"


# ============================================================
# Lifespan
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    ctx = bootstrap()
    _init_from_context(ctx)

    # Register project aliases from .tm.toml / 注册项目别名
    try:
        from team_memory.project_resolver import infer_project_with_aliases, register_aliases

        info = infer_project_with_aliases()
        if info.get("name") and info.get("aliases"):
            register_aliases(info["name"], info["aliases"])
            logger.info("Registered aliases: %s → %s", info["aliases"], info["name"])
    except Exception as e:
        logger.warning("Failed to register project aliases: %s", e)

    # Preload per-tenant project_aliases from tenants.settings_json
    try:
        from sqlalchemy import select as _sa_select

        from team_memory.project_resolver import register_tenant_aliases
        from team_memory.storage.database import get_session as _get_db_session
        from team_memory.storage.models import Tenant as _TenantModel

        async with _get_db_session(ctx.db_url, bypass_rls=True) as _t_sess:
            _t_rows = (await _t_sess.execute(_sa_select(_TenantModel))).scalars().all()
            for _t in _t_rows:
                _t_aliases = (_t.settings_json or {}).get("project_aliases")
                if isinstance(_t_aliases, dict) and _t_aliases:
                    register_tenant_aliases(_t.id, _t_aliases)
    except Exception as e:
        logger.debug("Skipped preloading tenant project_aliases: %s", e)

    # Ensure default admin when db_api_key auth and no users exist
    if ctx.settings.auth.type == "db_api_key":
        password = os.environ.get("TEAM_MEMORY_ADMIN_PASSWORD") or ctx.settings.auth.default_admin_password or ""
        db_url = ctx.db_url
        if not password:
            from team_memory.auth.init_admin import is_api_keys_empty

            if await is_api_keys_empty(db_url):
                raise RuntimeError("首次启动需设置 TEAM_MEMORY_ADMIN_PASSWORD 以创建默认 admin，或手动在 DB 中创建用户")
        else:
            from team_memory.auth.init_admin import ensure_default_admin

            await ensure_default_admin(db_url, password)

    # Defer route registration to avoid circular import
    from fastapi import APIRouter

    from team_memory.web.routes import mount_all

    v1_router = APIRouter(prefix="/api/v1")
    mount_all(v1_router)
    app.include_router(v1_router)
    await start_background_tasks(ctx)

    # Start heartbeat
    import sys as _sys

    _scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    if _scripts_dir not in _sys.path:
        _sys.path.insert(0, _scripts_dir)
    from team_memory.monitoring.heartbeat import start_heartbeat

    app.state.heartbeat = start_heartbeat()
    if ctx.settings.embedding.provider == "openai":
        _schedule_embedding_health_refresh()

    logger.info("TeamMemory web server started")
    yield
    _cancel_embedding_health_refresh()
    # Stop heartbeat
    from team_memory.monitoring.heartbeat import stop_heartbeat

    stop_heartbeat(app.state.heartbeat)
    await stop_background_tasks(ctx)
    # Ensure DB connections are released even if stop_background_tasks changes
    from team_memory.storage.database import close_db

    await close_db()
    logger.info("TeamMemory web server stopped")


# ============================================================
# FastAPI App + MCP mount (single-process)
# ============================================================
from starlette.middleware import Middleware as StarletteMiddleware  # noqa: E402

from team_memory.server import mcp  # noqa: E402
from team_memory.web.mcp_auth_middleware import MCPAuthMiddleware  # noqa: E402

mcp_app = mcp.http_app(
    path="/mcp",
    middleware=[StarletteMiddleware(MCPAuthMiddleware)],
)

app = FastAPI(
    title="TeamMemory",
    description="Team Experience Database Management",
    version=__version__,
    lifespan=lifespan,
)
app.mount("/mcp", mcp_app)


# ============================================================
# Health Check & Readiness
# ============================================================


async def _check_database() -> dict:
    try:
        from sqlalchemy import text as sa_text

        db_url = _get_db_url()
        start = time.monotonic()
        async with get_session(db_url) as session:
            await session.execute(sa_text("SELECT 1"))
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        return {"status": "up", "latency_ms": latency_ms}
    except Exception as e:
        return {"status": "down", "error": str(e)}


_EMBEDDING_HEALTH_TTL_SECONDS = 300.0
_EMBEDDING_HEALTH_PROBE_TIMEOUT = 3.0
_EMBEDDING_HEALTH_WARMUP_WAIT = 0.8
_embedding_health_state: dict[str, object] = {
    "key": None,
    "result": None,
    "updated_at": 0.0,
    "task": None,
}


def _resolve_openai_embedding_target() -> tuple[str, str, str | None] | None:
    """Return (base_url, model, api_key) when openai embedding is configured."""
    if not (_settings and _settings.embedding.provider == "openai"):
        return None
    cfg = _settings.embedding.openai
    raw_base = getattr(cfg, "base_url", None)
    base_url = raw_base if isinstance(raw_base, str) and raw_base.strip() else "https://api.siliconflow.cn/v1"
    raw_model = getattr(cfg, "model", None)
    model = raw_model if isinstance(raw_model, str) and raw_model.strip() else "Qwen/Qwen3-Embedding-8B"
    raw_key = getattr(cfg, "resolved_api_key", None)
    api_key = raw_key if isinstance(raw_key, str) and raw_key else None
    return base_url.rstrip("/"), model, api_key


async def _probe_embedding_health_remote(base_url: str, model: str, api_key: str | None) -> dict:
    """Probe remote embedding endpoint with a short bounded timeout and update cache."""
    start = time.monotonic()
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {"model": model, "input": "ping", "encoding_format": "float"}
    try:
        async with httpx.AsyncClient(timeout=_EMBEDDING_HEALTH_PROBE_TIMEOUT) as client:
            resp = await client.post(f"{base_url}/embeddings", headers=headers, json=payload)
            resp.raise_for_status()
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        result: dict = {
            "status": "up",
            "provider": "openai",
            "latency_ms": latency_ms,
            "cached": True,
        }
    except Exception as e:
        latency_ms = round((time.monotonic() - start) * 1000, 1)
        result = {
            "status": "degraded",
            "provider": "openai",
            "latency_ms": latency_ms,
            "cached": True,
            "error": str(e)[:80],
        }
    _embedding_health_state["key"] = (base_url, model)
    _embedding_health_state["result"] = result
    _embedding_health_state["updated_at"] = time.monotonic()
    return result


def _schedule_embedding_health_refresh() -> asyncio.Task | None:
    """Start a background refresh of remote embedding health if none is in flight."""
    target = _resolve_openai_embedding_target()
    if target is None:
        return None
    existing = _embedding_health_state.get("task")
    if isinstance(existing, asyncio.Task) and not existing.done():
        return existing
    base_url, model, api_key = target
    task = asyncio.create_task(_probe_embedding_health_remote(base_url, model, api_key))
    _embedding_health_state["task"] = task
    return task


def _cancel_embedding_health_refresh() -> None:
    """Cancel any in-flight background embedding health refresh on shutdown."""
    existing = _embedding_health_state.get("task")
    if isinstance(existing, asyncio.Task) and not existing.done():
        existing.cancel()
    _embedding_health_state["task"] = None


async def _check_embedding_health() -> dict:
    """Check embedding provider health using async background cache to avoid blocking /health."""
    try:
        if _settings and _settings.embedding.provider:
            provider = _settings.embedding.provider
            if provider != "openai":
                return {"status": "up", "provider": provider, "note": "health check not implemented"}
            target = _resolve_openai_embedding_target()
            if target is None:
                return {"status": "down", "error": "no embedding provider configured"}
            cache_key = (target[0], target[1])
            cached = _embedding_health_state.get("result")
            updated_at = float(_embedding_health_state.get("updated_at") or 0.0)
            now = time.monotonic()
            if isinstance(cached, dict) and _embedding_health_state.get("key") == cache_key and updated_at > 0.0:
                age = max(0.0, now - updated_at)
                if age >= _EMBEDDING_HEALTH_TTL_SECONDS:
                    _schedule_embedding_health_refresh()
                    return {**cached, "stale": True, "age_s": round(age, 1)}
                return {**cached, "age_s": round(age, 1)}

            task = _schedule_embedding_health_refresh()
            if task is not None:
                try:
                    fresh = await asyncio.wait_for(asyncio.shield(task), timeout=_EMBEDDING_HEALTH_WARMUP_WAIT)
                    return {**fresh, "age_s": 0.0}
                except asyncio.TimeoutError:
                    return {
                        "status": "up",
                        "provider": provider,
                        "cached": False,
                        "note": "warming_up_async",
                    }
            return {"status": "up", "provider": provider, "cached": False}
        return {"status": "down", "error": "no embedding provider configured"}
    except Exception as e:
        return {"status": "degraded", "error": str(e)[:80]}


async def _check_embedding_provider() -> dict:
    """Check embedding provider availability — generic, provider-agnostic."""
    try:
        ctx = get_context()
        provider_name = ctx.settings.embedding.provider
        if not provider_name:
            return {"status": "down", "error": "no embedding.provider configured"}
        if provider_name == "openai":
            cfg = ctx.settings.embedding.openai
            return {"status": "up", "provider": provider_name, "model": cfg.model, "dimension": cfg.dimension}
        return {"status": "up", "provider": provider_name, "note": "configured"}
    except RuntimeError:
        return {"status": "down", "reason": "not bootstrapped"}
    except Exception as e:
        return {"status": "down", "error": str(e)[:80]}


async def _check_llm_provider() -> dict:
    """Check LLM provider connectivity."""
    try:
        ctx = get_context()
        settings = ctx.settings
        if settings.llm.provider == "ollama":
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{settings.llm.base_url}/api/tags")
                resp.raise_for_status()
                return {
                    "status": "up",
                    "provider": settings.llm.provider,
                    "model": settings.llm.model,
                }
        return {"status": "up", "provider": settings.llm.provider}
    except Exception as e:
        return {"status": "down", "error": str(e)[:100]}


async def _check_cache() -> dict:
    """Check cache backend availability, reporting Redis fallback degradation."""
    try:
        from team_memory.services.search.cache import RedisCacheBackend

        ctx = get_context()
        pipeline = ctx.search_orchestrator._search_pipeline if hasattr(ctx, "search_orchestrator") else None
        if pipeline and pipeline._cache:
            backend_name = ctx.settings.cache.backend
            for sub in (
                getattr(pipeline._cache, "_result_cache", None),
                getattr(pipeline._cache, "_embedding_cache", None),
            ):
                if isinstance(sub, RedisCacheBackend):
                    if not sub.is_degraded and sub._redis is None:
                        await sub._get_client()
                    if sub.is_degraded:
                        return {"status": "degraded", "backend": backend_name, "fallback": "memory"}
            return {"status": "up", "backend": backend_name}
        return {"status": "up", "backend": "none"}
    except Exception as e:
        return {"status": "down", "error": str(e)[:100]}


@app.get("/health")
async def health_check():
    """Health check endpoint -- no authentication required."""
    db_check, embed_health, embed_check, llm_check, cache_check = await asyncio.gather(
        _check_database(),
        _check_embedding_health(),
        _check_embedding_provider(),
        _check_llm_provider(),
        _check_cache(),
    )

    checks = {
        "database": db_check,
        "embedding_health": embed_health,
        "embedding_provider": embed_check,
        "llm_provider": llm_check,
        "cache": cache_check,
    }

    if db_check["status"] == "down":
        status = "unhealthy"
    elif checks.get("ollama", {}).get("status") == "down":
        # Ollama down = can't do anything, still degraded
        # Ollama 不可用 = 无法工作，仍报降级
        status = "degraded"
    # embedding_provider down is expected with keep_alive=0
    # (model unloaded, will reload on next actual call)
    # embedding_provider down 是正常的（keep_alive=0，模型已卸载，下次实际调用时会重载）
    else:
        status = "healthy"

    status_code = 200 if status != "unhealthy" else 503
    heartbeat = getattr(app.state, "heartbeat", None)
    content = {
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": app.version,
        "checks": checks,
    }
    if heartbeat:
        content["heartbeat"] = heartbeat.to_dict()
    return JSONResponse(status_code=status_code, content=content)


@app.get("/ready")
async def readiness_check():
    """Readiness probe -- returns 200 only when database is healthy."""
    db_check = await _check_database()
    if db_check["status"] == "down":
        return JSONResponse(
            status_code=503,
            content={"ready": False, "reason": "database unavailable"},
        )
    return {"ready": True}


# ============================================================
# Middleware
# ============================================================
from team_memory.web.middleware import api_version_compat  # noqa: E402

app.middleware("http")(api_version_compat)


@app.middleware("http")
async def tenant_context_cleanup(request: Request, call_next):
    """Ensure the per-request tenant ContextVar is always reset after handling."""
    from team_memory.storage.tenant_context import reset_current_tenant_id, set_current_tenant_id

    token = set_current_tenant_id(None)
    try:
        return await call_next(request)
    finally:
        reset_current_tenant_id(token)

# ---- Rate limiting (Redis sliding window per tenant/api_key with IP & memory fallback) ----
from team_memory.web.rate_limiter import (  # noqa: E402
    SlidingWindowRateLimiter,
    extract_rate_limit_key,
)

_rate_limiter: SlidingWindowRateLimiter | None = None


class _RateLimitStoreCompat:
    """Backward-compatible facade for tests calling ``_rate_limit_store.clear()``."""

    def clear(self) -> None:
        global _rate_limiter
        if _rate_limiter is not None:
            _rate_limiter.reset_memory()
        _rate_limiter = None


_rate_limit_store = _RateLimitStoreCompat()


def _get_rate_limiter() -> SlidingWindowRateLimiter:
    """Lazily initialize the shared Redis-backed sliding-window rate limiter."""
    global _rate_limiter
    if _rate_limiter is None:
        env_url = os.environ.get("TEAM_MEMORY_REDIS_URL") or os.environ.get("TEAM_MEMORY_CACHE__REDIS_URL")
        cache_cfg = getattr(_settings, "cache", None)
        cache_backend = getattr(cache_cfg, "backend", None)
        cfg_url = getattr(cache_cfg, "redis_url", None)
        if env_url:
            redis_url: str | None = env_url
        elif isinstance(cache_backend, str) and cache_backend == "redis":
            redis_url = cfg_url.strip() if isinstance(cfg_url, str) and cfg_url.strip() else "redis://localhost:6379/0"
        else:
            redis_url = None
        _rate_limiter = SlidingWindowRateLimiter(redis_url=redis_url)
    return _rate_limiter


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    """Enforce per-tenant / per-API-key sliding-window rate limit (IP fallback)."""
    if request.url.path in ("/health", "/ready"):
        return await call_next(request)

    limit = getattr(getattr(_settings, "web", None), "rate_limit_per_minute", None) or 200
    scope_key = extract_rate_limit_key(request)
    decision = await _get_rate_limiter().check(scope_key, limit=int(limit), window=60.0)

    if not decision.allowed:
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded"},
            headers={
                "Retry-After": str(decision.retry_after),
                "X-RateLimit-Limit": str(decision.limit),
                "X-RateLimit-Remaining": "0",
            },
        )

    response = await call_next(request)
    response.headers.setdefault("X-RateLimit-Limit", str(decision.limit))
    response.headers.setdefault("X-RateLimit-Remaining", str(decision.remaining))
    return response


# ---- Request body size limit ----
@app.middleware("http")
async def limit_request_body(request: Request, call_next):
    """Return 413 when Content-Length exceeds the configured maximum."""
    content_length = request.headers.get("content-length")
    max_bytes = getattr(getattr(_settings, "web", None), "max_request_body_bytes", None) or 20_971_520
    if content_length and int(content_length) > int(max_bytes):
        return JSONResponse(
            status_code=413,
            content={"detail": f"Request body too large. Max {max_bytes} bytes."},
        )
    return await call_next(request)


@app.middleware("http")
async def request_log_middleware(request: Request, call_next):
    """Structured request log: path, method, status, duration_ms."""
    path = request.scope.get("path", "")
    if path in ("/health", "/ready"):
        return await call_next(request)
    start = time.monotonic()
    response = await call_next(request)
    duration_ms = int((time.monotonic() - start) * 1000)
    ip = request.client.host if request.client else None
    if not ip and request.headers.get("x-forwarded-for"):
        ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    user = getattr(request.state, "user", None)
    user_name = user.name if user and hasattr(user, "name") else None
    payload = {
        "event": "request",
        "path": path,
        "method": request.scope.get("method", "GET"),
        "status": response.status_code,
        "duration_ms": duration_ms,
        "ip": ip or "",
        "user": user_name or "",
    }
    request_logger.info("request", extra=payload)
    return response


@app.exception_handler(Exception)
async def _global_exception_handler(request: Request, exc: Exception):
    """Ensure unhandled exceptions return JSON for API clients."""
    err_id = f"web-{id(exc) & 0xFFFF:04x}"
    logger.exception(
        "Unhandled exception [%s] path=%s: %s",
        err_id,
        request.scope.get("path", "?") if hasattr(request, "scope") else "?",
        exc,
    )
    path = request.scope.get("path", "") if hasattr(request, "scope") else ""
    if path.startswith("/api/"):
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error. See server logs for diagnosis.",
                "ops_error_id": err_id,
                "message": str(exc),
            },
        )
    raise exc


# ============================================================
# Static / SPA (Web v2 + /legacy smooth rollout)
# ============================================================
STATIC_DIR = Path(__file__).parent / "static"
DIST_DIR = STATIC_DIR / "dist"

if (DIST_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def no_cache_static(request: Request, call_next):
    """Prevent browser caching of static JS/CSS during development."""
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


def _serve_spa_index() -> HTMLResponse:
    v2_index = DIST_DIR / "index.html"
    if v2_index.is_file():
        return HTMLResponse(content=v2_index.read_text(encoding="utf-8"))
    return HTMLResponse(
        content="<!DOCTYPE html><html><body>TeamMemory Web v2 bundle not built. Run: make web-build</body></html>",
        status_code=503,
    )


@app.get("/", response_class=HTMLResponse)
@app.get("/login", response_class=HTMLResponse)
@app.get("/overview", response_class=HTMLResponse)
@app.get("/memories", response_class=HTMLResponse)
@app.get("/access", response_class=HTMLResponse)
@app.get("/ops", response_class=HTMLResponse)
async def serve_spa():
    """Serve the Web v2 single-page application."""
    return _serve_spa_index()


# ============================================================
# Entry Point
# ============================================================
def main():
    """Run the web server."""
    settings = load_settings()
    host = os.environ.get("TEAM_MEMORY_WEB_HOST", settings.web.host)
    port = int(os.environ.get("TEAM_MEMORY_WEB_PORT", str(settings.web.port)))
    ssl_keyfile = os.environ.get("TEAM_MEMORY_WEB_SSL_KEYFILE") or settings.web.ssl_keyfile
    ssl_certfile = os.environ.get("TEAM_MEMORY_WEB_SSL_CERTFILE") or settings.web.ssl_certfile
    use_ssl = bool(ssl_keyfile and ssl_certfile)
    scheme = "https" if use_ssl else "http"
    logger.info("Starting team_memory web server at %s://%s:%d", scheme, host, port)
    run_kwargs = {
        "host": host,
        "port": port,
        "reload": False,
        "loop": "asyncio",
        "log_level": "info",
    }
    if use_ssl:
        run_kwargs["ssl_keyfile"] = ssl_keyfile
        run_kwargs["ssl_certfile"] = ssl_certfile
    uvicorn.run("team_memory.web.app:app", **run_kwargs)


if __name__ == "__main__":
    main()
