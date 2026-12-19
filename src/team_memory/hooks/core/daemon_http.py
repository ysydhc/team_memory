"""Daemon HTTP client — 统一 DAEMON_URL 解析 + sync httpx POST。

消除 12 处 DAEMON_URL 硬编码。
"""

import os

import httpx

DAEMON_URL = os.environ.get("TM_DAEMON_URL", "http://127.0.0.1:3901")
_INTERACTIVE_HOOKS = frozenset({"before_prompt", "session_start"})


def _default_hook_timeout(hook_name: str) -> float:
    """Return fast bounded timeout for interactive user-blocking hooks."""
    if hook_name in _INTERACTIVE_HOOKS:
        return float(os.environ.get("TM_HOOK_INTERACTIVE_TIMEOUT", "2.2"))
    return float(os.environ.get("TM_HOOK_ASYNC_TIMEOUT", "10.0"))


def post_hook(hook_name: str, payload: dict, timeout: float | None = None) -> httpx.Response:
    """POST to daemon hook endpoint. 向 daemon hook 端点发送 POST 请求。

    Args:
        hook_name: Hook endpoint name (e.g. "session_start", "before_prompt").
        payload: JSON payload to send.
        timeout: Request timeout in seconds (defaults to 2.2s for interactive hooks, 10.0s otherwise).

    Returns:
        httpx.Response object.
    """
    eff_timeout = _default_hook_timeout(hook_name) if timeout is None else timeout
    return httpx.post(f"{DAEMON_URL}/hooks/{hook_name}", json=payload, timeout=eff_timeout)


async def async_post_hook(hook_name: str, payload: dict, timeout: float = 10.0) -> dict:
    """Async POST to a daemon endpoint. 异步向 daemon 端点发送 POST 请求。

    Uses a path of /hooks/<hook_name> for hook endpoints, and supports
    arbitrary non-hook paths via leading-slash convention:
    if hook_name starts with '/', it is used as-is.

    Args:
        hook_name: Hook name (e.g. "session_timeout_check") or absolute
            path starting with '/' (e.g. "/wiki/index").
        payload: JSON payload to send.
        timeout: Request timeout in seconds.

    Returns:
        Parsed JSON response dict, or {} on error.
    """
    path = hook_name if hook_name.startswith("/") else f"/hooks/{hook_name}"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{DAEMON_URL}{path}", json=payload)
            return resp.json() if resp.content else {}
    except Exception:
        return {}


def post_hook_fire_and_forget(hook_name: str, payload: dict, timeout: float = 10.0) -> None:
    """POST to daemon hook endpoint, swallowing connection errors. 发送 POST 请求，忽略连接错误。

    Used for best-effort notifications (e.g. after_response, mcp_callback).
    """
    try:
        httpx.post(f"{DAEMON_URL}/hooks/{hook_name}", json=payload, timeout=timeout)
    except httpx.ConnectError:
        pass
    except Exception:
        pass
