"""Tests for team_memory.remote_client — RemoteTMClient and mode detection."""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestRemoteTMClient:
    """RemoteTMClient routes op_* calls to /api/v1/mcp/* endpoints."""

    def _make_client(self, base_url: str = "http://tm:9111", api_key: str = "key-x"):
        from team_memory.remote_client import RemoteTMClient

        return RemoteTMClient(base_url=base_url, api_key=api_key)

    def _mock_response(self, data: dict):
        mock = MagicMock()
        mock.json.return_value = data
        mock.raise_for_status = MagicMock()
        return mock

    @pytest.mark.asyncio
    async def test_op_save(self):
        client = self._make_client()
        resp = self._mock_response({"message": "saved", "data": {"id": "e1"}})
        client._client = AsyncMock()
        client._client.post.return_value = resp
        result = await client.op_save("user", title="t", problem="p", solution="s")
        assert result["data"]["id"] == "e1"
        call = client._client.post.call_args
        assert "/mcp/save" in call[0][0]

    @pytest.mark.asyncio
    async def test_op_recall(self):
        client = self._make_client()
        resp = self._mock_response({"results": [{"id": "r1"}]})
        client._client = AsyncMock()
        client._client.post.return_value = resp
        result = await client.op_recall("user", query="test")
        assert result["results"][0]["id"] == "r1"
        call = client._client.post.call_args
        assert "/mcp/recall" in call[0][0]

    @pytest.mark.asyncio
    async def test_op_context(self):
        client = self._make_client()
        resp = self._mock_response({"context": "..."})
        client._client = AsyncMock()
        client._client.post.return_value = resp
        result = await client.op_context("user", task_description="deploy")
        assert "context" in result

    @pytest.mark.asyncio
    async def test_op_get_archive(self):
        client = self._make_client()
        resp = self._mock_response({"id": "a1", "title": "arch"})
        client._client = AsyncMock()
        client._client.get.return_value = resp
        result = await client.op_get_archive("user", archive_id="a1")
        assert result["id"] == "a1"

    @pytest.mark.asyncio
    async def test_op_feedback(self):
        client = self._make_client()
        resp = self._mock_response({"message": "rated"})
        client._client = AsyncMock()
        client._client.post.return_value = resp
        result = await client.op_feedback("user", experience_id="e1", rating=5)
        assert result["message"] == "rated"

    @pytest.mark.asyncio
    async def test_op_draft_save(self):
        client = self._make_client()
        resp = self._mock_response({"draft_id": "d1"})
        client._client = AsyncMock()
        client._client.post.return_value = resp
        result = await client.op_draft_save("user", title="draft", content="c")
        assert result["draft_id"] == "d1"

    @pytest.mark.asyncio
    async def test_op_draft_publish(self):
        client = self._make_client()
        resp = self._mock_response({"experience_id": "e2"})
        client._client = AsyncMock()
        client._client.post.return_value = resp
        result = await client.op_draft_publish("user", draft_id="d1")
        assert result["experience_id"] == "e2"

    @pytest.mark.asyncio
    async def test_op_submit_response(self):
        client = self._make_client()
        bid = str(uuid.uuid4())
        resp = self._mock_response({"status": "buffered", "buffer_id": bid})
        client._client = AsyncMock()
        client._client.post.return_value = resp
        result = await client.op_submit_response("user", query="q", response="ans")
        assert result["status"] == "buffered"
        assert result["buffer_id"] == bid
        call = client._client.post.call_args
        assert "/mcp/submit-response" in call[0][0]

    @pytest.mark.asyncio
    async def test_structured_error_dict_preserved_on_http_error(self):
        import httpx

        client = self._make_client()
        req = httpx.Request("GET", "http://tm:9111/api/v1/mcp/archive/bad")
        err_resp = httpx.Response(
            404,
            json={"error": True, "code": "not_found", "message": "Archive not found"},
            request=req,
        )
        client._client = AsyncMock()
        client._client.get.return_value = err_resp
        result = await client.op_get_archive("user", archive_id="bad")
        assert result == {"error": True, "code": "not_found", "message": "Archive not found"}

    @pytest.mark.asyncio
    async def test_non_mcp_http_error_still_raises(self):
        import httpx

        client = self._make_client()
        req = httpx.Request("POST", "http://tm:9111/api/v1/mcp/recall")
        unauth_resp = httpx.Response(401, json={"detail": "Invalid API key"}, request=req)
        client._client = AsyncMock()
        client._client.post.return_value = unauth_resp
        with pytest.raises(httpx.HTTPStatusError):
            await client.op_recall("user", query="test")

    def test_localhost_bypasses_env_proxy(self):
        local_client = self._make_client(base_url="http://127.0.0.1:9111")
        remote_client = self._make_client(base_url="http://tm.internal:9111")
        assert local_client._client._trust_env is False
        assert remote_client._client._trust_env is True


class TestSetupRemoteOps:
    """setup_remote_ops monkey-patches memory_operations for legacy remote mode."""

    _PATCHED_OPS = (
        "op_save",
        "op_recall",
        "op_context",
        "op_get_archive",
        "op_archive_upsert",
        "op_feedback",
        "op_draft_save",
        "op_draft_publish",
        "op_submit_response",
    )

    def test_patches_op_submit_response(self):
        from team_memory.remote_client import setup_remote_ops
        from team_memory.services.memory import memory_operations

        originals = {name: getattr(memory_operations, name) for name in self._PATCHED_OPS}
        try:
            client = setup_remote_ops("http://remote-example:9111", "secret")
            # Bound methods compare unequal across attribute access (`is`), so anchor on __func__/__self__
            patched = memory_operations.op_submit_response
            assert getattr(patched, "__self__", None) is client
            assert getattr(patched, "__func__", None) is type(client).op_submit_response
        finally:
            for name, fn in originals.items():
                setattr(memory_operations, name, fn)


class TestDetectRemoteMode:
    """detect_remote_mode checks env and config correctly."""

    def test_remote_forced(self):
        from team_memory.remote_client import detect_remote_mode

        with patch.dict("os.environ", {"TM_REMOTE_MODE": "1", "TM_SERVER_URL": ""}):
            is_remote, _, _ = detect_remote_mode()
            assert is_remote is True

    def test_remote_via_server_url(self):
        from team_memory.remote_client import detect_remote_mode

        with patch.dict("os.environ", {"TM_SERVER_URL": "http://remote:9111"}, clear=False):
            is_remote, url, _ = detect_remote_mode()
            assert is_remote is True
            assert url == "http://remote:9111"

    def test_remote_via_legacy_team_memory_remote_url_on_localhost(self):
        from team_memory.remote_client import detect_remote_mode

        with patch.dict(
            "os.environ",
            {"TM_SERVER_URL": "", "TM_REMOTE_MODE": "", "TEAM_MEMORY_REMOTE_URL": "http://127.0.0.1:9111"},
            clear=False,
        ):
            is_remote, url, _ = detect_remote_mode()
            assert is_remote is True
            assert url == "http://127.0.0.1:9111"

    def test_local_mode_default(self):
        from team_memory.remote_client import detect_remote_mode

        with patch.dict("os.environ", {}, clear=True):
            is_remote, url, _ = detect_remote_mode()
            assert isinstance(is_remote, bool)


class TestModeInit:
    """_init_mode in server.py sets _remote_client correctly."""

    def test_init_mode_local(self):
        from team_memory import server

        # Reset
        server._remote_client = None
        with patch.dict("os.environ", {"TM_REMOTE_MODE": ""}, clear=False):
            server._init_mode()
        assert server._remote_client is None

    def test_init_mode_remote(self):
        from team_memory import server

        server._remote_client = None
        with patch.dict("os.environ", {"TM_REMOTE_MODE": "1"}, clear=False):
            server._init_mode()
        assert server._remote_client is not None
        # Cleanup
        server._remote_client = None

    def test_main_initializes_remote_mode_without_local_lazy(self):
        from team_memory import server

        server._remote_client = None
        server._local_mode_lazy = False
        try:
            with (
                patch.dict(
                    "os.environ",
                    {"TM_REMOTE_MODE": "1", "TM_SERVER_URL": "http://127.0.0.1:9111"},
                    clear=False,
                ),
                patch.object(server, "_start_stdio_lifecycle_guard"),
                patch.object(server.mcp, "run"),
            ):
                server.main()
                assert server._remote_client is not None
                assert server._local_mode_lazy is False
        finally:
            server._remote_client = None
            server._local_mode_lazy = False


class TestServerAllToolsRemoteDelegation:
    """Verify all 9 MCP tools route through _remote_client without touching _app_context."""

    @pytest.mark.asyncio
    async def test_all_nine_tools_never_call_app_context(self):
        import json

        from team_memory import server

        fake_remote = MagicMock()
        fake_remote._api_key = "rk-test"
        fake_remote.op_save = AsyncMock(return_value={"message": "saved", "data": {"id": "e1"}})
        fake_remote.op_recall = AsyncMock(return_value={"results": [{"id": "r1", "title": "t"}]})
        fake_remote.op_context = AsyncMock(return_value={"relevant_experiences": []})
        fake_remote.op_get_archive = AsyncMock(return_value={"id": "a1", "solution_doc": "doc"})
        fake_remote.op_archive_upsert = AsyncMock(return_value={"action": "created", "archive_id": "a1"})
        fake_remote.op_feedback = AsyncMock(return_value={"message": "ok"})
        fake_remote.op_draft_save = AsyncMock(return_value={"id": "d1", "status": "draft"})
        fake_remote.op_draft_publish = AsyncMock(return_value={"id": "d1", "status": "published"})
        fake_remote.op_submit_response = AsyncMock(return_value={"status": "buffered", "buffer_id": "b1"})

        tools = {t.name: t.fn for t in (await server.mcp.get_tools()).values()}
        assert len(tools) == 9

        with (
            patch.object(server, "_remote_client", fake_remote),
            patch.object(
                server,
                "_app_context",
                side_effect=AssertionError("_app_context must not be called in remote mode"),
            ),
            patch.dict("os.environ", {"TEAM_MEMORY_API_KEY": "rk-test"}, clear=False),
        ):
            assert json.loads(await tools["memory_save"](title="t", problem="p", solution="s"))["data"]["id"] == "e1"
            assert json.loads(await tools["memory_recall"](query="q", adaptive=True))["results"][0]["id"] == "r1"
            assert fake_remote.op_recall.await_args.kwargs["adaptive"] is True
            assert "relevant_experiences" in json.loads(await tools["memory_context"](task_description="task"))
            assert json.loads(await tools["memory_get_archive"](archive_id="a1"))["id"] == "a1"
            assert json.loads(await tools["memory_archive_upsert"](title="t", solution_doc="s"))["archive_id"] == "a1"
            assert json.loads(await tools["memory_feedback"](experience_id="e1", rating=5))["message"] == "ok"
            assert json.loads(await tools["memory_draft_save"](title="dt", content="dc"))["id"] == "d1"
            assert json.loads(await tools["memory_draft_publish"](draft_id="d1"))["status"] == "published"
            assert json.loads(await tools["memory_submit_response"](query="q", response="r"))["status"] == "buffered"
