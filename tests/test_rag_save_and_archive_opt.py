"""Tests for end-to-end RAG save metadata passthrough and archive anchor hoisting."""

from __future__ import annotations

import json
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest


def _mock_http_response(json_data: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.raise_for_status = MagicMock()
    resp.text = ""
    return resp


class TestRagSaveMetadataPassthrough:
    """Verify epistemic_tier & evidence survive CLI -> RemoteClient -> HTTP -> server."""

    @patch("team_memory.cli.httpx")
    def test_cli_save_forwards_epistemic_tier_and_evidence(
        self, mock_httpx: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEAM_MEMORY_API_KEY", "test-key")
        monkeypatch.setenv("TM_BASE_URL", "http://test:9111")
        mock_httpx.post.return_value = _mock_http_response(
            {"id": "exp-1", "epistemic_tier": "tool_grounded"}
        )
        mock_httpx.HTTPStatusError = httpx.HTTPStatusError
        mock_httpx.ConnectError = httpx.ConnectError

        from team_memory.cli import main

        out = StringIO()
        with (
            patch(
                "sys.argv",
                [
                    "tm-cli",
                    "save",
                    "--title",
                    "Fix save passthrough",
                    "--problem",
                    "CLI dropped epistemic_tier",
                    "--solution",
                    "Updated src/team_memory/cli/commands/memory.py `cmd_save`",
                    "--epistemic-tier",
                    "tool_grounded",
                    "--evidence",
                    "pytest tests/test_rag_save_and_archive_opt.py -> 4 passed, exit code 0",
                    "--helpful-ids",
                    "11111111-1111-1111-1111-111111111111",
                    "--outdated-ids",
                    "22222222-2222-2222-2222-222222222222",
                    "--project",
                    "team_doc",
                ],
            ),
            patch("sys.stdout", out),
        ):
            main()

        mock_httpx.post.assert_called_once()
        payload = mock_httpx.post.call_args[1]["json"]
        assert payload["epistemic_tier"] == "tool_grounded"
        assert "exit code 0" in payload["evidence"]
        assert payload["helpful_experience_ids"] == ["11111111-1111-1111-1111-111111111111"]
        assert payload["outdated_experience_ids"] == ["22222222-2222-2222-2222-222222222222"]

    @pytest.mark.asyncio
    async def test_remote_client_op_save_forwards_epistemic_fields(self) -> None:
        from team_memory.remote_client import RemoteTMClient

        client = RemoteTMClient(base_url="http://tm:9111", api_key="key-x")
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"id": "exp-2", "epistemic_tier": "verified"}
        mock_resp.raise_for_status = MagicMock()
        client._client = AsyncMock()
        client._client.post.return_value = mock_resp

        res = await client.op_save(
            "alice",
            title="t",
            problem="p",
            solution="s",
            epistemic_tier="verified",
            evidence="make test -> 0 failed",
        )
        assert res["epistemic_tier"] == "verified"
        posted_json = client._client.post.call_args[1]["json"]
        assert posted_json["epistemic_tier"] == "verified"
        assert posted_json["evidence"] == "make test -> 0 failed"

    @pytest.mark.asyncio
    async def test_mcp_compat_route_passes_epistemic_fields_to_op_save(self) -> None:
        from team_memory.web.routes.mcp_compat import McpSaveRequest, mcp_save

        body = McpSaveRequest(
            title="Route test",
            problem="Missing fields on McpSaveRequest",
            solution="Added epistemic_tier and evidence to src/team_memory/web/routes/mcp_compat.py",
            epistemic_tier="tool_grounded",
            evidence="pytest -> 5 passed",
            project="team_doc",
        )
        fake_ctx = SimpleNamespace(
            service=MagicMock(),
            settings=MagicMock(),
            db_url="postgresql+asyncpg://localhost/tm",
            embedding=MagicMock(),
        )
        fake_user = SimpleNamespace(name="alice")
        mock_op_save = AsyncMock(
            return_value={"id": "exp-3", "epistemic_tier": "tool_grounded"}
        )

        with (
            patch("team_memory.web.routes.mcp_compat.get_context", return_value=fake_ctx),
            patch("team_memory.web.routes.mcp_compat.memory_operations.op_save", mock_op_save),
        ):
            response = await mcp_save(body=body, user=fake_user)

        assert response.status_code == 200
        kwargs = mock_op_save.await_args.kwargs
        assert kwargs["epistemic_tier"] == "tool_grounded"
        assert kwargs["evidence"] == "pytest -> 5 passed"

    @pytest.mark.asyncio
    async def test_server_memory_save_remote_branch_forwards_epistemic_fields(self) -> None:
        import team_memory.server as server_mod

        fake_remote = SimpleNamespace(
            op_save=AsyncMock(return_value={"id": "exp-4", "epistemic_tier": "tool_grounded"})
        )
        with (
            patch.object(server_mod, "_remote_client", fake_remote),
            patch.object(server_mod, "_get_current_user", AsyncMock(return_value="alice")),
            patch.object(server_mod, "_resolve_project", return_value="team_doc"),
        ):
            raw = await server_mod.memory_save(
                title="Remote MCP save",
                problem="Problem text",
                solution="Solution in src/team_memory/server.py",
                epistemic_tier="tool_grounded",
                evidence="pytest passed",
            )

        parsed = json.loads(raw)
        assert parsed["epistemic_tier"] == "tool_grounded"
        kwargs = fake_remote.op_save.await_args.kwargs
        assert kwargs["epistemic_tier"] == "tool_grounded"
        assert kwargs["evidence"] == "pytest passed"


class TestTmRagLintScript:
    """Verify 0ms preflight linter catches anchor, worktree, and supersede contract issues."""

    def _run_linter(self, argv: list[str]) -> tuple[int, dict]:
        import importlib.util
        from pathlib import Path

        lint_path = (
            Path(__file__).resolve().parents[1]
            / "scripts/tm_rag_lint.py"
        )
        spec = importlib.util.spec_from_file_location("tm_rag_lint", lint_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        out = StringIO()
        with patch("sys.argv", ["tm_rag_lint.py", *argv, "--json"]), patch("sys.stdout", out):
            code = mod.main()
        return code, json.loads(out.getvalue())

    def test_experience_lint_passes_and_extracts_anchors(self) -> None:
        code, report = self._run_linter(
            [
                "experience",
                "--title",
                "MCP HTTP save 元数据透传补齐",
                "--problem",
                "调用 tm-cli save 后 epistemic_tier 恒为 auto_extract 且验证证据丢失",
                "--solution",
                "替代旧版无透传链路：在 src/team_memory/web/routes/mcp_compat.py 的 `McpSaveRequest` "
                "补齐字段（参考 commit eb666c0）；已证伪：切勿传 --content 长文本。",
                "--project",
                "team_doc",
                "--epistemic-tier",
                "tool_grounded",
                "--evidence",
                "pytest tests/test_rag_save_and_archive_opt.py -> 6 passed, exit code 0",
                "--outdated-ids",
                "22222222-2222-2222-2222-222222222222",
            ]
        )
        assert code == 0
        assert report["ok"] is True
        assert report["warnings"] == []
        anchors = report["extracted_anchors"]
        assert "src/team_memory/web/routes/mcp_compat.py" in anchors["file_paths"]
        assert "McpSaveRequest" in anchors["symbols"]
        assert anchors["commit_sha"] == "eb666c0"

    def test_experience_lint_blocks_worktree_and_missing_supersede_marker(self) -> None:
        code, report = self._run_linter(
            [
                "experience",
                "--title",
                "更新配置说明记录",
                "--problem",
                "旧经验里的配置端口写错了需要修正一下",
                "--solution",
                "修改 server.py 监听逻辑并检查连接重试，测试通过",
                "--project",
                "mobile-sdk-android-wt-123",
                "--outdated-ids",
                "22222222-2222-2222-2222-222222222222",
            ]
        )
        assert code == 1
        assert report["ok"] is False
        assert any("worktree" in e.lower() for e in report["errors"])
        assert any("SUPERSEDE" in e for e in report["errors"])
        assert "server.py" in report["ignored_bare_files"]

