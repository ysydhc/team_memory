"""Unit & integration tests for unified session archive pipeline (/hooks/archive)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient

from team_memory.daemon.buffers.conversation_buffer import ConversationBuffer
from team_memory.daemon.refinement.session_archiver import (
    process_session_archive,
    resolve_archive_project,
)
from team_memory.daemon.runtime.config import DaemonConfig, load_config
from team_memory.daemon.runtime.routes.hooks import router as hooks_router


@pytest.fixture
def config() -> DaemonConfig:
    cfg = load_config(config_path=None)
    cfg.refinement.base_url = "http://127.0.0.1:4000/v1"
    cfg.refinement.model = "test-model"
    return cfg


@pytest.fixture
def sink() -> MagicMock:
    s = MagicMock()
    s.recall = AsyncMock(
        return_value=[
            {"id": "11111111-1111-1111-1111-111111111111", "title": "Related exp", "similarity": 0.91}
        ]
    )
    s.archive_upsert = AsyncMock(
        return_value={"action": "created", "archive_id": "22222222-2222-2222-2222-222222222222"}
    )
    return s


@pytest_asyncio.fixture
async def buf():
    buffer = ConversationBuffer(":memory:")
    async with buffer:
        yield buffer


def _rich_messages() -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": (
                "我们需要在 Paseo 会话归档钩子（agent.archive.after）中接入 TeamMemory 自动提炼经验"
                "和自动写入会话档案馆，要求幂等去重且不能阻塞 UI 操作。"
            ),
        },
        {
            "role": "assistant",
            "content": (
                "已定位根因与架构边界：在 `src/team_memory/daemon/runtime/routes/hooks.py` 新增 "
                "`POST /hooks/archive`，内部调用 `process_session_archive`。\n"
                "```python\n"
                "await sink.archive_upsert(title=final_title, solution_doc=solution_doc, scope='session')\n"
                "```\n"
                "同时在 `adapters/paseo/index.server.ts` 监听 `agent.archive.after` 与 `workspace.archive.after` "
                "并读取 `timeline.refetch` 转发对话记录，利用 `session_archive_records` 表按 `content_hash` 幂等防重。"
                "执行 `pytest tests/test_session_archiver.py -v` 全部通过。"
            ),
        },
    ]


@pytest.mark.asyncio
async def test_trivial_dialogue_skipped_without_llm(config: DaemonConfig, sink: MagicMock, buf: ConversationBuffer):
    res = await process_session_archive(
        input_data={
            "conversation_id": "agent-trivial-1",
            "source": "paseo",
            "messages": [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！有什么可以帮你的？"},
            ],
            "wait": True,
        },
        config=config,
        sink=sink,
        buf=buf,
    )
    assert res["status"] == "skipped"
    assert res["reason"] == "too_short"
    sink.archive_upsert.assert_not_called()


@pytest.mark.asyncio
async def test_archive_pipeline_queues_experience_and_upserts_archive_idempotently(
    config: DaemonConfig,
    sink: MagicMock,
    buf: ConversationBuffer,
):
    fake_llm_archive = {
        "should_archive": True,
        "reason": "完整架构设计与代码落地",
        "title": "会话归档 2026-12-18 — Paseo 归档钩子接入 TeamMemory 双轨沉淀",
        "value_summary": "打通 Paseo 会话归档与 TM 经验提炼及档案馆双写闭环。",
        "overview": "- 新增 `/hooks/archive` 统一归档端点\n- 新增 `adapters/paseo` 插件监听归档事件",
        "solution_doc": (
            "## 背景与问题\nPaseo 归档会话时未同步沉淀至 TeamMemory。\n\n"
            "## 核心实现与变更清单\n在 `session_archiver.py` 实现价值门控、缓冲入队与 L1/L2 归档生成。"
        ),
        "conversation_summary": "梳理链路 -> 确认方案 -> 编码验证。",
        "tags": ["paseo", "team-memory", "archive-hook"],
    }

    with (
        patch(
            "team_memory.daemon.refinement.session_archiver._call_archive_llm",
            new=AsyncMock(return_value=fake_llm_archive),
        ) as mock_llm,
        patch(
            "team_memory.daemon.refinement.session_archiver._try_extract_personal_memory",
            new=AsyncMock(return_value=None),
        ),
    ):
        payload = {
            "conversation_id": "0b4c353e-test-agent",
            "title": "接入 TM 自动归档钩子",
            "cwd": "/Users/demo/.paseo/worktrees/team_doc/feat-archive-hook",
            "source": "paseo",
            "messages": _rich_messages(),
            "tool_observations": [
                {
                    "tool_name": "edit_file",
                    "target_files": ["src/team_memory/daemon/refinement/session_archiver.py"],
                    "succeeded": True,
                },
                {
                    "tool_name": "run_command",
                    "command_summary": "pytest tests/test_session_archiver.py -v",
                    "exit_code": 0,
                    "succeeded": True,
                },
            ],
            "wait": True,
        }

        first = await process_session_archive(
            input_data=payload,
            config=config,
            sink=sink,
            buf=buf,
        )
        assert first["status"] == "completed"
        assert first["project"] == "team_doc"
        assert first["experience_queued"] is True
        assert first["archive_result"]["status"] == "archived"
        assert first["archive_result"]["archive_id"] == "22222222-2222-2222-2222-222222222222"

        # Verify ConversationBuffer queued session for RefinementWorker with tool observations
        pending = await buf.get_needs_refinement(project="team_doc")
        assert len(pending) == 1
        assert pending[0]["id"] == "paseo-0b4c353e-test-agent"
        obs = await buf.get_tool_observations("paseo-0b4c353e-test-agent")
        assert len(obs) == 2

        # Verify archive_upsert linked high-similarity experience
        upsert_kwargs = sink.archive_upsert.await_args.kwargs
        assert upsert_kwargs["scope"] == "session"
        assert upsert_kwargs["scope_ref"] == "paseo:0b4c353e-test-agent"
        assert upsert_kwargs["linked_experience_ids"] == ["11111111-1111-1111-1111-111111111111"]
        assert "session-archive" in upsert_kwargs["tags"]

        # Duplicate call with identical content must short-circuit in 0ms
        second = await process_session_archive(
            input_data=payload,
            config=config,
            sink=sink,
            buf=buf,
        )
        assert second["status"] == "already_processed"
        assert mock_llm.await_count == 1
        assert sink.archive_upsert.await_count == 1

        # Simulate unarchive -> additional user/assistant turn -> re-archive:
        # Must update in-place preserving original archive title!
        await buf.mark_published("paseo-0b4c353e-test-agent")
        updated_messages = [
            *_rich_messages(),
            {"role": "user", "content": "再补充验证一下 workspace.archive.after 批量归档兜底逻辑。"},
            {
                "role": "assistant",
                "content": "已补充 `workspace.archive.after` 缓存快照兜底，防止 worktree 目录被删后读取不到会话内容。",
            },
        ]
        fake_llm_archive_v2 = {
            **fake_llm_archive,
            "title": "会话归档 2026-12-18 — 全新标题（应被覆写以保证原地更新）",
        }
        mock_llm.return_value = fake_llm_archive_v2

        third = await process_session_archive(
            input_data={**payload, "messages": updated_messages},
            config=config,
            sink=sink,
            buf=buf,
        )
        assert third["status"] == "completed"
        assert sink.archive_upsert.await_count == 2
        second_upsert_title = sink.archive_upsert.await_args.kwargs["title"]
        assert second_upsert_title == fake_llm_archive["title"]


def test_resolve_deleted_worktree_project(config: DaemonConfig):
    proj = resolve_archive_project(
        explicit_project="",
        repo_root="",
        cwd="/Users/demo/.paseo/worktrees/my-awesome-repo/fix-bug-123",
        workspace_roots=[],
        messages=[],
        tool_observations=[],
        title="",
        sticky_project="",
        config=config,
    )
    assert proj == "my_awesome_repo"


@pytest.mark.asyncio
async def test_hook_archive_http_route(config: DaemonConfig, sink: MagicMock, buf: ConversationBuffer):
    app = FastAPI()
    app.state.config = config
    app.state.sink = sink
    app.state.buf = buf
    app.state.payload_capture = None
    app.state.metrics = None
    app.include_router(hooks_router)

    with (
        patch(
            "team_memory.daemon.refinement.session_archiver._call_archive_llm",
            new=AsyncMock(return_value={"should_archive": False, "reason": "short"}),
        ),
        patch(
            "team_memory.daemon.refinement.session_archiver._try_extract_personal_memory",
            new=AsyncMock(return_value=None),
        ),
    ):
        client = TestClient(app)
        resp = client.post(
            "/hooks/archive",
            json={
                "conversation_id": "http-route-agent-1",
                "source": "paseo",
                "cwd": "/Users/demo/workspace/team_doc",
                "messages": _rich_messages(),
                "wait": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"
        assert body["experience_queued"] is True
        assert body["archive_result"]["status"] == "skipped_low_value"
