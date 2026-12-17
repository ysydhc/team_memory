"""Unit tests for Phase 1–4 upgrades:
- Phase 1: L0/L1 Progressive Disclosure + Hook B-1/B-2 bugfixes
- Phase 2: Antigravity (AGY) native hooks + transcript.jsonl parser & watcher
- Phase 3: Tool Execution Observation + Error-to-Pass Convergence
- Phase 4: Module-Level Living Wiki synthesis
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from team_memory.daemon.buffers.conversation_buffer import ConversationBuffer
from team_memory.daemon.observe.agy_transcript_watcher import (
    discover_agy_transcripts,
    evaluate_agy_trajectory,
    import_agy_sessions,
    sync_agy_mcp_recalls,
)
from team_memory.daemon.quality.convergence_detector import ConvergenceDetector
from team_memory.daemon.refinement.pipeline import (
    _build_l0_manifest,
    _build_l1_context,
    _format_l1_item,
)
from team_memory.hooks.core.transcript import (
    clean_antigravity_user_input,
    parse_antigravity_transcript,
    read_last_user_from_antigravity_transcript,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Phase 1: L0 / L1 Progressive Disclosure & Hook Bugfixes (B-1, B-2)
# ---------------------------------------------------------------------------


class TestProgressiveDisclosure:
    def test_build_l0_manifest_compact(self) -> None:
        manifest = _build_l0_manifest(
            project="team_doc",
            experiences=[
                {"id": "11111111-2222-3333-4444-555555555555", "title": "Fix pgvector index", "tags": ["db", "pg"]},
                {"id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "title": "Hook timeout tuning", "tags": ["hooks"]},
            ],
        )
        assert "[TM L0 Manifest | project=team_doc]" in manifest
        assert "tm://exp/11111111" in manifest
        assert "Fix pgvector index" in manifest
        assert len(manifest) <= 600

    def test_format_l1_item_and_context(self) -> None:
        item = {
            "id": "abcdef12-3456-7890-abcd-ef1234567890",
            "title": "Alembic 迁移冲突解决",
            "tags": ["alembic", "postgres"],
            "description": "多分支同时生成 migration 导致 multiple heads 报错",
            "solution": "使用 alembic merge heads 生成合并迁移文件，然后执行 alembic upgrade head。",
        }
        line = _format_l1_item(item)
        assert "[tm://exp/abcdef12]" in line
        assert "Alembic 迁移冲突解决" in line
        assert "alembic merge heads" in line

        ctx = _build_l1_context([item])
        assert "[TM L1 Context" in ctx
        assert "memory_get" in ctx

    def test_claude_session_start_handles_string_and_dict_context(self) -> None:
        from team_memory.hooks.platforms.claude.session_start import main

        mock_resp = httpx.Response(
            200,
            text=json.dumps(
                {
                    "l0_manifest": "[TM L0 Manifest | project=test]\n  * [tm://exp/12345678] Test title",
                    "additional_context": {
                        "relevant_experiences": [{"id": "12345678", "title": "Test title"}],
                    },
                }
            ),
            request=httpx.Request("POST", "http://127.0.0.1:3901/hooks/session_start"),
        )
        captured = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps({"session_id": "s1", "cwd": "/tmp/p"}))),
            patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_resp),
            patch("sys.stdout", captured),
        ):
            main()

        out = json.loads(captured.getvalue().strip())
        assert "TM L0 Manifest" in out["additionalContext"]

    def test_claude_user_prompt_submit_renders_description_solution_fallback(self) -> None:
        from team_memory.hooks.platforms.claude.user_prompt_submit import main

        mock_resp = httpx.Response(
            200,
            text=json.dumps(
                {
                    "results": [
                        {
                            "id": "deadbeef-0000-1111-2222-333333333333",
                            "title": "Redis 连接池耗尽排查",
                            "description": "高并发下连接未释放",
                            "solution": "使用 async with 管理连接生命周期",
                            "tags": ["redis"],
                        }
                    ]
                }
            ),
            request=httpx.Request("POST", "http://127.0.0.1:3901/hooks/before_prompt"),
        )
        captured = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps({"session_id": "s1", "prompt": "redis 连接池", "cwd": "/tmp"}))),
            patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_resp),
            patch("sys.stdout", captured),
        ):
            main()

        out = json.loads(captured.getvalue().strip())
        ctx = out["additionalContext"]
        assert "Redis 连接池耗尽排查" in ctx
        assert "使用 async with 管理连接生命周期" in ctx


# ---------------------------------------------------------------------------
# Phase 2: Antigravity Transcript Parser, Hooks & Watcher
# ---------------------------------------------------------------------------


class TestAntigravitySupport:
    def test_clean_antigravity_user_input(self) -> None:
        raw = (
            "<MEMORY[user_def]>\nsome memory\n</MEMORY[user_def]>\n"
            "<USER_REQUEST>\n请帮我修复 hooks 的序列化 bug\n</USER_REQUEST>\n"
            "<ADDITIONAL_METADATA>\nThe current local time is: 2026-10-22\n</ADDITIONAL_METADATA>"
        )
        assert clean_antigravity_user_input(raw) == "请帮我修复 hooks 的序列化 bug"

    def test_parse_antigravity_transcript_with_truncated_fields(self, tmp_path: Path) -> None:
        compact_path = tmp_path / "transcript.jsonl"
        full_path = tmp_path / "transcript_full.jsonl"

        compact_steps = [
            {
                "step_index": 1,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>\n如何优化 pgvector 查询？\n</USER_REQUEST>",
            },
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "content": "truncated...",
                "truncated_fields": ["content"],
                "tool_calls": [{"name": "run_command", "args": {"CommandLine": "pytest -q"}}],
            },
        ]
        full_steps = [
            compact_steps[0],
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "content": "可以通过建立 HNSW 索引并调整 ef_search 参数来优化 pgvector 查询。",
                "tool_calls": [{"name": "run_command", "args": {"CommandLine": "pytest -q"}}],
            },
        ]

        compact_path.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in compact_steps) + "\n")
        full_path.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in full_steps) + "\n")

        parsed = parse_antigravity_transcript(str(compact_path))
        turns = parsed["turns"]
        assert len(turns) == 2
        assert turns[0]["role"] == "user"
        assert turns[0]["content"] == "如何优化 pgvector 查询？"
        assert turns[1]["role"] == "assistant"
        assert "HNSW 索引" in turns[1]["content"]
        assert turns[1]["tool_calls"][0]["tool"] == "run_command"

        last_user = read_last_user_from_antigravity_transcript(str(compact_path))
        assert last_user == "如何优化 pgvector 查询？"

    def test_antigravity_hooks_contracts(self) -> None:
        from team_memory.hooks.platforms.antigravity.post_tool_use import main as post_tool_main
        from team_memory.hooks.platforms.antigravity.pre_invocation import main as pre_inv_main
        from team_memory.hooks.platforms.antigravity.session_start import main as sess_start_main
        from team_memory.hooks.platforms.antigravity.stop import main as stop_main

        # 1. SessionStart
        mock_start = httpx.Response(
            200,
            text=json.dumps({"l0_manifest": "[TM L0 Manifest | project=agy]"}),
            request=httpx.Request("POST", "http://127.0.0.1:3901/hooks/session_start"),
        )
        buf = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps({"conversation_id": "agy-1", "cwd": "/tmp/agy"}))),
            patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_start),
            patch("sys.stdout", buf),
        ):
            sess_start_main()
        out = json.loads(buf.getvalue().strip())
        assert "TM L0 Manifest" in out["injectSteps"][0]["systemMessage"]["systemMessage"]

        # 2. PreInvocation
        mock_pre = httpx.Response(
            200,
            text=json.dumps({"context": "[TM L1 Context]\n- [tm://exp/11223344] Test"}),
            request=httpx.Request("POST", "http://127.0.0.1:3901/hooks/before_prompt"),
        )
        buf = io.StringIO()
        with (
            patch(
                "sys.stdin",
                io.StringIO(json.dumps({"conversation_id": "agy-1", "prompt": "修复数据库连接池泄漏", "cwd": "/tmp"})),
            ),
            patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_pre),
            patch("sys.stdout", buf),
        ):
            pre_inv_main()
        out = json.loads(buf.getvalue().strip())
        assert "TM L1 Context" in out["injectSteps"][0]["ephemeralMessage"]

        # 3. PostToolUse (run_command observation)
        buf = io.StringIO()
        with (
            patch(
                "sys.stdin",
                io.StringIO(
                    json.dumps(
                        {
                            "conversation_id": "agy-1",
                            "tool_name": "run_command",
                            "tool_input": {"CommandLine": "pytest tests/test_server.py"},
                            "tool_response": {"exit_code": 0, "output": "1 passed"},
                        }
                    )
                ),
            ),
            patch("team_memory.hooks.platforms.antigravity.post_tool_use.post_hook_fire_and_forget") as mock_ff,
            patch("sys.stdout", buf),
        ):
            post_tool_main()
        mock_ff.assert_called_once()
        assert mock_ff.call_args[0][0] == "tool_observation"

        # 4. Stop
        mock_stop = httpx.Response(
            200,
            text=json.dumps({"status": "ok"}),
            request=httpx.Request("POST", "http://127.0.0.1:3901/hooks/after_response"),
        )
        buf = io.StringIO()
        with (
            patch(
                "sys.stdin",
                io.StringIO(
                    json.dumps(
                        {
                            "conversation_id": "agy-1",
                            "last_assistant_message": "已修复问题并验证通过。",
                            "cwd": "/tmp/agy",
                        }
                    )
                ),
            ),
            patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_stop),
            patch("sys.stdout", buf),
        ):
            stop_main()
        out = json.loads(buf.getvalue().strip())
        assert out["decision"] == "allow"

    @pytest.mark.asyncio
    async def test_antigravity_transcript_watcher_and_import(self, tmp_path: Path) -> None:
        brain_dir = tmp_path / "brain"
        conv_dir = brain_dir / "conv-uuid-1234" / ".system_generated" / "logs"
        conv_dir.mkdir(parents=True)
        t_file = conv_dir / "transcript.jsonl"
        steps = [
            {"step_index": 1, "type": "USER_INPUT", "content": "<USER_REQUEST>报错 ImportError</USER_REQUEST>"},
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "content": "原因在于循环依赖，已将类型导入放入 TYPE_CHECKING 块解决。" * 8,
            },
        ]
        t_file.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in steps) + "\n")

        discovered = discover_agy_transcripts(brain_dir=brain_dir)
        assert len(discovered) == 1
        assert discovered[0][0] == "conv-uuid-1234"

        parsed = parse_antigravity_transcript(str(t_file))
        valuable, reason = evaluate_agy_trajectory(parsed)
        assert valuable is True

        async with ConversationBuffer(db_path=str(tmp_path / "drafts.db")) as buf:
            res1 = await import_agy_sessions(buf=buf, brain_dir=brain_dir, project="team_doc")
            assert res1["discovered"] == 1
            assert res1["imported"] == 1

            # Second import skips already queued session
            res2 = await import_agy_sessions(buf=buf, brain_dir=brain_dir, project="team_doc")
            assert res2["imported"] == 0
            assert res2["skipped"] == 1

    @pytest.mark.asyncio
    async def test_antigravity_mcp_recall_extraction_and_sync(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock

        brain_dir = tmp_path / "brain"
        conv_dir = brain_dir / "conv-recall-999" / ".system_generated" / "logs"
        conv_dir.mkdir(parents=True)
        t_file = conv_dir / "transcript.jsonl"
        f_file = conv_dir / "transcript_full.jsonl"

        log_uuid = "12345678-1234-5678-9abc-123456789abc"
        exp_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        recall_json = json.dumps(
            {
                "message": "Found 1 result(s).",
                "results": [{"id": exp_uuid, "group_id": exp_uuid, "score": 0.91}],
                "search_log_id": log_uuid,
            }
        )
        compact_steps = [
            {"step_index": 1, "type": "USER_INPUT", "content": "<USER_REQUEST>查询 EventFunnel 漏斗规范</USER_REQUEST>"},
            {
                "step_index": 2,
                "type": "GENERIC",
                "content": "truncated...",
                "truncated_fields": ["content"],
            },
            {
                "step_index": 3,
                "type": "PLANNER_RESPONSE",
                "content": "已按 EventFunnel 漏斗打点规范完成埋点配置。",
            },
        ]
        full_steps = [
            compact_steps[0],
            {"step_index": 2, "type": "GENERIC", "content": recall_json},
            compact_steps[2],
        ]
        t_file.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in compact_steps) + "\n")
        f_file.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in full_steps) + "\n")

        parsed = parse_antigravity_transcript(str(t_file))
        recalls = parsed["mcp_recalls"]
        assert len(recalls) == 1
        assert recalls[0]["search_log_id"] == log_uuid
        assert recalls[0]["result_ids"] == [{"id": exp_uuid, "score": 0.91}]
        assert "EventFunnel" in recalls[0]["assistant_response"]

        mock_rb = MagicMock()
        mock_rb.has_search_log = AsyncMock(side_effect=[False, True])
        mock_rb.add = AsyncMock(return_value=42)

        sync1 = await sync_agy_mcp_recalls(response_buffer=mock_rb, brain_dir=brain_dir)
        assert sync1["recalls_found"] == 1
        assert sync1["buffered"] == 1
        mock_rb.add.assert_awaited_once()
        assert mock_rb.add.call_args.kwargs["search_log_id"] == log_uuid

        sync2 = await sync_agy_mcp_recalls(response_buffer=mock_rb, brain_dir=brain_dir)
        assert sync2["buffered"] == 0
        assert sync2["already_buffered"] == 1


# ---------------------------------------------------------------------------
# Phase 3: Tool Observations & Error-to-Pass Convergence
# ---------------------------------------------------------------------------


class TestToolObservationAndConvergence:
    @pytest.mark.asyncio
    async def test_conversation_buffer_tool_observations(self, tmp_path: Path) -> None:
        async with ConversationBuffer(db_path=str(tmp_path / "drafts.db")) as buf:
            obs_id = await buf.add_tool_observation(
                "sess-tool-1",
                "run_command",
                command_summary="pytest tests/test_server.py",
                exit_code=1,
                error_excerpt="AssertionError: expected 6 tools",
                target_files=["src/team_memory/server.py"],
                succeeded=False,
            )
            assert obs_id > 0

            observations = await buf.get_tool_observations("sess-tool-1")
            assert len(observations) == 1
            assert observations[0]["tool_name"] == "run_command"
            assert observations[0]["exit_code"] == 1
            assert observations[0]["succeeded"] is False
            assert observations[0]["target_files"] == ["src/team_memory/server.py"]

    def test_error_to_pass_convergence_detection(self) -> None:
        detector = ConvergenceDetector()
        commands = [
            {"command": "pytest tests/test_auth.py", "exit_code": 1, "succeeded": False},
            {"command": "pytest tests/test_auth.py", "exit_code": 0, "succeeded": True},
        ]
        assert detector.check_error_to_pass_resolution(commands) is True

        conv = detector.detect_convergence(
            "Tests are now passing.",
            recent_tools=commands,
        )
        assert conv is True


# ---------------------------------------------------------------------------
# Phase 5: Multi-Root Workspace Routing, lastUserInput & O(1) Turn-State Gate
# ---------------------------------------------------------------------------


class TestAntigravityMultiRootAndTurnState:
    def test_session_start_promotes_prompt_matched_workspace_and_sends_prompt(self) -> None:
        from team_memory.hooks.platforms.antigravity.session_start import main as sess_start_main

        mock_start = httpx.Response(
            200,
            text=json.dumps({"l0_manifest": "[TM L0 Manifest | project=mobile_sdk_ios]"}),
            request=httpx.Request("POST", "http://127.0.0.1:3901/hooks/session_start"),
        )
        stdin_payload = {
            "conversationId": "conv-multi-1",
            "workspacePaths": [
                "/work/ad_learning",
                "/work/acme/mobile-sdk-android",
                "/work/acme/mobile-sdk-ios",
                "/work/acme/agent-common",
            ],
            "cwd": "/work/acme/mobile-sdk-android",
            "lastUserInput": (
                "<CONTEXT_SUMMARY>Previously touched mobile-sdk-android</CONTEXT_SUMMARY>\n"
                "<USER_REQUEST>\n请在 /work/acme/mobile-sdk-ios 工程中补齐竞价参数\n</USER_REQUEST>\n"
                "<ADDITIONAL_METADATA>time=now</ADDITIONAL_METADATA>"
            ),
        }
        buf = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps(stdin_payload))),
            patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_start) as mock_post,
            patch("sys.stdout", buf),
        ):
            sess_start_main()

        sent_json = mock_post.call_args.kwargs["json"]
        assert sent_json["workspace_roots"][0] == "/work/acme/mobile-sdk-ios"
        assert sent_json["prompt"] == "请在 /work/acme/mobile-sdk-ios 工程中补齐竞价参数"
        out = json.loads(buf.getvalue().strip())
        assert "project=mobile_sdk_ios" in out["injectSteps"][0]["systemMessage"]["systemMessage"]

    def test_pre_invocation_reads_last_user_input_and_skips_mid_turn_via_tail_state(
        self, tmp_path: Path
    ) -> None:
        from team_memory.hooks.platforms.antigravity.pre_invocation import main as pre_inv_main

        t_file = tmp_path / "transcript.jsonl"
        # Step 0: USER_INPUT followed by SYSTEM_MESSAGE (start of turn 1 -> should fire)
        steps = [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>优化 agent-common 的门禁脚本</USER_REQUEST>",
            },
            {"step_index": 1, "type": "SYSTEM_MESSAGE", "content": "[TM L0 Manifest]"},
        ]
        t_file.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in steps) + "\n")

        mock_pre = httpx.Response(
            200,
            text=json.dumps({"l1_context": "[TM L1 Context]\n- [tm://exp/88889999] Gate script tip"}),
            request=httpx.Request("POST", "http://127.0.0.1:3901/hooks/before_prompt"),
        )
        stdin_base = {
            "conversationId": f"conv-pre-{tmp_path.name}",
            "workspacePaths": ["/work/mobile-sdk-android", "/work/agent-common"],
            "cwd": "/work/mobile-sdk-android",
            "transcriptPath": str(t_file),
            "lastUserInput": "<USER_REQUEST>优化 agent-common 的门禁脚本</USER_REQUEST>",
        }

        # 1. Start of turn: fires once and promotes /work/agent-common
        buf1 = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps(stdin_base))),
            patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_pre) as mock_post1,
            patch("sys.stdout", buf1),
        ):
            pre_inv_main()
        assert mock_post1.call_count == 1
        assert mock_post1.call_args.kwargs["json"]["workspace_roots"][0] == "/work/agent-common"
        assert "TM L1 Context" in json.loads(buf1.getvalue())["injectSteps"][0]["ephemeralMessage"]

        # 2. Duplicate PreInvocation before planner step on same step_index -> suppressed
        buf2 = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps(stdin_base))),
            patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_pre) as mock_post2,
            patch("sys.stdout", buf2),
        ):
            pre_inv_main()
        assert mock_post2.call_count == 0
        assert json.loads(buf2.getvalue()) == {}

        # 3. Mid-turn after PLANNER_RESPONSE + pure <CONTEXT_SUMMARY> compaction -> skipped in O(1)
        steps.extend(
            [
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "tool_calls": [{"name": "read_file", "args": {"Path": "/work/agent-common/a.sh"}}],
                },
                {
                    "step_index": 3,
                    "type": "USER_INPUT",
                    "content": "<CONTEXT_SUMMARY>Compacted mid-turn state</CONTEXT_SUMMARY>",
                },
            ]
        )
        t_file.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in steps) + "\n")
        buf3 = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps(stdin_base))),
            patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_pre) as mock_post3,
            patch("sys.stdout", buf3),
        ):
            pre_inv_main()
        assert mock_post3.call_count == 0
        assert json.loads(buf3.getvalue()) == {}

        # 4. Subsequent user turn with the exact same prompt text at a new step_index -> fires again!
        steps.append(
            {
                "step_index": 10,
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>优化 agent-common 的门禁脚本</USER_REQUEST>",
            }
        )
        t_file.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in steps) + "\n")
        buf4 = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps(stdin_base))),
            patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_pre) as mock_post4,
            patch("sys.stdout", buf4),
        ):
            pre_inv_main()
        assert mock_post4.call_count == 1

    @pytest.mark.asyncio
    async def test_stop_and_after_response_infer_worktree_project_from_target_files(
        self, tmp_path: Path
    ) -> None:
        from unittest.mock import AsyncMock, MagicMock

        from team_memory.daemon.refinement.pipeline import process_after_response
        from team_memory.daemon.runtime.config import DaemonConfig
        from team_memory.hooks.platforms.antigravity.stop import main as stop_main

        ws_android = tmp_path / "mobile-sdk-android"
        ws_common = tmp_path / "agent-common"
        for d in (ws_android, ws_common):
            d.mkdir()
            (d / ".tm.toml").write_text(f'[project]\nname = "{d.name.replace("-", "_")}"\n')

        mock_stop = httpx.Response(
            200,
            text=json.dumps({"action": "ok"}),
            request=httpx.Request("POST", "http://127.0.0.1:3901/hooks/after_response"),
        )
        stop_stdin = {
            "conversationId": "conv-stop-wt",
            "workspacePaths": [str(ws_android), str(ws_common)],
            "cwd": str(ws_android),
            "lastUserInput": "<USER_REQUEST>优化</USER_REQUEST>",
            "last_assistant_message": "已完成 agent-common 门禁脚本改造并通过单测。",
            "recent_tools": [
                {
                    "tool": "edit_file",
                    "target_files": ["/tmp/agent-common-559-opt2/scripts/pre-cr-gate.sh"],
                }
            ],
        }
        buf_out = io.StringIO()
        with (
            patch("sys.stdin", io.StringIO(json.dumps(stop_stdin))),
            patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_stop) as mock_post,
            patch("sys.stdout", buf_out),
        ):
            stop_main()

        sent_payload = mock_post.call_args.kwargs["json"]
        assert sent_payload["workspace_roots"][0] == str(ws_common)
        assert sent_payload["target_files"] == ["/tmp/agent-common-559-opt2/scripts/pre-cr-gate.sh"]

        async with ConversationBuffer(db_path=str(tmp_path / "after.db")) as conv_buf:
            await conv_buf.ensure_session("conv-stop-wt", "mobile_sdk_android")
            sink = MagicMock()
            refiner = MagicMock()
            refiner.mark_for_refinement = AsyncMock(return_value=None)
            res = await process_after_response(
                input_data=sent_payload,
                config=DaemonConfig(),
                sink=sink,
                buf=conv_buf,
                detector=ConvergenceDetector(),
                refiner=refiner,
            )
            assert res["project"] == "agent_common"

    def test_resolve_antigravity_transcript_path_supports_cli_and_ide_variants(
        self, tmp_path: Path
    ) -> None:
        from team_memory.hooks.core.transcript import resolve_antigravity_transcript_path

        cli_log = (
            tmp_path
            / ".gemini"
            / "antigravity-cli"
            / "brain"
            / "conv-cli-42"
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        cli_log.parent.mkdir(parents=True)
        cli_log.write_text("{}\n")

        with patch("team_memory.hooks.core.transcript.Path.home", return_value=tmp_path):
            resolved = resolve_antigravity_transcript_path("", "agy-conv-cli-42")
            rejected = resolve_antigravity_transcript_path("", "../escape")
        assert resolved == str(cli_log)
        assert rejected == ""

    def test_worktree_matcher_rejects_sibling_repos_and_leaf_filenames(self, tmp_path: Path) -> None:
        from team_memory.hooks.platforms.antigravity import extract_antigravity_workspaces
        from team_memory.project_resolver import match_file_to_candidate_root, resolve_multi_root_project

        ws_xsdk = tmp_path / "xsdk"
        ws_common = tmp_path / "agent-common"
        sibling_proto = tmp_path / "sdk-proto"
        for d in (ws_xsdk, ws_common, sibling_proto):
            d.mkdir()
            (d / ".git").mkdir()  # Standalone git repos (.git is a directory)

        # 1. Reading sdk-proto/adx.proto when only xsdk & agent-common are mounted must NOT mis-match xsdk
        assert (
            match_file_to_candidate_root(
                str(sibling_proto / "adx.proto"),
                [str(ws_xsdk), str(ws_common)],
            )
            is None
        )
        assert (
            match_file_to_candidate_root(
                "/virtual/dev/mobile-sdk-ios/SampleAdSDK/Foo.m",
                ["/work/adx", "/work/agent-common"],
            )
            is None
        )
        # 2. Leaf filename starting with <repo>- must NOT match
        assert (
            match_file_to_candidate_root(
                "/tmp/docs/agent-common-notes.md",
                [str(ws_xsdk), str(ws_common)],
            )
            is None
        )
        # Sticky project must remain intact when target_files belongs to an unmounted sibling repo
        proj, is_exp = resolve_multi_root_project(
            workspace_roots=["/work/adx", "/work/agent-common"],
            target_files=["/virtual/dev/mobile-sdk-ios/SampleAdSDK/Foo.m"],
            sticky_project="mobile_sdk_ios",
        )
        assert proj == "mobile_sdk_ios"
        assert is_exp is False

        # 3. Verified linked git worktree (.git file pointing to <main>/.git/worktrees/<wt>) MUST match
        linked_wt = tmp_path / "xsdk-custom-branch"
        linked_wt.mkdir()
        (linked_wt / ".git").write_text(f"gitdir: {ws_xsdk}/.git/worktrees/xsdk-custom-branch\n")
        assert (
            match_file_to_candidate_root(
                str(linked_wt / "server.go"),
                [str(ws_common), str(ws_xsdk)],
            )
            == str(ws_xsdk)
        )

        # 4. Newest target_file in Stop hook wins over older file
        ordered = extract_antigravity_workspaces(
            {"workspacePaths": [str(ws_xsdk), str(ws_common)]},
            target_files=[str(ws_common / "scripts/a.sh"), str(ws_xsdk / "main.go")],
        )
        assert ordered[0] == str(ws_common)

    def test_truncated_unclosed_context_summary_and_no_transcript_step_dedup(
        self, tmp_path: Path
    ) -> None:
        from team_memory.hooks.core.transcript import inspect_antigravity_turn_state
        from team_memory.hooks.platforms.antigravity.pre_invocation import main as pre_inv_main

        compact_f = tmp_path / "transcript.jsonl"
        full_f = tmp_path / "transcript_full.jsonl"
        compact_steps = [
            {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>真实请求</USER_REQUEST>"},
            {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "正在处理..."},
            {
                "step_index": 2,
                "type": "USER_INPUT",
                "content": "<CONTEXT_SUMMARY>Long summary truncated before closing tag...",
                "truncated_fields": ["content"],
            },
        ]
        full_steps = [
            compact_steps[0],
            compact_steps[1],
            {
                "step_index": 2,
                "type": "USER_INPUT",
                "content": "<CONTEXT_SUMMARY>Long summary truncated before closing tag...</CONTEXT_SUMMARY>",
            },
        ]
        compact_f.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in compact_steps) + "\n")
        full_f.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in full_steps) + "\n")

        has_asst, _, _ = inspect_antigravity_turn_state(str(compact_f))
        assert has_asst is True

        # Without transcript file on disk, incrementing stepIdx in mid-turn tool loop must NOT re-fire
        mock_pre = httpx.Response(
            200,
            text=json.dumps({"l1_context": "[TM L1 Context]\n- [tm://exp/1] Tip"}),
            request=httpx.Request("POST", "http://127.0.0.1:3901/hooks/before_prompt"),
        )
        conv_id = f"conv-no-tf-{tmp_path.parent.name}-{tmp_path.name}"
        for step_i, expected_calls in ((1, 1), (3, 0), (5, 0)):
            stdin_obj = {
                "conversationId": conv_id,
                "cwd": "/work/agent-common",
                "stepIdx": step_i,
                "lastUserInput": "<USER_REQUEST>排查连接超时问题</USER_REQUEST>",
            }
            out_buf = io.StringIO()
            with (
                patch("sys.stdin", io.StringIO(json.dumps(stdin_obj))),
                patch("team_memory.hooks.core.daemon_http.httpx.post", return_value=mock_pre) as m_post,
                patch("sys.stdout", out_buf),
            ):
                pre_inv_main()
            assert m_post.call_count == expected_calls


