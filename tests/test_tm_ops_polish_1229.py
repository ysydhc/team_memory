"""Regression tests for 2026-12-29 TeamMemory ops hardening (4 improvements):
1. Makefile daemon-start launchctl print/kickstart/bootstrap + healthcheck.sh real POST /embeddings probe (catches 401).
2. Janitor periodic & run_all idempotent missing-embedding backfill for experiences and archives.
3. Unilateral (>7d, 0 assistant) active session expiry -> 'expired' + >7d stale archive draft safe cleanup.
4. 32-char hex project normalization at recall/log entry + gate/sentinel query noise filtering.
"""

from __future__ import annotations

import asyncio
import http.server
import json
import subprocess
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from team_memory.config.janitor import JanitorConfig
from team_memory.daemon.buffers.conversation_buffer import ConversationBuffer
from team_memory.daemon.buffers.sqlite_maintenance import (
    SqliteMaintenancePolicy,
    run_sqlite_maintenance,
)
from team_memory.daemon.refinement.pipeline import _resolve_project_with_meta
from team_memory.daemon.runtime.config import DaemonConfig
from team_memory.project_resolver import resolve_multi_root_project, sanitize_project_name
from team_memory.server import _resolve_project as server_resolve_project
from team_memory.services.maintenance.janitor import MemoryJanitor
from team_memory.services.maintenance.janitor_scheduler import JanitorScheduler
from team_memory.services.memory.memory_operations import write_search_log
from team_memory.services.search.search_log_writer import SearchLogWriter
from team_memory.utils.query_noise import NoiseReason, classify_noise_rule

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestMakefileAndHealthcheckProbe:
    """Improvement 1: Makefile daemon-start launchd safety & real POST /embeddings probe."""

    def test_makefile_daemon_start_uses_launchctl_print_kickstart_bootstrap(self) -> None:
        makefile_text = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        start_idx = makefile_text.index("daemon-start:")
        stop_idx = makefile_text.index("daemon-stop:")
        section = makefile_text[start_idx:stop_idx]

        assert 'launchctl print "gui/$$UID_NUM/com.teammemory.daemon"' in section
        assert 'launchctl kickstart -k "gui/$$UID_NUM/com.teammemory.daemon"' in section
        assert 'launchctl bootstrap "gui/$$UID_NUM"' in section

    def test_healthcheck_script_uses_post_embeddings_and_catches_401(self) -> None:
        script_text = (REPO_ROOT / "scripts" / "healthcheck.sh").read_text(encoding="utf-8")
        assert "/embeddings" in script_text
        assert "-X POST" in script_text
        assert "401" in script_text
        assert 'MODELS_URL="${EMB_BASE_URL%/}/models"' not in script_text

        # Spin up a tiny local HTTP stub to verify POST /embeddings catches 401 vs passes 200
        status_box = {"code": 401}

        class _StubHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"data":[{"id":"stub-model"}]}')

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                code = status_box["code"]
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if code == 200:
                    self.wfile.write(b'{"data":[{"embedding":[0.1,0.2,0.3]}]}')
                else:
                    self.wfile.write(b'{"error":"Invalid API key"}')

            def log_message(self, format, *args):  # noqa: A002
                return

        server = http.server.HTTPServer(("127.0.0.1", 0), _StubHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # Extract and run the exact non-ollama Embedding probe block from healthcheck.sh
            start_marker = "# 2. Embedding provider/model health"
            end_marker = "# 3. Redis (optional)"
            probe_block = script_text[script_text.index(start_marker) : script_text.index(end_marker)]

            def _run_probe(code: int) -> subprocess.CompletedProcess[str]:
                status_box["code"] = code
                cmd = (
                    f'EMB_PROVIDER=openai EMB_BASE_URL="http://127.0.0.1:{port}/v1" '
                    f'EMB_MODEL=stub-model EMB_API_KEY=sk-test-placeholder _TM_PYTHON=python3 FAILURES=0\n'
                    f"{probe_block}\n"
                    f"exit $FAILURES\n"
                )
                return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False)

            res_401 = _run_probe(401)
            assert res_401.returncode == 1
            assert "FAIL" in res_401.stdout
            assert "401" in res_401.stdout

            res_200 = _run_probe(200)
            assert res_200.returncode == 0
            assert "OK" in res_200.stdout
            assert "POST /embeddings" in res_200.stdout
        finally:
            server.shutdown()
            server.server_close()


class TestJanitorMissingEmbeddingBackfill:
    """Improvement 2: Idempotent missing-embedding backfill in Janitor & JanitorScheduler."""

    @pytest.mark.asyncio
    async def test_backfill_missing_embeddings_updates_experiences_and_archives(self) -> None:
        exp_ok = MagicMock(
            id=uuid.uuid4(),
            title="Fix flaky test",
            description="Race in sqlite",
            solution="Use write lock",
            tags=["sqlite", "async"],
            embedding=None,
            updated_at=None,
        )
        exp_err = MagicMock(
            id=uuid.uuid4(),
            title="Transient error card",
            description="desc",
            solution="sol",
            tags=[],
            embedding=None,
            updated_at=None,
        )
        arch_ok = MagicMock(
            id=uuid.uuid4(),
            title="Architecture Archive",
            overview="High level summary",
            solution_doc="Full solution doc content",
            embedding=None,
            updated_at=None,
        )

        provider = AsyncMock()
        provider.encode_single = AsyncMock(
            side_effect=[
                [0.1, 0.2, 0.3],
                RuntimeError("upstream 429"),
                [0.4, 0.5, 0.6],
            ]
        )

        janitor = MemoryJanitor(
            db_url="sqlite+aiosqlite://",
            config=JanitorConfig(embedding_backfill_batch_limit=20),
            embedding_provider=provider,
        )

        res_exps = MagicMock()
        res_exps.scalars.return_value.all.return_value = [exp_ok, exp_err]
        res_archs = MagicMock()
        res_archs.scalars.return_value.all.return_value = [arch_ok]

        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(side_effect=[res_exps, res_archs])
        mock_session.commit = AsyncMock()

        @asynccontextmanager
        async def _fake_session():
            yield mock_session

        janitor._session = _fake_session

        result = await janitor.backfill_missing_embeddings()

        assert result["experiences_found"] == 2
        assert result["experiences_backfilled"] == 1
        assert result["experiences_failed"] == 1
        assert result["archives_found"] == 1
        assert result["archives_backfilled"] == 1
        assert result["archives_failed"] == 0
        assert result["total_backfilled"] == 2
        assert result["limit"] == 20
        assert exp_ok.embedding == [0.1, 0.2, 0.3]
        assert exp_err.embedding is None
        assert arch_ok.embedding == [0.4, 0.5, 0.6]
        mock_session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_backfill_missing_embeddings_noop_when_all_present(self) -> None:
        janitor = MemoryJanitor(db_url="sqlite+aiosqlite://", config=JanitorConfig())
        empty_res = MagicMock()
        empty_res.scalars.return_value.all.return_value = []
        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(return_value=empty_res)
        mock_session.commit = AsyncMock()

        @asynccontextmanager
        async def _fake_session():
            yield mock_session

        janitor._session = _fake_session

        with patch("team_memory.embedding.factory.create_embedding_provider") as mock_factory:
            result = await janitor.backfill_missing_embeddings()

        assert result["total_backfilled"] == 0
        mock_factory.assert_not_called()
        mock_session.commit.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_scheduler_runs_periodic_embedding_backfill_loop(self) -> None:
        mock_janitor = AsyncMock()
        mock_janitor.run_all = AsyncMock(return_value={"operations": {}})
        mock_janitor.backfill_missing_embeddings = AsyncMock(
            return_value={"total_backfilled": 1, "experiences_backfilled": 1, "archives_backfilled": 0}
        )
        cfg = JanitorConfig(
            interval_hours=24,
            embedding_backfill_enabled=True,
            embedding_backfill_interval_minutes=0.001,  # 60ms
        )
        scheduler = JanitorScheduler(mock_janitor, cfg)
        await scheduler.start()
        try:
            await asyncio.sleep(0.15)
        finally:
            await scheduler.stop()

        assert mock_janitor.backfill_missing_embeddings.await_count >= 1
        assert scheduler._backfill_task is None


class TestZombieSessionsAndStaleArchiveDrafts:
    """Improvement 3: >7d 0-assistant unilateral active sessions -> expired & >7d archive draft cleanup."""

    @pytest.mark.asyncio
    async def test_unilateral_active_session_expires_to_expired_status(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "drafts.db")
        old_ts = (datetime.now(timezone.utc) - timedelta(days=8)).isoformat()
        recent_ts = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()

        async with ConversationBuffer(db_path) as buf:
            await buf.add_message("zombie-unilateral", "user", "unfinished prompt", project="mobile_sdk_ios")
            await buf._db.execute(
                "UPDATE sessions SET created_at=?, updated_at=?, refined_payload=? WHERE id=?",
                (old_ts, old_ts, json.dumps({"stale": True}), "zombie-unilateral"),
            )
            await buf.add_message("young-unilateral", "user", "recent prompt", project="mobile_sdk_ios")
            await buf._db.execute(
                "UPDATE sessions SET created_at=?, updated_at=? WHERE id=?",
                (recent_ts, recent_ts, "young-unilateral"),
            )
            await buf.add_message("replied-old", "user", "q", project="mobile_sdk_ios")
            await buf.add_message("replied-old", "assistant", "a", project="mobile_sdk_ios")
            await buf._db.execute(
                "UPDATE sessions SET created_at=?, updated_at=? WHERE id=?",
                (old_ts, old_ts, "replied-old"),
            )
            await buf._db.commit()

            count = await buf.expire_zombie_active_sessions(max_age_days=7)
            assert count == 1

            z = await buf.get_session("zombie-unilateral")
            assert z is not None and z["status"] == "expired"
            assert z["refined_payload"] is None
            assert (await buf.get_session("young-unilateral"))["status"] == "active"
            assert (await buf.get_session("replied-old"))["status"] == "active"

        # Defense-in-depth in run_sqlite_maintenance also expires >7d 0-assistant sessions
        async with ConversationBuffer(db_path) as buf:
            await buf.add_message("zombie-maint", "user", "no reply", project="mobile_sdk_ios")
            await buf._db.execute(
                "UPDATE sessions SET created_at=?, updated_at=? WHERE id=?",
                (old_ts, old_ts, "zombie-maint"),
            )
            await buf._db.commit()

        maint = run_sqlite_maintenance(
            db_path,
            policy=SqliteMaintenancePolicy(zombie_active_retention_days=7),
            state_file=tmp_path / "maint_state.json",
        )
        assert maint["drafts_db"]["expired_zombie_sessions"] == 1
        async with ConversationBuffer(db_path) as buf:
            assert (await buf.get_session("zombie-maint"))["status"] == "expired"

    @pytest.mark.asyncio
    async def test_maintain_archives_handles_stale_stub_null_and_complete_drafts(self) -> None:
        now = datetime.now(timezone.utc)
        old_naive = (now - timedelta(days=9)).replace(tzinfo=None)

        stub_null_doc = MagicMock(
            id="arch-stub-null",
            title="Stale Empty Draft",
            project="inapp_all",
            content_type="session_archive",
            status="draft",
            solution_doc=None,
            overview=None,
            embedding=None,
            created_at=old_naive,
            updated_at=old_naive,
        )
        stub_placeholder = MagicMock(
            id="arch-stub-title",
            title="Draft deadbeef",
            project="inapp_all",
            content_type="session_archive",
            status="draft",
            solution_doc="X" * 300,
            overview="",
            embedding=None,
            created_at=now - timedelta(days=8),
            updated_at=now - timedelta(days=8),
        )
        complete_stale = MagicMock(
            id="arch-complete-old",
            title="Complete Stale Session Archive",
            project="inapp_all",
            content_type="session_archive",
            status="draft",
            solution_doc="Detailed technical analysis and verified migration plan. " * 6,
            overview="",
            embedding=[1.0, 0.0],
            created_at=now - timedelta(days=8),
            updated_at=now - timedelta(days=8),
        )
        fresh_draft = MagicMock(
            id="arch-fresh",
            title="Fresh Recent Draft",
            project="inapp_all",
            content_type="session_archive",
            status="draft",
            solution_doc="short wip",
            overview="",
            embedding=None,
            created_at=now - timedelta(days=2),
            updated_at=now - timedelta(days=2),
        )

        janitor = MemoryJanitor(db_url="sqlite+aiosqlite://", config=JanitorConfig())
        res_archives = MagicMock()
        res_archives.scalars.return_value.all.return_value = [
            stub_null_doc,
            stub_placeholder,
            complete_stale,
            fresh_draft,
        ]
        res_links = MagicMock()
        res_links.scalars.return_value.all.return_value = []

        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(side_effect=[res_archives, res_links])
        mock_session.commit = AsyncMock()
        mock_session.flush = AsyncMock()
        mock_session.delete = AsyncMock()

        @asynccontextmanager
        async def _fake_session():
            yield mock_session

        janitor._session = _fake_session
        result = await janitor.maintain_archives()

        assert stub_null_doc.status == "deleted"
        assert stub_placeholder.status == "deleted"
        assert complete_stale.status == "published"
        assert complete_stale.overview != ""
        assert fresh_draft.status == "draft"
        assert result["purged_stub_draft_count"] == 2
        assert result["expired_draft_count"] == 2
        assert result["promoted_draft_count"] == 1
        mock_session.delete.assert_not_awaited()


class TestHexProjectNormalizationAndSentinelNoise:
    """Improvement 4: Block 32-char hex projects at recall/log entry & filter gate/sentinel queries."""

    def test_hex_project_sanitized_in_resolver_server_and_pipeline(self) -> None:
        hex32 = "5b23058b26bd09095569387d6ca67a42"
        hex24 = "0123456789abcdef01234567"

        assert sanitize_project_name(hex32) == "default"
        assert sanitize_project_name(hex24, fallback="*") == "*"
        assert sanitize_project_name("mobile-sdk-android") == "mobile_sdk_android"
        assert sanitize_project_name("*") == "*"

        # server._resolve_project must NEVER leak raw 32-char hex back to callers
        with patch("team_memory.server._inferred_project", "team_memory"):
            assert server_resolve_project(hex32) == "team_memory"
        with patch("team_memory.server._inferred_project", hex32):
            assert server_resolve_project(hex32) == "default"
            assert server_resolve_project(None) is None

        # resolve_multi_root_project ignores hex config_project / sticky_project
        proj, _ = resolve_multi_root_project(
            workspace_roots=["/Users/alice_dev/Work/mobile-sdk-ios"],
            config_project=hex32,
            sticky_project=hex32,
        )
        assert proj != hex32 and proj != ""

        # daemon pipeline ignores stale hex sticky_project
        pipe_proj, _ = _resolve_project_with_meta(
            workspace_roots=[],
            config=DaemonConfig(),
            sticky_project=hex32,
        )
        assert pipe_proj is None

    @pytest.mark.asyncio
    async def test_search_log_writers_sanitize_hex_project(self) -> None:
        hex32 = "5b23058b26bd09095569387d6ca67a42"

        # 1. memory_operations.write_search_log
        mock_repo = MagicMock()
        mock_log = MagicMock(id=uuid.uuid4())
        mock_repo.create = AsyncMock(return_value=mock_log)
        mock_session = AsyncMock()
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__.return_value = mock_session
        mock_ctx.__aexit__.return_value = False

        with (
            patch("team_memory.services.memory.memory_operations.get_session", return_value=mock_ctx),
            patch("team_memory.services.memory.memory_operations.SearchLogRepository", return_value=mock_repo),
        ):
            log_id = await write_search_log(
                db_url="postgresql+asyncpg://localhost/test",
                query="test recall query",
                project=hex32,
                source="mcp",
            )
        assert log_id == str(mock_log.id)
        assert mock_repo.create.await_args.kwargs["project"] == "default"

        # 2. SearchLogWriter.log_search
        conn = AsyncMock()
        acquire_ctx = AsyncMock()
        acquire_ctx.__aenter__.return_value = conn
        acquire_ctx.__aexit__.return_value = False
        pool = MagicMock()
        pool.acquire.return_value = acquire_ctx
        pool._closed = False

        writer = SearchLogWriter(dsn="postgresql://localhost/test")
        writer._pool = pool
        await writer.log_search(query="daemon search query", project=hex32, source="daemon")
        exec_args = conn.execute.await_args.args
        assert exec_args[3] == "default"

    @pytest.mark.parametrize(
        "prompt",
        [
            "sdk-fast-check failed on <TMP_PATH>",
            "sdk-fast-check failed on /Users/alice_dev/Work/worktrees/wt-1/Foo.m",
            "codex-review 返回退出码 1（124=超时）；完整日志路径见上方 stderr",
            "无效的 --card 格式: 'adx--559'（应为 <space>-<seq>，如 adx-sdk-559）",
            "Android APK symbol missing nonexistent_symbol_xyz stale binary",
            "iCafe 卡片核验未通过 (adx-sdk-999999): not found",
            "adx--559",
            "nonexistent_symbol_xyz",
            "adx-sdk-999999",
        ],
    )
    def test_gate_and_sentinel_queries_classified_as_noise(self, prompt: str) -> None:
        assert classify_noise_rule(prompt) is NoiseReason.RULE

    @pytest.mark.parametrize(
        "prompt",
        [
            "为什么 sdk-fast-check 校验在 Xcode 16 下报 header 缺失？",
            "adx-sdk-559 的可玩广告首帧曝光逻辑怎么实现的？",
            "如何排查 codex-review 超时和网关限流问题",
        ],
    )
    def test_genuine_queries_not_false_positive_filtered(self, prompt: str) -> None:
        assert classify_noise_rule(prompt) is None
