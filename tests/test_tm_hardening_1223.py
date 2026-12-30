"""Regression tests for 2026-12-23 TeamMemory hardening:
1. P0 Daemon SQLite concurrency stress & rollback on cancellation/error.
2. P1 Watchdog degraded circuit-breaker restart after 2 consecutive cycles.
3. P1 Project name sanitization (24+ hex hash & home/users/username) + Probe 7.
4. P2 Ephemeral temp/worktree path normalization in retrieval queries & cache hit.
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from team_memory.daemon.buffers.conversation_buffer import ConversationBuffer
from team_memory.daemon.buffers.draft_buffer import DraftBuffer
from team_memory.daemon.buffers.pending_queue import PendingQueue
from team_memory.daemon.observe.metrics_collector import MetricsCollector
from team_memory.monitoring.alerting import LogChannel
from team_memory.monitoring.config import MonitoringConfig
from team_memory.monitoring.watchdog import ServiceWatchdog
from team_memory.project_resolver import (
    canonicalize_project_name,
    infer_project_name,
    is_valid_project_name,
    resolve_alias,
)
from team_memory.services.analysis.observability import _collect_quality_probes
from team_memory.services.search.cache import SearchCache
from team_memory.utils.query_noise import (
    classify_noise_rule,
    normalize_ephemeral_paths_in_query,
)


class TestSqliteConcurrencyHardening:
    """P0: Prevent main-loop SQLite self-deadlock and uncommitted WAL lock leaks."""

    @pytest.mark.asyncio
    async def test_concurrent_interleaved_writes_zero_database_locked(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "drafts.db")
        errors: list[BaseException] = []

        async with ConversationBuffer(db_path) as cbuf, DraftBuffer(db_path) as dbuf:
            # Verify PRAGMA settings on async connections
            cur = await cbuf._db.execute("PRAGMA busy_timeout")
            assert (await cur.fetchone())[0] == 15000
            cur = await cbuf._db.execute("PRAGMA journal_mode")
            assert str((await cur.fetchone())[0]).lower() == "wal"
            cur = await cbuf._db.execute("PRAGMA synchronous")
            assert int((await cur.fetchone())[0]) == 1  # NORMAL

            cur = await dbuf._db.execute("PRAGMA busy_timeout")
            assert (await cur.fetchone())[0] == 15000

            queue = PendingQueue(db_path)
            metrics = MetricsCollector(db_path)
            try:
                assert queue._db.execute("PRAGMA busy_timeout").fetchone()[0] == 15000
                assert metrics._db.execute("PRAGMA busy_timeout").fetchone()[0] == 15000

                async def obs_writer(worker_id: int) -> None:
                    try:
                        for i in range(15):
                            await cbuf.add_tool_observation(
                                f"sess-{worker_id}",
                                "run_command",
                                command_summary=f"cmd-{worker_id}-{i}",
                                target_files=[f"f{i}.py"],
                                exit_code=0,
                                project="team_memory",
                            )
                    except BaseException as exc:
                        errors.append(exc)

                async def msg_writer(worker_id: int) -> None:
                    try:
                        for i in range(15):
                            await cbuf.add_message(
                                f"sess-{worker_id}",
                                "user" if i % 2 == 0 else "assistant",
                                f"msg-{worker_id}-{i}",
                                project="team_memory",
                            )
                    except BaseException as exc:
                        errors.append(exc)

                async def queue_writer(worker_id: int) -> None:
                    try:
                        for i in range(15):
                            sid = f"q-sess-{worker_id}-{i}"
                            await asyncio.to_thread(
                                queue.enqueue,
                                "refine",
                                sid,
                                {"draft_id": sid, "content": f"body-{i}", "project": "team_memory"},
                            )
                            await asyncio.to_thread(queue.get_due_ops)
                            await asyncio.to_thread(queue.dequeue_by_session, sid)
                    except BaseException as exc:
                        errors.append(exc)

                async def metrics_writer(worker_id: int) -> None:
                    try:
                        for i in range(15):
                            await asyncio.to_thread(
                                metrics.record,
                                "hook_calls_total",
                                1.0,
                                {"worker": worker_id, "step": i},
                            )
                    except BaseException as exc:
                        errors.append(exc)

                async def draft_writer(worker_id: int) -> None:
                    try:
                        for i in range(10):
                            did = await dbuf.create_draft("team_memory", f"d-{worker_id}-{i}", f"fact-{i}")
                            await dbuf.mark_published(did)
                    except BaseException as exc:
                        errors.append(exc)

                tasks = []
                for w in range(4):
                    tasks.append(asyncio.create_task(obs_writer(w)))
                    tasks.append(asyncio.create_task(msg_writer(w)))
                    tasks.append(asyncio.create_task(queue_writer(w)))
                    tasks.append(asyncio.create_task(metrics_writer(w)))
                    tasks.append(asyncio.create_task(draft_writer(w)))

                await asyncio.gather(*tasks)

                assert errors == [], f"Unexpected SQLite concurrency errors: {errors!r}"
                assert await cbuf.count_messages("sess-0") == 15
                assert len(await cbuf.get_tool_observations("sess-0")) == 15
                assert queue.stats() == {"pending": 0, "retrying": 0, "failed": 0}
                assert metrics.summary(hours=1)["hook_calls_total"]
            finally:
                queue.close()
                metrics.close()

    @pytest.mark.asyncio
    async def test_write_tx_rolls_back_on_cancellation_and_error(self, tmp_path: Path) -> None:
        db_path = str(tmp_path / "rollback.db")
        async with ConversationBuffer(db_path) as cbuf:
            with pytest.raises(asyncio.CancelledError):
                async with cbuf._write_tx() as db:
                    await db.execute(
                        "INSERT INTO sessions (id, project, status) VALUES (?, ?, 'active')",
                        ("cancelled-sess", "team_memory"),
                    )
                    raise asyncio.CancelledError()

            # Transaction must be rolled back (row absent and connection unlocked)
            assert await cbuf.get_session("cancelled-sess") is None
            assert cbuf._db.in_transaction is False

            # Subsequent write from a separate sync connection must succeed immediately
            sync_conn = sqlite3.connect(db_path, timeout=2.0)
            try:
                sync_conn.execute(
                    "INSERT INTO sessions (id, project, status) VALUES (?, ?, 'active')",
                    ("after-cancel", "team_memory"),
                )
                sync_conn.commit()
            finally:
                sync_conn.close()

            assert await cbuf.get_session("after-cancel") is not None


class TestWatchdogDegradedRestart:
    """P1: Watchdog restarts daemon after 2 consecutive unhealthy refinement_worker cycles."""

    @pytest.mark.asyncio
    async def test_degraded_refinement_worker_triggers_restart_on_second_cycle(self, tmp_path: Path) -> None:
        state_file = tmp_path / "wd-state.json"
        log_file = tmp_path / "watchdog.log"
        cfg = MonitoringConfig(
            restart_allowed=True,
            watchdog_degraded_restart_cycles=2,
            watchdog_refinement_failure_threshold=20,
            watchdog_restart_cooldown=0,
            watchdog_log_file=str(log_file),
            restart_daemon_cmd="echo restarted",
        )

        web_resp = MagicMock(status_code=200)
        web_resp.json.return_value = {"status": "healthy", "checks": {"db": {"status": "ok"}}}
        daemon_degraded = MagicMock(status_code=200)
        daemon_degraded.json.return_value = {
            "status": "running",
            "refinement_worker": {
                "healthy": False,
                "fail_count": 90,
                "consecutive_failures": 56,
            },
            "maintenance": {"janitor_running": True, "auto_dream_running": True},
        }

        def make_client(d_resp):
            client = AsyncMock()
            client.get = AsyncMock(side_effect=lambda url, timeout=None: web_resp if "9111" in url else d_resp)
            client.aclose = AsyncMock()
            return client

        # Cycle 1: degraded count becomes 1, no restart yet
        wd1 = ServiceWatchdog(config=cfg, state_file=str(state_file))
        wd1._restart_service = AsyncMock(return_value=True)
        with patch("httpx.AsyncClient", return_value=make_client(daemon_degraded)):
            await wd1.run_once()
        assert wd1._services["daemon"].consecutive_degraded == 1
        wd1._restart_service.assert_not_awaited()

        # Cycle 2: persisted count loads as 1 -> increments to 2 -> triggers restart & resets to 0
        wd2 = ServiceWatchdog(config=cfg, state_file=str(state_file))
        wd2._restart_service = AsyncMock(return_value=True)
        with patch("httpx.AsyncClient", return_value=make_client(daemon_degraded)):
            await wd2.run_once()
        wd2._restart_service.assert_awaited_once()
        assert wd2._services["daemon"].consecutive_degraded == 0
        assert all(
            ch.log_file == str(log_file)
            for ch in wd2.alert_manager.channels
            if isinstance(ch, LogChannel)
        )
        assert log_file.exists()
        assert "degraded_restart" in log_file.read_text(encoding="utf-8")

    @pytest.mark.asyncio
    async def test_degraded_counter_resets_when_daemon_recovers(self, tmp_path: Path) -> None:
        state_file = tmp_path / "wd-recover.json"
        log_file = tmp_path / "watchdog-recover.log"
        cfg = MonitoringConfig(
            restart_allowed=True,
            watchdog_degraded_restart_cycles=2,
            watchdog_refinement_failure_threshold=20,
            watchdog_log_file=str(log_file),
        )
        web_resp = MagicMock(status_code=200)
        web_resp.json.return_value = {"status": "healthy", "checks": {}}
        daemon_bad = MagicMock(status_code=200)
        daemon_bad.json.return_value = {
            "refinement_worker": {"healthy": True, "fail_count": 20, "consecutive_failures": 20}
        }
        daemon_ok = MagicMock(status_code=200)
        daemon_ok.json.return_value = {
            "refinement_worker": {"healthy": True, "fail_count": 0, "consecutive_failures": 0}
        }

        def make_client(d_resp):
            client = AsyncMock()
            client.get = AsyncMock(side_effect=lambda url, timeout=None: web_resp if "9111" in url else d_resp)
            client.aclose = AsyncMock()
            return client

        wd1 = ServiceWatchdog(config=cfg, state_file=str(state_file))
        wd1._restart_service = AsyncMock(return_value=True)
        with patch("httpx.AsyncClient", return_value=make_client(daemon_bad)):
            await wd1.run_once()
        assert wd1._services["daemon"].consecutive_degraded == 1

        wd2 = ServiceWatchdog(config=cfg, state_file=str(state_file))
        wd2._restart_service = AsyncMock(return_value=True)
        with patch("httpx.AsyncClient", return_value=make_client(daemon_ok)):
            await wd2.run_once()
        assert wd2._services["daemon"].consecutive_degraded == 0
        wd2._restart_service.assert_not_awaited()
        assert all(
            ch.log_file == str(log_file)
            for ch in wd2.alert_manager.channels
            if isinstance(ch, LogChannel)
        )
        assert log_file.exists()
        assert "team-memory-daemon degraded" in log_file.read_text(encoding="utf-8")


class TestProjectNameSanitizationAndProbe7:
    """P1: Reject 24+ hex hash directories and generic home/user fallback names."""

    def test_rejects_hex_hashes_and_generic_home_names(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("USER", "alice_dev")

        for bad in (
            "46ae3e8b90d5fe0643b283e8722c9306",
            "5b23058b26bd09095569387d6ca67a42",
            "0123456789abcdef01234567",
            "home",
            "HOME",
            "users",
            "yeshouyou",
            "alice_dev",
            "/Users/alice_dev",
            "/tmp/46ae3e8b90d5fe0643b283e8722c9306",
        ):
            assert is_valid_project_name(bad) is False, f"Should reject {bad!r}"
            assert canonicalize_project_name(bad) == ""
            assert resolve_alias(bad) == ""

        for good in ("agent_common", "adx_sdk_android", "team_memory", "inapp_all", "*", "all"):
            assert is_valid_project_name(good) is True, f"Should accept {good!r}"

        # infer_project_name on a 32-char hex temp dir or home dir falls back to 'default'
        hash_dir = tmp_path / "46ae3e8b90d5fe0643b283e8722c9306"
        hash_dir.mkdir()
        assert infer_project_name(str(hash_dir)) == "default"

        home_dir = tmp_path / "home"
        home_dir.mkdir()
        assert infer_project_name(str(home_dir)) == "default"

    @pytest.mark.asyncio
    async def test_probe7_sql_checks_hex_hash_and_generic_home_dirs(self) -> None:
        session = AsyncMock()
        zero_row = MagicMock()
        zero_row.fetchone.return_value = (0,)
        zero_row.fetchall.return_value = []

        inv_cnt = MagicMock()
        inv_cnt.fetchone.return_value = (2,)
        inv_samples = MagicMock()
        inv_samples.fetchall.return_value = [
            ("experiences", "fbc31a42-f2c5-4706-a82c-2b3413a3ac4b", "46ae3e8b90d5fe0643b283e8722c9306", "Rust Hook"),
            ("experiences", "62cf8c08-5862-48a0-a6d4-4c10277b510f", "home", "GMA Adapter"),
        ]
        session.execute.side_effect = [
            zero_row,
            zero_row,
            zero_row,
            zero_row,
            zero_row,
            zero_row,
            zero_row,
            zero_row,
            inv_cnt,
            inv_samples,
        ]
        now = datetime.now(timezone.utc)
        probes = await _collect_quality_probes(session, now - timedelta(days=7))
        assert probes["invalid_project_records"] == 2
        # Verify Probe 7 SQL explicitly checks 24+ hex hash and generic dirs
        probe7_sql = str(session.execute.call_args_list[-2].args[0])
        assert "^[0-9a-f]{24,}$" in probe7_sql
        assert "'home'" in probe7_sql
        assert "'yeshouyou'" in probe7_sql


class TestEphemeralPathQueryNormalization:
    """P2: Normalize random temp/worktree paths so identical errors hit SearchCache."""

    def test_normalizes_tmp_var_folders_and_worktree_paths(self) -> None:
        q1 = "sdk-fast-check failed on /private/var/folders/sx/abc123/T/tmp_a/Foo.m"
        q2 = "sdk-fast-check failed on /private/var/folders/zz/def999/T/tmp_b/Bar.m"
        n1 = normalize_ephemeral_paths_in_query(q1)
        n2 = normalize_ephemeral_paths_in_query(q2)
        assert n1 == "sdk-fast-check failed on <TMP_PATH>"
        assert n1 == n2
        assert classify_noise_rule(n1) is not None  # filtered as gate noise since 2026-12-29

        w1 = "build failed in /Users/alice_dev/Work/worktrees/ticket-101/src/app.py and /tmp/run_123.log"
        w2 = "build failed in /Users/alice_dev/Work/worktrees/ticket-202/src/app.py and /tmp/run_999.log"
        assert normalize_ephemeral_paths_in_query(w1) == "build failed in <WORKTREE> and <TMP_PATH>"
        assert normalize_ephemeral_paths_in_query(w1) == normalize_ephemeral_paths_in_query(w2)
        assert classify_noise_rule(normalize_ephemeral_paths_in_query(w1)) is None

    @pytest.mark.asyncio
    async def test_search_cache_hits_across_different_ephemeral_paths(self) -> None:
        cache = SearchCache(max_size=16, ttl_seconds=60, enabled=True, backend="memory")
        q1 = "sdk-fast-check failed on /private/var/folders/sx/111/T/fileA.m"
        q2 = "sdk-fast-check failed on /private/var/folders/xy/222/T/fileB.m"

        assert cache._make_key(q1, project="agent_common") == cache._make_key(q2, project="agent_common")
        assert cache._make_embedding_key(q1) == cache._make_embedding_key(q2)

        sentinel = {"results": [{"id": "exp-1", "title": "clang fix"}]}
        await cache.put(q1, None, sentinel, project="agent_common")
        hit = await cache.get(q2, None, project="agent_common")
        assert hit == sentinel
