"""Tests for invalid project guards, probe #7, /hooks/archive observer shield, and SQLite slimming."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from team_memory.daemon.buffers.sqlite_maintenance import (
    SqliteMaintenancePolicy,
    run_sqlite_maintenance,
)
from team_memory.daemon.observe.status_monitor import (
    _inspect_local_sqlite,
    collect_status_snapshot,
    render_status_plain,
)
from team_memory.daemon.refinement.session_archiver import resolve_archive_project
from team_memory.daemon.runtime.config import DaemonConfig
from team_memory.daemon.runtime.routes.hooks import router as hooks_router
from team_memory.project_resolver import canonicalize_project_name, is_valid_project_name, resolve_alias
from team_memory.services.analysis.observability import (
    _collect_quality_probes,
    evaluate_quality_probes,
)
from team_memory.services.memory.ops.recall import _infer_recall_project
from team_memory.services.search.search_orchestrator import resolve_fallback_projects
from team_memory.storage.archive_repository import _archive_visible_to_viewer, _project_value
from team_memory.utils.project import normalize_project_name
from team_memory.utils.project import resolve_project as resolve_effective_project
from team_memory.web import app as web_app_mod


def _iso_hours_ago(hours: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()


class TestInvalidProjectGuards:
    def test_project_validators_reject_brackets_and_keep_wildcards(self, monkeypatch) -> None:
        assert is_valid_project_name("[") is False
        assert is_valid_project_name("[]") is False
        assert is_valid_project_name("{bad}") is False
        assert is_valid_project_name("") is False
        assert is_valid_project_name("*") is True
        assert is_valid_project_name("all") is True
        assert is_valid_project_name("mobile-sdk-android") is True

        assert canonicalize_project_name("[") == ""
        assert canonicalize_project_name("[]") == ""
        assert canonicalize_project_name("*") == "*"
        assert canonicalize_project_name("org/mobile-sdk-ios") == "mobile_sdk_ios"
        assert resolve_alias("[") == ""
        assert resolve_alias("*") == "*"

        assert normalize_project_name("[") == ""
        assert normalize_project_name("*") == "*"

        monkeypatch.setenv("TEAM_MEMORY_PROJECT", "[")
        assert resolve_effective_project("[") == "default"
        assert web_app_mod._resolve_project("[") == "default"
        assert _project_value("[") == "default"
        assert resolve_fallback_projects("[", source="mcp") is None

    def test_infer_recall_and_archive_project_ignore_invalid_explicit(self) -> None:
        inferred = _infer_recall_project(
            "[",
            "default",
            query_text="mobile_sdk_android crash stack",
        )
        assert inferred == "mobile_sdk_android"

        arch_proj = resolve_archive_project(
            explicit_project="[",
            repo_root="",
            cwd="/tmp/worktrees/sample_service/wt-1",
            workspace_roots=[],
            messages=[{"role": "user", "content": "fix bug"}],
            tool_observations=[],
            title="Fix service bug",
            sticky_project="",
            config=DaemonConfig(),
        )
        assert arch_proj == "sample_service"


class TestInvalidProjectQualityProbe:
    def test_evaluate_quality_probes_flags_invalid_project_records(self) -> None:
        clean = {
            "rule_batch_inflation_count": 0,
            "duplicate_negative_exps": 0,
            "counter_drift_exps": 0,
            "hollow_cards_7d": 0,
            "noise_leakage_7d": 0,
            "orphan_drafts_2h": 0,
            "invalid_project_records": 0,
        }
        st_ok, alerts_ok = evaluate_quality_probes(clean)
        assert st_ok == "green"
        assert alerts_ok == []
        assert clean["reason"] == "7项数据不变式全部通过"

        dirty = {**clean, "invalid_project_records": 14}
        st_bad, alerts_bad = evaluate_quality_probes(dirty)
        assert st_bad == "yellow"
        assert len(alerts_bad) == 1
        assert "非法项目名污染: 14" in alerts_bad[0]["message"]

    @pytest.mark.asyncio
    async def test_collect_quality_probes_populates_invalid_project_samples(self) -> None:
        session = AsyncMock()
        zero_row = MagicMock()
        zero_row.fetchone.return_value = (0,)
        zero_row.fetchall.return_value = []

        inv_cnt = MagicMock()
        inv_cnt.fetchone.return_value = (2,)
        inv_samples = MagicMock()
        inv_samples.fetchall.return_value = [
            ("experiences", "9ab89c5f-8c7b-4cac-9ae0-6447ae8d8b06", "[", "Sample SDK Card"),
            ("archives", "60dc8a55-585a-4540-b760-08c27d569de2", "[", "Sample Archive"),
        ]
        # Probes 1(rows,cnt), 2(rows,cnt), 3(cnt), 4(cnt), 5(cnt), 6(cnt), 7(cnt,samples)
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
        assert probes["samples"]["invalid_project_records"][0]["project"] == "["
        assert probes["samples"]["invalid_project_records"][0]["record_id"] == "9ab89c5f"


class TestHookArchiveObserverShield:
    def _build_client(self, buf_users: list[str] | None = None) -> tuple[TestClient, MagicMock]:
        app = FastAPI()
        app.include_router(hooks_router)
        buf = MagicMock()
        buf.get_user_messages = AsyncMock(return_value=buf_users or [])
        app.state.buf = buf
        app.state.config = DaemonConfig()
        app.state.sink = MagicMock()
        app.state.payload_capture = None
        app.state.metrics = None
        return TestClient(app), buf

    def test_hook_archive_blocks_paseo_hub_and_observatory_prompts(self) -> None:
        client, _ = self._build_client()
        with patch(
            "team_memory.daemon.refinement.session_archiver.process_session_archive",
            new_callable=AsyncMock,
        ) as mock_proc:
            r1 = client.post(
                "/hooks/archive",
                json={
                    "conversation_id": "1af01dd1-0000",
                    "title": "【PASEO-HUB-v1 | 5f92133a | 仅覆盖下文所有通知与退出路径】",
                    "messages": [{"role": "user", "content": "【PASEO-HUB-v1 | 5f92133a】\n巡检"}],
                },
            )
            assert r1.status_code == 200
            assert r1.json()["status"] == "ignored_observer"
            assert r1.json()["experience_queued"] is False
            assert r1.json()["archive_queued"] is False

            r2 = client.post(
                "/hooks/archive",
                json={
                    "conversation_id": "47a351aa-0000",
                    "title": "普通标题",
                    "messages": [
                        {
                            "role": "user",
                            "content": "你是 Agent Observatory 的执行轨迹分析员。请分析轨迹。",
                        }
                    ],
                },
            )
            assert r2.status_code == 200
            assert r2.json()["status"] == "ignored_observer"
            mock_proc.assert_not_awaited()

    def test_hook_archive_blocks_buffered_observer_when_messages_omitted(self) -> None:
        client, _ = self._build_client(buf_users=["【PASEO-HUB-v1 | abc】 scheduled check"])
        with patch(
            "team_memory.daemon.refinement.session_archiver.process_session_archive",
            new_callable=AsyncMock,
        ) as mock_proc:
            resp = client.post("/hooks/archive", json={"conversation_id": "59dd5b13"})
            assert resp.status_code == 200
            assert resp.json()["status"] == "ignored_observer"
            mock_proc.assert_not_awaited()

    def test_soft_deleted_archive_hidden_even_from_admin_and_creator(self) -> None:
        deleted_arch = SimpleNamespace(status="deleted", created_by="admin", project="team_memory")
        assert _archive_visible_to_viewer(deleted_arch, "admin", "team_memory", viewer_role="admin") is False
        assert _archive_visible_to_viewer(deleted_arch, "admin", "team_memory", viewer_role="member") is False


class TestSqliteSlimmingAndTotalSize:
    def test_slims_72h_terminal_payloads_and_expires_24h_empty_active(self, tmp_path: Path) -> None:
        db_path = tmp_path / "drafts.db"
        cap_path = tmp_path / "drafts_capture.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                project TEXT NOT NULL DEFAULT 'default',
                status TEXT DEFAULT 'active',
                created_at TIMESTAMP,
                updated_at TIMESTAMP
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP
            );
            CREATE TABLE tool_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                command_summary TEXT DEFAULT '',
                target_files TEXT DEFAULT '[]',
                exit_code INTEGER,
                error_excerpt TEXT DEFAULT '',
                succeeded INTEGER DEFAULT 1,
                created_at TIMESTAMP
            );
            """
        )
        conn.executemany(
            "INSERT INTO sessions VALUES (?, 'sample_proj', ?, ?, ?)",
            [
                ("s-pub-96h", "published", _iso_hours_ago(100), _iso_hours_ago(96)),
                ("s-skip-80h", "skipped", _iso_hours_ago(85), _iso_hours_ago(80)),
                ("s-pub-12h", "published", _iso_hours_ago(12), _iso_hours_ago(12)),
                ("s-act-msg", "active", _iso_hours_ago(96), _iso_hours_ago(96)),
                ("s-act-empty-30h", "active", _iso_hours_ago(30), _iso_hours_ago(30)),
                ("s-act-empty-2h", "active", _iso_hours_ago(2), _iso_hours_ago(2)),
            ],
        )
        big_blob = "P" * (120 * 1024)
        for sid in ("s-pub-96h", "s-skip-80h", "s-pub-12h", "s-act-msg"):
            conn.execute(
                "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
                (sid, big_blob, _iso_hours_ago(10)),
            )
            conn.execute(
                "INSERT INTO tool_observations (session_id, tool_name, command_summary, target_files, error_excerpt, created_at) "
                "VALUES (?, 'bash', ?, ?, ?, ?)",
                (sid, "cmd " * 200, '["a.py"]', "err " * 200, _iso_hours_ago(10)),
            )
        conn.commit()
        conn.close()

        cap = sqlite3.connect(str(cap_path))
        cap.execute("CREATE TABLE raw_payloads (id INTEGER PRIMARY KEY, endpoint TEXT, source TEXT, payload_json TEXT, created_at TIMESTAMP)")
        cap.execute("INSERT INTO raw_payloads VALUES (1, '/hooks/before_prompt', 'cli', ?, ?)", ("C" * 5000, _iso_hours_ago(1)))
        cap.commit()
        cap.close()

        policy = SqliteMaintenancePolicy(vacuum_min_free_bytes=64 * 1024)
        dry = run_sqlite_maintenance(db_path, capture_db_path=cap_path, policy=policy, dry_run=True, state_file=None)
        assert dry["drafts_db"]["slimmed"]["messages"] == 2
        assert dry["drafts_db"]["slimmed"]["tool_observations"] == 2
        assert dry["drafts_db"]["expired_empty_sessions"] == 1

        res = run_sqlite_maintenance(
            db_path,
            capture_db_path=cap_path,
            policy=policy,
            force_vacuum=False,
            dry_run=False,
            state_file=tmp_path / "state.json",
        )
        assert res["drafts_db"]["vacuumed"] is True
        assert res["drafts_db"]["size_after"]["total_bytes"] < res["drafts_db"]["size_before"]["total_bytes"]

        chk = sqlite3.connect(str(db_path))
        statuses = dict(chk.execute("SELECT id, status FROM sessions").fetchall())
        assert statuses["s-pub-96h"] == "published"  # metadata row preserved against re-entry!
        assert statuses["s-skip-80h"] == "skipped"
        assert statuses["s-act-empty-30h"] == "expired"
        assert statuses["s-act-empty-2h"] == "active"

        msg_lens = dict(chk.execute("SELECT session_id, length(content) FROM messages").fetchall())
        assert msg_lens["s-pub-96h"] == 0
        assert msg_lens["s-skip-80h"] == 0
        assert msg_lens["s-pub-12h"] == len(big_blob)
        assert msg_lens["s-act-msg"] == len(big_blob)
        chk.close()

        info = _inspect_local_sqlite(str(db_path), str(cap_path))
        assert info["total_sqlite_bytes"] > 0
        plain = render_status_plain(
            {
                "overall_status": "healthy",
                "anomalies": [],
                "core_server": {"reachable": True, "status": "healthy", "checks": {}},
                "daemon": {"reachable": True, "refinement_worker": {"healthy": True}},
                "pipeline_local": info,
                "knowledge_base": {"reachable": True, "experiences": {}, "knowledge_graph": {}, "search_telemetry": {}},
            }
        )
        assert f"SQLite={info['total_sqlite_size_mb']:.2f} MB" in plain
        assert "capture=" in plain

    @pytest.mark.asyncio
    async def test_status_snapshot_flags_sqlite_over_50mb(self, tmp_path: Path) -> None:
        db_path = tmp_path / "drafts.db"
        sqlite3.connect(str(db_path)).close()
        with (
            patch(
                "team_memory.daemon.observe.status_monitor._probe_web_health",
                new=AsyncMock(return_value={"reachable": True, "status": "healthy", "checks": {}}),
            ),
            patch(
                "team_memory.daemon.observe.status_monitor._probe_daemon_status",
                new=AsyncMock(return_value={"reachable": True, "status": "running", "refinement_worker": {"healthy": True}}),
            ),
            patch(
                "team_memory.daemon.observe.status_monitor._inspect_postgres_knowledge",
                new=AsyncMock(return_value={"reachable": True, "experiences": {}, "knowledge_graph": {}, "search_telemetry": {}}),
            ),
            patch(
                "team_memory.daemon.observe.status_monitor.collectors._inspect_local_sqlite",
                return_value={"db_exists": True, "total_sqlite_size_mb": 51.91, "pending_queue": {"failed": 0}},
            ),
        ):
            snap = await collect_status_snapshot(db_path=str(db_path))
            assert snap["overall_status"] == "degraded"
            assert any("51.91 MB exceeds 50 MB" in a for a in snap["anomalies"])


def test_evaluate_quality_probes_hook_delivery_red_yellow_green() -> None:
    base = {
        "rule_batch_inflation_count": 0,
        "duplicate_negative_exps": 0,
        "counter_drift_exps": 0,
        "hollow_cards_7d": 0,
        "noise_leakage_7d": 0,
        "orphan_drafts_2h": 0,
        "invalid_project_records": 0,
    }
    ok = {**base, "hook_delivery_24h": {"sessions_24h": 10, "l0_sessions": 9, "l1_sessions": 6, "l0_rate": 0.9, "l1_rate": 0.6}}
    st, alerts = evaluate_quality_probes(ok)
    assert st == "green" and not alerts
    assert "8项不变式全绿" in ok["reason"] and "L0 90%" in ok["reason"] and "L1 60%" in ok["reason"]

    warn = {**base, "hook_delivery_24h": {"sessions_24h": 10, "l0_sessions": 7, "l1_sessions": 2, "l0_rate": 0.7, "l1_rate": 0.2}}
    st_w, alerts_w = evaluate_quality_probes(warn)
    assert st_w == "yellow" and any("Hook端侧交付偏低" in a["message"] for a in alerts_w)

    bad = {**base, "hook_delivery_24h": {"sessions_24h": 10, "l0_sessions": 5, "l1_sessions": 0, "l0_rate": 0.5, "l1_rate": 0.0}}
    st_b, alerts_b = evaluate_quality_probes(bad)
    assert st_b == "red" and any("Hook端侧交付断裂" in a["message"] for a in alerts_b)


def test_collect_hook_delivery_probe_scans_and_excludes_helpers(tmp_path) -> None:
    from team_memory.services.analysis.observability import collect_hook_delivery_probe

    # 1. Real session with L0 + L1
    s1 = tmp_path / "sess-1" / ".system_generated" / "logs"
    s1.mkdir(parents=True)
    (s1 / "transcript.jsonl").write_text(
        '{"type":"SYSTEM_MESSAGE","content":"[TM L0 Manifest | project=inapp_all]"}\n'
        '{"type":"USER_INPUT","content":"排查 Android SDK 超时"}\n'
        '{"type":"SYSTEM_MESSAGE","content":"The following system message was injected by a PreInvocation hook:\\n[TM L1 Context]"}\n',
        encoding="utf-8",
    )
    # 2. Real session with L0 only (L1 dropped)
    s2 = tmp_path / "sess-2" / ".system_generated" / "logs"
    s2.mkdir(parents=True)
    (s2 / "transcript.jsonl").write_text(
        '{"type":"SYSTEM_MESSAGE","content":"[TM L0 Manifest]"}\n'
        '{"type":"USER_INPUT","content":"排查 iOS 崩溃"}\n',
        encoding="utf-8",
    )
    # 3. Title helper session (must be excluded)
    s3 = tmp_path / "sess-3" / ".system_generated" / "logs"
    s3.mkdir(parents=True)
    (s3 / "transcript.jsonl").write_text(
        '{"type":"USER_INPUT","content":"Generate a concise, specific task title from prompt"}\n',
        encoding="utf-8",
    )

    res = collect_hook_delivery_probe(hours=24, brain_root=tmp_path)
    assert res["sessions_24h"] == 2
    assert res["l0_sessions"] == 2
    assert res["l1_sessions"] == 1
    assert res["l0_rate"] == 1.0
    assert res["l1_rate"] == 0.5
