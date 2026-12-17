"""Unit tests for human-centric knowledge digest source aggregation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from team_memory.services.analysis.knowledge_digest import (
    build_emerging_pool,
    collect_drafts_insights,
    compute_human_worthiness_score,
    extract_cli_signature,
    load_state,
    load_topics_config,
    parse_mastered_items,
    route_experience_to_topics,
)


def test_human_worthiness_score_ranking():
    high = {
        "source": "auto_dream",
        "used_count": 5,
        "recall_count": 20,
        "quality_score": 90.0,
        "entities": ["BidRequest", "ad-exchange", "proto-schema", "Overlay"],
        "is_pinned": True,
        "negative_feedback_count": 0,
    }
    low = {
        "source": "auto_extract",
        "used_count": 0,
        "recall_count": 0,
        "quality_score": 30.0,
        "entities": [],
        "is_pinned": False,
        "negative_feedback_count": 2,
    }
    assert compute_human_worthiness_score(high) >= 0.85
    assert compute_human_worthiness_score(low) <= 0.20


def test_route_experience_to_topics():
    topics = [
        {
            "slug": "dev-machine-ops",
            "projects": ["infra_common", "workspace_hub"],
            "keywords": ["devbox", "worktree", "git-review", "k8s"],
        },
        {
            "slug": "ad-delivery-pipeline",
            "projects": ["ad_exchange", "mobile_sdk_android"],
            "keywords": ["bid", "竞价", "下发", "归因", "协议"],
        },
    ]

    # Project + keyword match
    exp1 = {
        "project": "infra-common",
        "title": "使用 use-worktree 隔离并发开发与代码评审推送规范",
        "description": "worktree 隔离",
        "solution": "运行 setup-worktree.sh",
        "tags": ["worktree", "git-review"],
        "entities": [],
    }
    res1 = route_experience_to_topics(exp1, topics)
    assert res1 and res1[0][0] == "dev-machine-ops"

    # Cross-project strong keyword match (>=2 keywords)
    exp2 = {
        "project": "other_project",
        "title": "广告竞价下发协议字段兼容处理",
        "description": "bid 请求协议解析",
        "solution": "检查归因上报",
        "tags": ["bid", "协议"],
        "entities": ["竞价"],
    }
    res2 = route_experience_to_topics(exp2, topics)
    assert res2 and res2[0][0] == "ad-delivery-pipeline"

    # Unmatched
    exp3 = {
        "project": "unrelated",
        "title": "修复键盘输入法皮肤字体颜色",
        "description": "rime theme",
        "solution": "修改 yaml",
        "tags": ["rime"],
        "entities": [],
    }
    assert route_experience_to_topics(exp3, topics) == []


def test_build_emerging_pool():
    unassigned = [
        {
            "id": f"id-{i}",
            "title": f"Rime squirrel tweak {i}",
            "project": "rime_opt",
            "tags": ["squirrel", "ime"],
            "entities": [],
            "worthiness_score": 0.6 + i * 0.05,
        }
        for i in range(4)
    ] + [
        {
            "id": "solo-1",
            "title": "One off note",
            "project": "misc",
            "tags": ["rare"],
            "entities": [],
            "worthiness_score": 0.5,
        }
    ]
    clusters = build_emerging_pool(unassigned, min_cluster_size=3)
    assert len(clusters) == 1
    assert clusters[0]["candidate_theme"] == "squirrel"
    assert clusters[0]["count"] == 4


def test_parse_mastered_items_and_state(tmp_path: Path):
    topics_dir = tmp_path / "topics"
    topics_dir.mkdir()
    (topics_dir / "dev-machine-ops.md").write_text(
        "# Dev Ops\n- [x] **Worktree 隔离流程**\n- [ ] GKE 日志取证\n- [X] Gerrit CR 门禁\n",
        encoding="utf-8",
    )
    mastered = parse_mastered_items(topics_dir)
    assert mastered == {
        "dev-machine-ops": ["**Worktree 隔离流程**", "Gerrit CR 门禁"]
    }

    # Missing state file returns safe defaults
    st = load_state(tmp_path / ".state.json")
    assert st["last_run_at"] is None

    # Config loading
    cfg_path = tmp_path / "topics.yaml"
    cfg_path.write_text("version: 1\ntopics:\n  - slug: demo\n", encoding="utf-8")
    cfg = load_topics_config(cfg_path)
    assert cfg["topics"][0]["slug"] == "demo"


def test_extract_cli_signature_and_drafts_insights(tmp_path: Path):
    assert extract_cli_signature("adb reverse tcp:18080 tcp:18080") == (
        "adb reverse",
        "adb reverse tcp:18080 tcp:18080",
    )
    assert extract_cli_signature("git status") is None
    sig, masked = extract_cli_signature("curl -H token=supersecret https://example.com")
    assert sig == "curl"
    assert "supersecret" not in masked

    db = tmp_path / "drafts.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE sessions (id TEXT PRIMARY KEY, project TEXT);
        CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, created_at TEXT);
        CREATE TABLE tool_observations (id INTEGER PRIMARY KEY, session_id TEXT, tool_name TEXT, command_summary TEXT, succeeded INTEGER, created_at TEXT);
        INSERT INTO sessions VALUES ('s1', 'mobile_sdk_android');
        INSERT INTO messages VALUES (1, 's1', 'user', 'Header Bidding 和 Waterfall 到底什么区别？', '2026-12-01 10:00:00');
        INSERT INTO messages VALUES (2, 's1', 'assistant', '区别在于...', '2026-12-01 10:00:05');
        INSERT INTO tool_observations VALUES (1, 's1', 'run_command', 'cd /tmp && adb reverse tcp:18080 tcp:18080', 1, '2026-12-01 10:01:00');
        INSERT INTO tool_observations VALUES (2, 's1', 'run_command', 'adb reverse tcp:9111 tcp:9111', 1, '2026-12-01 10:02:00');
        """
    )
    conn.close()

    insights = collect_drafts_insights(db)
    assert insights["frequent_commands"][0]["signature"] == "adb reverse"
    assert insights["frequent_commands"][0]["count"] == 2
    assert len(insights["basic_questions"]) == 1
    assert "Waterfall" in insights["basic_questions"][0]["question"]
