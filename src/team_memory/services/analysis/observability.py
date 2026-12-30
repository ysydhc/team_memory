"""Full-pipeline observability aggregation & exception-driven ops digest.

Aggregates 6 subsystems into a single lightweight payload (zero Prometheus/Grafana):
  1. Ingestion (daily writes, 7d trend, consecutive zero-write workdays, daemon queue)
  2. Maintenance (AutoDream & Janitor last run age + real business outputs)
  3. Knowledge Graph (entities, relationships, isolated node rate, 7d graph assist, Graph Lift)
  4. Retrieval (daily searches, hit rate, P50/P95 latency, avg tokens, Golden Eval ablation & trend)
  5. Infra (embedding coverage, PG latency, embedding/daemon probe status)
  6. Scoring (7d implicit/explicit feedback, adoption rate, contradictions, relevance, SLA redlines)
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import text as sa_text

from team_memory.services.analysis.golden_eval import (
    DEFAULT_HISTORY_PATH,
    compute_percentile,
    load_eval_history,
)
from team_memory.services.analysis.usage_ledger import aggregate_usage_windows
from team_memory.storage.database import get_session

logger = logging.getLogger("team_memory.observability")

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "tm-pipeline"
DEFAULT_DAEMON_STATUS_URL = "http://127.0.0.1:3901/status"

# Redline thresholds (shared by Web Dashboard and `tm-cli ops-digest`)
ZERO_WRITE_WORKDAYS_WARN = 2
MAINTENANCE_STALE_HOURS = 48.0
BACKUP_STALE_HOURS = 48.0
P95_LATENCY_RED_MS = 8000.0
EVAL_RECALL_DROP_WARN = 0.05

# Scoring loop SLA redline thresholds
SCORING_EMPTY_RUN_WORKDAYS = 3
SCORING_EMPTY_RUN_SEARCH_MIN = 20
SCORING_ADOPTED_MIN_JUDGED = 10
SCORING_ADOPTED_RATE_LOW = 0.01
SCORING_ADOPTED_RATE_HIGH = 0.80


def _resolve_default_backup_dir() -> Path:
    env_dir = (os.environ.get("TEAM_MEMORY_BACKUP_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    cwd_backups = Path.cwd() / "backups"
    repo_root = Path(__file__).resolve().parents[4]
    if (repo_root / "scripts" / "backup.sh").exists():
        repo_backups = repo_root / "backups"
        if repo_backups.is_dir() or not cwd_backups.is_dir():
            return repo_backups
    return cwd_backups


def inspect_latest_backup(
    backup_dir: Path | None = None,
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Inspect latest local backup age & metadata (zero DB dependency)."""
    ref_now = now_utc or datetime.now(timezone.utc)
    bdir = backup_dir if backup_dir is not None else _resolve_default_backup_dir()
    latest_file = bdir / "LATEST"

    backup_dt: datetime | None = None
    dump_path: Path | None = None

    if latest_file.is_file():
        meta = _read_json_file(latest_file)
        backup_dt = _parse_iso_datetime(meta.get("created_at_utc"))
        rel = meta.get("pg_dump")
        if isinstance(rel, str) and rel:
            cand = bdir / rel
            if cand.is_file():
                dump_path = cand

    if dump_path is None and bdir.is_dir():
        candidates = sorted(
            list((bdir / "daily").glob("team_memory_*.dump"))
            + list(bdir.glob("team_memory_*.dump"))
            + list(bdir.glob("team_memory_*.sql.gz")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            dump_path = candidates[0]
            backup_dt = datetime.fromtimestamp(dump_path.stat().st_mtime, tz=timezone.utc)

    if dump_path is None or backup_dt is None:
        return {
            "backup_status": "missing",
            "backup_age_hours": None,
            "latest_backup": None,
        }

    age_hours = round(max(0.0, (ref_now - backup_dt).total_seconds() / 3600.0), 1)
    return {
        "backup_status": "stale" if age_hours > BACKUP_STALE_HOURS else "ok",
        "backup_age_hours": age_hours,
        "latest_backup": dump_path.name,
    }


def _parse_iso_datetime(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _read_text_timestamp(path: Path) -> datetime | None:
    if not path.exists():
        return None
    try:
        return _parse_iso_datetime(path.read_text(encoding="utf-8").strip())
    except OSError:
        return None


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def count_consecutive_zero_write_workdays(
    daily_series: list[dict[str, Any]],
    today: date | None = None,
) -> int:
    """Count consecutive trailing Mon-Fri workdays (excluding today) with 0 total writes."""
    if not daily_series:
        return 0
    ref_today = today or datetime.now(timezone.utc).date()
    by_date = {str(d["date"]): int(d.get("total", 0)) for d in daily_series}
    streak = 0
    cursor = ref_today - timedelta(days=1)
    for _ in range(14):
        if cursor.weekday() < 5:  # Mon=0 .. Fri=4
            if by_date.get(cursor.isoformat(), 0) == 0:
                streak += 1
            else:
                break
        cursor -= timedelta(days=1)
    return streak


def _extract_total_latency_ms(stage_metrics: Any) -> float | None:
    if not isinstance(stage_metrics, dict) or not stage_metrics:
        return None
    for key in ("total_ms", "total", "duration_ms"):
        val = stage_metrics.get(key)
        if isinstance(val, (int, float)) and val >= 0:
            return float(val)
    total = 0.0
    found = False
    for k, v in stage_metrics.items():
        is_timing_key = k.endswith("_ms") or k in ("embedding", "retrieve_fuse", "rerank")
        if isinstance(v, (int, float)) and v >= 0 and is_timing_key:
            total += float(v)
            found = True
    return total if found else None


def _is_graph_assisted(stage_counts: Any) -> bool:
    if not isinstance(stage_counts, dict):
        return False
    return int(stage_counts.get("graph_count") or 0) > 0 or int(stage_counts.get("graph_unique_added") or 0) > 0


def _is_search_hit(result_ids: Any) -> bool:
    if isinstance(result_ids, list):
        return len(result_ids) > 0
    return False


def _status_rank(status: str) -> int:
    return {"green": 0, "yellow": 1, "red": 2}.get(status, 0)


def _worst_status(*statuses: str) -> str:
    return max(statuses, key=_status_rank) if statuses else "green"


def recent_workday_dates(
    count: int = SCORING_EMPTY_RUN_WORKDAYS,
    today: date | None = None,
) -> list[date]:
    """Return the most recent ``count`` Mon-Fri workday dates (ascending order)."""
    if count <= 0:
        return []
    cursor = today or datetime.now(timezone.utc).date()
    workdays: list[date] = []
    while len(workdays) < count:
        if cursor.weekday() < 5:  # Mon=0 .. Fri=4
            workdays.append(cursor)
        cursor -= timedelta(days=1)
    workdays.reverse()
    return workdays


def _count_contradicted_from_reasonings(reasonings: list[Any]) -> int:
    """Count contradicted experience verdicts from serialized ``response_buffer.judge_reasoning``."""
    total = 0
    for raw in reasonings:
        if not raw or not isinstance(raw, str):
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            lowered = raw.lower()
            total += lowered.count('"contradicted": true') + lowered.count('"contradicted":true')
            continue

        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and item.get("contradicted") is True:
                    total += 1
        elif isinstance(parsed, dict) and parsed.get("contradicted") is True:
            total += 1
    return total


def evaluate_scoring_sla(scoring: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    """Evaluate the scoring loop SLA redlines and mutate ``status``/``reason`` in-place.

    Redlines:
      1. Empty-run (RED): non-noise searches in recent 3 workdays > 20 while
         implicit feedback writeback count (positive + negative) == 0.
      2. Bias/drift (YELLOW): judged non-noise searches in 7d >= 10 while
         adopted_rate_7d < 1% (too strict / broken chain) or > 80% (rubber-stamp).
    """
    alerts: list[dict[str, str]] = []
    status = "green"
    reasons: list[str] = []

    non_noise_3wd = int(scoring.get("non_noise_searches_3wd", 0) or 0)
    if scoring.get("implicit_feedback_3wd") is not None:
        implicit_fb = int(scoring.get("implicit_feedback_3wd") or 0)
    else:
        implicit_fb = int(scoring.get("implicit_positive_7d", 0) or 0) + int(
            scoring.get("implicit_negative_7d", 0) or 0
        )

    # Redline 1: Anti-empty-run (RED)
    if non_noise_3wd > SCORING_EMPTY_RUN_SEARCH_MIN and implicit_fb == 0:
        status = _worst_status(status, "red")
        msg = (
            f"评分闭环疑似空跑：近{SCORING_EMPTY_RUN_WORKDAYS}个工作日非噪音搜索 "
            f"{non_noise_3wd} 次 (>{SCORING_EMPTY_RUN_SEARCH_MIN})，但隐式反馈回写数为 0"
        )
        reasons.append(msg)
        alerts.append({"subsystem": "scoring", "level": "red", "message": msg})

    # Redline 2: Anti-bias / drift (YELLOW)
    judged_7d = int(scoring.get("judged_non_noise_7d", 0) or 0)
    adopted_rate = scoring.get("adopted_rate_7d")
    if judged_7d >= SCORING_ADOPTED_MIN_JUDGED and adopted_rate is not None:
        rate = float(adopted_rate)
        if rate < SCORING_ADOPTED_RATE_LOW:
            status = _worst_status(status, "yellow")
            msg = f"采纳率过低 ({rate * 100:.1f}% < 1%，已评估 {judged_7d} 次)，疑似门槛过严或链路断链"
            reasons.append(msg)
            alerts.append({"subsystem": "scoring", "level": "yellow", "message": msg})
        elif rate > SCORING_ADOPTED_RATE_HIGH:
            status = _worst_status(status, "yellow")
            msg = f"采纳率过高 ({rate * 100:.1f}% > 80%，已评估 {judged_7d} 次)，疑似裁判放水失真"
            reasons.append(msg)
            alerts.append({"subsystem": "scoring", "level": "yellow", "message": msg})

    scoring["status"] = status
    if reasons:
        scoring["reason"] = "；".join(reasons)
    else:
        rate_str = f"{float(adopted_rate) * 100:.1f}%" if adopted_rate is not None else "N/A"
        pos_7d = int(scoring.get("implicit_positive_7d", 0) or 0)
        neg_7d = int(scoring.get("implicit_negative_7d", 0) or 0)
        exp_7d = int(scoring.get("explicit_feedback_7d", 0) or 0)
        pending_buf = int(scoring.get("pending_eval_buffer", 0) or 0)
        scoring["reason"] = f"采纳率 {rate_str} · 隐式+{pos_7d}/-{neg_7d} 显式{exp_7d} · 待评 {pending_buf}"

    return status, alerts


def evaluate_subsystem_statuses(
    *,
    ingestion: dict[str, Any],
    maintenance: dict[str, Any],
    knowledge_graph: dict[str, Any],
    retrieval: dict[str, Any],
    infra: dict[str, Any],
    scoring: dict[str, Any] | None = None,
    quality_probes: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Apply the subsystem health redlines to compute status lamps & alerts."""
    alerts: list[dict[str, str]] = []

    # 1. Ingestion
    zero_wd = int(ingestion.get("zero_write_workdays", 0))
    queue_failed = int(ingestion.get("queue_failed", 0))
    queue_pending = int(ingestion.get("queue_pending", 0))
    if zero_wd >= ZERO_WRITE_WORKDAYS_WARN:
        ing_status = "red" if zero_wd >= 4 else "yellow"
        msg = f"连续 {zero_wd} 个工作日零写入"
        ingestion["status"] = ing_status
        ingestion["reason"] = msg
        alerts.append({"subsystem": "ingestion", "level": ing_status, "message": msg})
    elif queue_failed >= 10:
        ingestion["status"] = "yellow"
        msg = f"精炼队列存在 {queue_failed} 条失败任务"
        ingestion["reason"] = msg
        alerts.append({"subsystem": "ingestion", "level": "yellow", "message": msg})
    else:
        ingestion["status"] = "green"
        ingestion["reason"] = f"近7日均 {ingestion.get('avg_7d', 0)}/天 · 队列 {queue_pending}"

    # 2. Maintenance (AutoDream & Janitor)
    dream = maintenance.get("autodream") or {}
    janitor = maintenance.get("janitor") or {}
    dream_age = dream.get("age_hours")
    janitor_age = janitor.get("age_hours")
    dream_output = int(dream.get("total_output", 0))
    dream_zero_streak = int(dream.get("zero_output_streak", 0))

    maint_status = "green"
    maint_reasons: list[str] = []
    if dream_age is None or dream_age > MAINTENANCE_STALE_HOURS:
        maint_status = _worst_status(maint_status, "red")
        msg = (
            "AutoDream 从未运行"
            if dream_age is None
            else f"AutoDream 已超 {dream_age:.1f}h 未运行 (>48h)"
        )
        maint_reasons.append(msg)
        alerts.append({"subsystem": "maintenance", "level": "red", "message": msg})
    elif dream_zero_streak >= 2:
        maint_status = _worst_status(maint_status, "yellow")
        msg = f"AutoDream 连续 {dream_zero_streak} 周期零业务产出"
        maint_reasons.append(msg)
        alerts.append({"subsystem": "maintenance", "level": "yellow", "message": msg})

    if janitor_age is None or janitor_age > MAINTENANCE_STALE_HOURS:
        maint_status = _worst_status(maint_status, "yellow")
        msg = (
            "Janitor 从未运行"
            if janitor_age is None
            else f"Janitor 已超 {janitor_age:.1f}h 未运行 (>48h)"
        )
        maint_reasons.append(msg)
        alerts.append({"subsystem": "maintenance", "level": "yellow", "message": msg})

    maintenance["status"] = maint_status
    if maint_reasons:
        maintenance["reason"] = "；".join(maint_reasons)
    else:
        maintenance["reason"] = (
            f"Dream {dream_age:.1f}h 前产出 {dream_output} 条 · Janitor {janitor_age:.1f}h 前"
        )

    # 3. Knowledge Graph
    graph_lift = knowledge_graph.get("latest_graph_lift")
    isolated_rate = float(knowledge_graph.get("isolated_rate", 0.0))
    new_exps_7d = knowledge_graph.get("new_experiences_7d")
    new_ents_7d = knowledge_graph.get("new_entities_7d")
    kg_status = "green"
    kg_reasons: list[str] = []
    if graph_lift is not None and float(graph_lift) < 0.0:
        kg_status = "red"
        msg = f"Graph Lift 为负 ({float(graph_lift):+.4f})，图谱当前拖累召回"
        kg_reasons.append(msg)
        alerts.append({"subsystem": "knowledge_graph", "level": "red", "message": msg})
    if isolated_rate > 0.5:
        kg_status = _worst_status(kg_status, "yellow")
        msg = f"孤立节点率偏高 ({isolated_rate * 100:.1f}%)"
        kg_reasons.append(msg)
        alerts.append({"subsystem": "knowledge_graph", "level": "yellow", "message": msg})
    if (
        new_exps_7d is not None
        and new_ents_7d is not None
        and int(new_exps_7d) > 0
        and int(new_ents_7d) == 0
    ):
        kg_status = _worst_status(kg_status, "yellow")
        msg = f"近7日新增 {int(new_exps_7d)} 条经验但新抽实体数为 0，疑似图谱抽取静默断流"
        kg_reasons.append(msg)
        alerts.append({"subsystem": "knowledge_graph", "level": "yellow", "message": msg})

    knowledge_graph["status"] = kg_status
    if kg_reasons:
        knowledge_graph["reason"] = "；".join(kg_reasons)
    else:
        lift_str = f"Lift {float(graph_lift):+.4f}" if graph_lift is not None else "待首测"
        knowledge_graph["reason"] = (
            f"{knowledge_graph.get('entities', 0)}点/{knowledge_graph.get('relationships', 0)}边 · {lift_str}"
        )

    # 4. Retrieval
    p95_ms = float(retrieval.get("p95_ms_7d", 0.0))
    recall_delta = retrieval.get("eval_recall_delta")
    ret_status = "green"
    ret_reasons: list[str] = []
    if p95_ms > P95_LATENCY_RED_MS:
        ret_status = "red"
        msg = f"近7日 P95 延迟 {p95_ms:.0f}ms 超过 8000ms 红线"
        ret_reasons.append(msg)
        alerts.append({"subsystem": "retrieval", "level": "red", "message": msg})
    if recall_delta is not None and float(recall_delta) < -EVAL_RECALL_DROP_WARN:
        ret_status = _worst_status(ret_status, "yellow")
        msg = f"Golden Eval Recall@5 较上次下降 {abs(float(recall_delta)) * 100:.1f}%"
        ret_reasons.append(msg)
        alerts.append({"subsystem": "retrieval", "level": "yellow", "message": msg})

    retrieval["status"] = ret_status
    if ret_reasons:
        retrieval["reason"] = "；".join(ret_reasons)
    else:
        latest_eval = retrieval.get("latest_eval") or {}
        full_m = (latest_eval.get("modes") or {}).get("full") or {}
        rec_str = f"Recall@5 {full_m['recall_at_5']:.3f}" if "recall_at_5" in full_m else "未评测"
        retrieval["reason"] = f"P95 {p95_ms:.0f}ms · {rec_str}"

    # 5. Infra
    coverage = float(infra.get("embedding_coverage", 1.0))
    total_exps = int(infra.get("total_experiences", 0))
    pg_ok = infra.get("pg_status") == "up"
    infra_status = "green"
    infra_reasons: list[str] = []
    if not pg_ok:
        infra_status = "red"
        msg = "PostgreSQL 探针异常"
        infra_reasons.append(msg)
        alerts.append({"subsystem": "infra", "level": "red", "message": msg})
    if total_exps > 0 and coverage < 1.0:
        infra_status = "red"
        missing = total_exps - int(infra.get("embedded_experiences", 0))
        msg = f"向量覆盖率 {coverage * 100:.2f}% < 100%（缺失 {missing} 条）"
        infra_reasons.append(msg)
        alerts.append({"subsystem": "infra", "level": "red", "message": msg})
    if infra.get("daemon_status") == "down":
        infra_status = _worst_status(infra_status, "yellow")
        msg = "tm-daemon (:3901) 未响应"
        infra_reasons.append(msg)
        alerts.append({"subsystem": "infra", "level": "yellow", "message": msg})
    if "backup_age_hours" in infra or "backup_status" in infra:
        backup_age = infra.get("backup_age_hours")
        if backup_age is None or float(backup_age) > BACKUP_STALE_HOURS:
            infra_status = _worst_status(infra_status, "yellow")
            msg = (
                "本机数据库从未备份（请运行 make backup）"
                if backup_age is None
                else f"最近备份已超 {float(backup_age):.1f}h (>48h，请检查定时备份)"
            )
            infra_reasons.append(msg)
            alerts.append({"subsystem": "infra", "level": "yellow", "message": msg})

    infra["status"] = infra_status
    if infra_reasons:
        infra["reason"] = "；".join(infra_reasons)
    else:
        infra["reason"] = f"向量 {coverage * 100:.1f}% · PG {infra.get('pg_latency_ms', 0)}ms"

    statuses = [
        ingestion["status"],
        maintenance["status"],
        knowledge_graph["status"],
        retrieval["status"],
        infra["status"],
    ]

    # 6. Scoring loop SLA (optional for backward compatibility with 5-subsystem callers)
    if scoring is not None:
        scoring_status, scoring_alerts = evaluate_scoring_sla(scoring)
        statuses.append(scoring_status)
        alerts.extend(scoring_alerts)

    # 7. Data Quality Invariant Probes (optional for backward compatibility)
    if quality_probes is not None:
        qp_status, qp_alerts = evaluate_quality_probes(quality_probes)
        statuses.append(qp_status)
        alerts.extend(qp_alerts)

    overall = _worst_status(*statuses)
    return overall, alerts


def evaluate_quality_probes(probes: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    """Evaluate 5 data-quality invariant probes and emit structured alerts."""
    alerts: list[dict[str, str]] = []
    status = "green"
    reasons: list[str] = []

    inflated_batches = int(probes.get("rule_batch_inflation_count", 0) or 0)
    if inflated_batches >= 2:
        status = _worst_status(status, "yellow")
        msg = f"规则批量注水: 近7日 {inflated_batches} 次检索单批写入≥3张 implicit_rule"
        reasons.append(msg)
        alerts.append({"subsystem": "quality_probes", "level": "yellow", "message": msg})

    dup_neg_exps = int(probes.get("duplicate_negative_exps", 0) or 0)
    if dup_neg_exps > 0:
        status = _worst_status(status, "yellow")
        msg = f"重复负反馈扣分: {dup_neg_exps} 张卡7日内被重复写入 implicit_negative"
        reasons.append(msg)
        alerts.append({"subsystem": "quality_probes", "level": "yellow", "message": msg})

    drift_exps = int(probes.get("counter_drift_exps", 0) or 0)
    if drift_exps > 0:
        status = _worst_status(status, "yellow")
        msg = f"反馈账实漂移: {drift_exps} 张卡隐式计数与反馈表不一致"
        reasons.append(msg)
        alerts.append({"subsystem": "quality_probes", "level": "yellow", "message": msg})

    hollow_cards = int(probes.get("hollow_cards_7d", 0) or 0)
    if hollow_cards > 0:
        status = _worst_status(status, "yellow")
        msg = f"低质空洞卡: 近7日新增 {hollow_cards} 张空/短方案或占位标题卡"
        reasons.append(msg)
        alerts.append({"subsystem": "quality_probes", "level": "yellow", "message": msg})

    noise_leaks = int(probes.get("noise_leakage_7d", 0) or 0)
    if noise_leaks >= 5:
        status = _worst_status(status, "yellow")
        msg = f"噪声漏网: 近7日 {noise_leaks} 条长文本/系统前缀 Query 未被拦截且0采纳"
        reasons.append(msg)
        alerts.append({"subsystem": "quality_probes", "level": "yellow", "message": msg})

    orphan_drafts = int(probes.get("orphan_drafts_2h", 0) or 0)
    if orphan_drafts > 0:
        status = _worst_status(status, "yellow")
        msg = f"孤儿草稿堆积: {orphan_drafts} 条超2h未发布且solution为空的 draft"
        reasons.append(msg)
        alerts.append({"subsystem": "quality_probes", "level": "yellow", "message": msg})

    invalid_proj = int(probes.get("invalid_project_records", 0) or 0)
    if invalid_proj > 0:
        status = _worst_status(status, "yellow")
        msg = f"非法项目名污染: {invalid_proj} 条经验/归档记录 project 非法"
        reasons.append(msg)
        alerts.append({"subsystem": "quality_probes", "level": "yellow", "message": msg})

    hook_del = probes.get("hook_delivery_24h")
    hook_n = int(hook_del.get("sessions_24h", 0) or 0) if isinstance(hook_del, dict) else 0
    if isinstance(hook_del, dict) and hook_n >= 3:
        l0_rate = float(hook_del.get("l0_rate", 1.0))
        l1_rate = float(hook_del.get("l1_rate", 1.0))
        l0_cnt = int(hook_del.get("l0_sessions", 0) or 0)
        l1_cnt = int(hook_del.get("l1_sessions", 0) or 0)
        if l0_rate < 0.40 or l1_rate < 0.10:
            status = _worst_status(status, "red")
            msg = (
                f"Hook端侧交付断裂(24h): L0 {l0_rate * 100:.0f}%({l0_cnt}/{hook_n}) · "
                f"L1 {l1_rate * 100:.0f}%({l1_cnt}/{hook_n})"
            )
            reasons.append(msg)
            alerts.append({"subsystem": "quality_probes", "level": "red", "message": msg})
        elif l0_rate < 0.75 or l1_rate < 0.30:
            status = _worst_status(status, "yellow")
            msg = (
                f"Hook端侧交付偏低(24h): L0 {l0_rate * 100:.0f}%({l0_cnt}/{hook_n}) · "
                f"L1 {l1_rate * 100:.0f}%({l1_cnt}/{hook_n})"
            )
            reasons.append(msg)
            alerts.append({"subsystem": "quality_probes", "level": "yellow", "message": msg})

    probes["status"] = status
    if reasons:
        probes["reason"] = "；".join(reasons)
    elif isinstance(hook_del, dict) and hook_n > 0:
        probes["reason"] = (
            f"8项不变式全绿 (24h Hook交付: L0 {float(hook_del.get('l0_rate', 0)) * 100:.0f}% / "
            f"L1 {float(hook_del.get('l1_rate', 0)) * 100:.0f}%, n={hook_n})"
        )
    else:
        probes["reason"] = "7项数据不变式全部通过"
    return status, alerts


_HOOK_HELPER_PROMPT_MARKERS = (
    "generate a concise, specific task title",
    "agent observatory",
    "你是 agent observatory",
)


def collect_hook_delivery_probe(
    hours: int = 24,
    brain_root: Path | None = None,
) -> dict[str, Any]:
    """Audit real client-side TM Hook delivery (L0/L1) from recent AGY transcripts."""
    root = brain_root or (Path.home() / ".gemini" / "antigravity-cli" / "brain")
    result: dict[str, Any] = {
        "window_hours": hours,
        "sessions_24h": 0,
        "l0_sessions": 0,
        "l1_sessions": 0,
        "l0_rate": 1.0,
        "l1_rate": 1.0,
    }
    if not root.is_dir():
        return result

    cutoff = time.time() - max(1, hours) * 3600
    sessions = 0
    l0_hits = 0
    l1_hits = 0

    try:
        for tp in root.glob("*/.system_generated/logs/transcript.jsonl"):
            try:
                if tp.stat().st_mtime < cutoff:
                    continue
                raw = tp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if '"type":"USER_INPUT"' not in raw:
                continue
            # Exclude automated title/observer helper sessions
            first_user_lower = ""
            for line in raw.splitlines()[:20]:
                if '"type":"USER_INPUT"' in line:
                    first_user_lower = line.lower()
                    break
            if any(m in first_user_lower for m in _HOOK_HELPER_PROMPT_MARKERS):
                continue

            sessions += 1
            if "[TM L0" in raw:
                l0_hits += 1
            if "[TM L1" in raw or "injected by a PreInvocation hook" in raw:
                l1_hits += 1
    except Exception as exc:
        logger.debug("collect_hook_delivery_probe failed: %s", exc)

    result["sessions_24h"] = sessions
    result["l0_sessions"] = l0_hits
    result["l1_sessions"] = l1_hits
    if sessions > 0:
        result["l0_rate"] = round(l0_hits / sessions, 4)
        result["l1_rate"] = round(l1_hits / sessions, 4)
    return result


async def _collect_quality_probes(session: Any, seven_days_ago: datetime) -> dict[str, Any]:
    """Run read-only SQL invariant probes to detect silent data-quality degradation."""
    probes: dict[str, Any] = {
        "rule_batch_inflation_count": 0,
        "duplicate_negative_exps": 0,
        "counter_drift_exps": 0,
        "hollow_cards_7d": 0,
        "noise_leakage_7d": 0,
        "orphan_drafts_2h": 0,
        "invalid_project_records": 0,
        "samples": {},
    }

    # Probe 1: Rule batch inflation (single search_log_id writing >=3 implicit_rule rows)
    try:
        inf_rows = (
            await session.execute(
                sa_text(
                    """
                    SELECT search_log_id::text, COUNT(*) AS cnt
                    FROM experience_feedbacks
                    WHERE source = 'implicit_rule'
                      AND search_log_id IS NOT NULL
                      AND created_at >= :since
                    GROUP BY search_log_id
                    HAVING COUNT(*) >= 3
                    ORDER BY cnt DESC
                    LIMIT 3
                    """
                ),
                {"since": seven_days_ago},
            )
        ).fetchall()
        cnt_row = (
            await session.execute(
                sa_text(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT search_log_id
                        FROM experience_feedbacks
                        WHERE source = 'implicit_rule'
                          AND search_log_id IS NOT NULL
                          AND created_at >= :since
                        GROUP BY search_log_id
                        HAVING COUNT(*) >= 3
                    ) t
                    """
                ),
                {"since": seven_days_ago},
            )
        ).fetchone()
        probes["rule_batch_inflation_count"] = int(cnt_row[0] or 0) if cnt_row else 0
        if inf_rows:
            probes["samples"]["rule_batch_inflation"] = [
                {"search_log_id": r[0][:8], "batch_size": int(r[1])} for r in inf_rows
            ]
    except Exception as exc:
        logger.debug("Probe rule_batch_inflation failed: %s", exc)

    # Probe 2: Duplicate negative feedback in 7d (search_log_id IS NULL)
    try:
        dup_rows = (
            await session.execute(
                sa_text(
                    """
                    SELECT experience_id::text, COUNT(*) AS cnt
                    FROM experience_feedbacks
                    WHERE rating <= 2
                      AND source LIKE 'implicit%'
                      AND search_log_id IS NULL
                      AND created_at >= :since
                    GROUP BY experience_id, source
                    HAVING COUNT(*) > 1
                    ORDER BY cnt DESC
                    LIMIT 3
                    """
                ),
                {"since": seven_days_ago},
            )
        ).fetchall()
        cnt_row = (
            await session.execute(
                sa_text(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT experience_id
                        FROM experience_feedbacks
                        WHERE rating <= 2
                          AND source LIKE 'implicit%'
                          AND search_log_id IS NULL
                          AND created_at >= :since
                        GROUP BY experience_id, source
                        HAVING COUNT(*) > 1
                    ) t
                    """
                ),
                {"since": seven_days_ago},
            )
        ).fetchone()
        probes["duplicate_negative_exps"] = int(cnt_row[0] or 0) if cnt_row else 0
        if dup_rows:
            probes["samples"]["duplicate_negative"] = [
                {"experience_id": r[0][:8], "count": int(r[1])} for r in dup_rows
            ]
    except Exception as exc:
        logger.debug("Probe duplicate_negative failed: %s", exc)

    # Probe 3: Counter drift between experiences and experience_feedbacks
    try:
        drift_row = (
            await session.execute(
                sa_text(
                    """
                    WITH fb_agg AS (
                        SELECT
                            experience_id,
                            COUNT(*) FILTER (WHERE source LIKE 'implicit%' AND rating >= 4) AS fb_pos,
                            COUNT(*) FILTER (WHERE source LIKE 'implicit%' AND rating <= 2) AS fb_neg
                        FROM experience_feedbacks
                        GROUP BY experience_id
                    )
                    SELECT COUNT(*)
                    FROM experiences e
                    LEFT JOIN fb_agg f ON e.id = f.experience_id
                    WHERE e.is_deleted = false
                      AND (
                          COALESCE(e.implicit_positive_count, 0) != COALESCE(f.fb_pos, 0)
                          OR COALESCE(e.implicit_negative_count, 0) != COALESCE(f.fb_neg, 0)
                      )
                    """
                )
            )
        ).fetchone()
        probes["counter_drift_exps"] = int(drift_row[0] or 0) if drift_row else 0
    except Exception as exc:
        logger.debug("Probe counter_drift failed: %s", exc)

    # Probe 4: Hollow / placeholder published cards created in last 7d
    try:
        hollow_row = (
            await session.execute(
                sa_text(
                    """
                    SELECT COUNT(*)
                    FROM experiences
                    WHERE is_deleted = false
                      AND exp_status IN ('published', 'promoted')
                      AND created_at >= :since
                      AND (
                          char_length(trim(COALESCE(title, ''))) < 5
                          OR title ~* '^Draft [0-9a-f]{6,}'
                          OR char_length(trim(COALESCE(solution, ''))) < 15
                      )
                    """
                ),
                {"since": seven_days_ago},
            )
        ).fetchone()
        probes["hollow_cards_7d"] = int(hollow_row[0] or 0) if hollow_row else 0
    except Exception as exc:
        logger.debug("Probe hollow_cards failed: %s", exc)

    # Probe 5: Noise query leakage (system prefix or >300 chars unflagged & unused)
    try:
        leak_row = (
            await session.execute(
                sa_text(
                    """
                    SELECT COUNT(*)
                    FROM search_logs
                    WHERE created_at >= :since
                      AND is_noise IS NOT TRUE
                      AND was_used IS NOT TRUE
                      AND (
                          query LIKE '[工作区锁定:%'
                          OR char_length(query) > 300
                      )
                    """
                ),
                {"since": seven_days_ago},
            )
        ).fetchone()
        probes["noise_leakage_7d"] = int(leak_row[0] or 0) if leak_row else 0
    except Exception as exc:
        logger.debug("Probe noise_leakage failed: %s", exc)

    # Probe 6: Stale orphan drafts (>2h unpublished with empty solution)
    try:
        two_hours_ago = seven_days_ago + timedelta(days=7) - timedelta(hours=2)
        orphan_cnt_row = (
            await session.execute(
                sa_text(
                    """
                    SELECT COUNT(*)
                    FROM experiences
                    WHERE is_deleted = false
                      AND exp_status = 'draft'
                      AND created_at <= :two_hours_ago
                      AND char_length(trim(COALESCE(solution, ''))) = 0
                    """
                ),
                {"two_hours_ago": two_hours_ago},
            )
        ).fetchone()
        probes["orphan_drafts_2h"] = int(orphan_cnt_row[0] or 0) if orphan_cnt_row else 0
        if probes["orphan_drafts_2h"] > 0:
            orphan_samples = (
                await session.execute(
                    sa_text(
                        """
                        SELECT id::text, project, COALESCE(title, '')
                        FROM experiences
                        WHERE is_deleted = false
                          AND exp_status = 'draft'
                          AND created_at <= :two_hours_ago
                          AND char_length(trim(COALESCE(solution, ''))) = 0
                        ORDER BY created_at DESC
                        LIMIT 3
                        """
                    ),
                    {"two_hours_ago": two_hours_ago},
                )
            ).fetchall()
            if orphan_samples:
                probes["samples"]["orphan_drafts_2h"] = [
                    {"experience_id": r[0][:8], "project": str(r[1] or ""), "title": str(r[2] or "")[:60]}
                    for r in orphan_samples
                ]
    except Exception as exc:
        logger.debug("Probe orphan_drafts_2h failed: %s", exc)

    # Probe 7: Invalid project identifiers in experiences / archives
    # (e.g. project='[', 24+ hex hash temp dirs, or generic home/user fallback dirs)
    try:
        inv_cnt_row = (
            await session.execute(
                sa_text(
                    """
                    SELECT (
                        SELECT COUNT(*)
                        FROM experiences
                        WHERE is_deleted = false
                          AND (
                              project IS NULL
                              OR trim(project) = ''
                              OR project !~ '^[a-zA-Z0-9_*]'
                              OR project ~* '^[0-9a-f]{24,}$'
                              OR lower(trim(project)) IN ('home', 'users', 'yeshouyou')
                          )
                    ) + (
                        SELECT COUNT(*)
                        FROM archives
                        WHERE COALESCE(status, 'draft') != 'deleted'
                          AND (
                              project IS NULL
                              OR trim(project) = ''
                              OR project !~ '^[a-zA-Z0-9_*]'
                              OR project ~* '^[0-9a-f]{24,}$'
                              OR lower(trim(project)) IN ('home', 'users', 'yeshouyou')
                          )
                    )
                    """
                )
            )
        ).fetchone()
        probes["invalid_project_records"] = int(inv_cnt_row[0] or 0) if inv_cnt_row else 0
        if probes["invalid_project_records"] > 0:
            inv_samples = (
                await session.execute(
                    sa_text(
                        """
                        SELECT tbl, id_str, proj, ttl
                        FROM (
                            SELECT 'experiences' AS tbl, id::text AS id_str,
                                   COALESCE(project, '') AS proj, COALESCE(title, '') AS ttl, created_at
                            FROM experiences
                            WHERE is_deleted = false
                              AND (
                                  project IS NULL
                                  OR trim(project) = ''
                                  OR project !~ '^[a-zA-Z0-9_*]'
                                  OR project ~* '^[0-9a-f]{24,}$'
                                  OR lower(trim(project)) IN ('home', 'users', 'yeshouyou')
                              )
                            UNION ALL
                            SELECT 'archives' AS tbl, id::text AS id_str,
                                   COALESCE(project, '') AS proj, COALESCE(title, '') AS ttl, created_at
                            FROM archives
                            WHERE COALESCE(status, 'draft') != 'deleted'
                              AND (
                                  project IS NULL
                                  OR trim(project) = ''
                                  OR project !~ '^[a-zA-Z0-9_*]'
                                  OR project ~* '^[0-9a-f]{24,}$'
                                  OR lower(trim(project)) IN ('home', 'users', 'yeshouyou')
                              )
                        ) u
                        ORDER BY created_at DESC
                        LIMIT 3
                        """
                    )
                )
            ).fetchall()
            if inv_samples:
                probes["samples"]["invalid_project_records"] = [
                    {
                        "table": str(r[0]),
                        "record_id": str(r[1])[:8],
                        "project": str(r[2] or ""),
                        "title": str(r[3] or "")[:60],
                    }
                    for r in inv_samples
                ]
    except Exception as exc:
        logger.debug("Probe invalid_project_records failed: %s", exc)

    return probes


async def _fetch_daemon_status(url: str = DEFAULT_DAEMON_STATUS_URL) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(url)
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


async def get_observability_overview(
    db_url: str,
    *,
    days: int = 30,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    history_path: Path = DEFAULT_HISTORY_PATH,
    daemon_status_url: str = DEFAULT_DAEMON_STATUS_URL,
) -> dict[str, Any]:
    """Build the unified 5-subsystem observability overview payload."""
    days = 180 if int(days) >= 90 else 30
    now_utc = datetime.now(timezone.utc)
    today = now_utc.date()
    start_date = today - timedelta(days=days - 1)
    start_ts = datetime(start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc)
    seven_days_ago = now_utc - timedelta(days=7)
    workdays_3 = recent_workday_dates(SCORING_EMPTY_RUN_WORKDAYS, today=today)
    workdays_3_start_date = workdays_3[0] if workdays_3 else (today - timedelta(days=SCORING_EMPTY_RUN_WORKDAYS))
    workdays_3_start_ts = datetime(
        workdays_3_start_date.year,
        workdays_3_start_date.month,
        workdays_3_start_date.day,
        tzinfo=timezone.utc,
    )

    # Probe daemon concurrently with DB queries
    daemon_data = await _fetch_daemon_status(daemon_status_url)
    daemon_up = bool(daemon_data)

    pg_start = time.monotonic()
    pg_status = "up"
    pg_latency_ms = 0.0

    # Pre-initialize date buckets
    date_keys = [(start_date + timedelta(days=i)).isoformat() for i in range(days)]
    write_buckets: dict[str, dict[str, int]] = {
        d: {"date": d, "experiences": 0, "personal_memories": 0, "archives": 0, "total": 0}
        for d in date_keys
    }
    search_buckets: dict[str, dict[str, Any]] = {
        d: {"date": d, "searches": 0, "hits": 0, "graph_hits": 0, "latencies": [], "tokens": []}
        for d in date_keys
    }

    total_exps = 0
    embedded_exps = 0
    entity_count = 0
    rel_count = 0
    isolated_entities = 0
    new_experiences_7d = 0
    new_entities_7d = 0
    searches_7d = 0
    hits_7d = 0
    graph_hits_7d = 0
    latencies_7d: list[float] = []
    tokens_7d: list[int] = []
    non_noise_searches_3wd = 0
    judged_non_noise_7d = 0
    adopted_7d = 0
    relevances_7d: list[float] = []
    contradicted_7d = 0
    pending_eval_buffer = 0
    implicit_feedback_3wd = 0
    quality_probes: dict[str, Any] = {}
    feedback_stats: dict[str, int] = {
        "explicit_total": 0,
        "implicit_total": 0,
        "explicit_7d": 0,
        "implicit_7d": 0,
        "implicit_positive_7d": 0,
        "implicit_negative_7d": 0,
    }
    llm_usage_stats: dict[str, Any] = {
        "window_7d": {
            "window_days": 7,
            "total_calls": 0,
            "success_calls": 0,
            "failed_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "by_caller": [],
        },
        "window_30d": {
            "window_days": 30,
            "total_calls": 0,
            "success_calls": 0,
            "failed_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "by_caller": [],
        },
    }

    try:
        async with get_session(db_url) as session:
            # PG probe
            await session.execute(sa_text("SELECT 1"))
            pg_latency_ms = round((time.monotonic() - pg_start) * 1000.0, 1)

            # 1. Daily writes: experiences, personal_memories, archives
            for table, field_name, extra_where in (
                ("experiences", "experiences", "AND is_deleted = false"),
                ("personal_memories", "personal_memories", ""),
                ("archives", "archives", "AND COALESCE(status, 'draft') != 'deleted'"),
            ):
                rows = (
                    await session.execute(
                        sa_text(
                            f"SELECT DATE(created_at AT TIME ZONE 'UTC') AS day, COUNT(*) "
                            f"FROM {table} "
                            f"WHERE created_at >= :start_ts {extra_where} "
                            f"GROUP BY day"
                        ),
                        {"start_ts": start_ts},
                    )
                ).fetchall()
                for day_val, cnt in rows:
                    dk = str(day_val)
                    if dk in write_buckets:
                        write_buckets[dk][field_name] = int(cnt)
                        write_buckets[dk]["total"] += int(cnt)

            # 2. Vector coverage (published/promoted experiences only; exclude unrefined drafts)
            cov_row = (
                await session.execute(
                    sa_text(
                        "SELECT COUNT(*) AS total, COUNT(embedding) AS embedded "
                        "FROM experiences "
                        "WHERE is_deleted = false AND exp_status IN ('published', 'promoted')"
                    )
                )
            ).fetchone()
            if cov_row:
                total_exps = int(cov_row[0] or 0)
                embedded_exps = int(cov_row[1] or 0)

            # 3. Knowledge Graph stats (entities, relationships, isolated nodes, 7d freshness)
            kg_row = (
                await session.execute(
                    sa_text(
                        "SELECT "
                        "(SELECT COUNT(*) FROM entities) AS ent_cnt, "
                        "(SELECT COUNT(*) FROM relationships) AS rel_cnt, "
                        "(SELECT COUNT(*) FROM entities e "
                        " WHERE NOT EXISTS (SELECT 1 FROM relationships r "
                        " WHERE r.source_entity_id = e.id OR r.target_entity_id = e.id)) AS iso_cnt, "
                        "(SELECT COUNT(*) FROM experiences "
                        " WHERE is_deleted = false AND exp_status IN ('published', 'promoted') "
                        " AND created_at >= :seven_days_ago) AS new_exp_7d, "
                        "(SELECT COUNT(*) FROM entities "
                        " WHERE created_at >= :seven_days_ago) AS new_ent_7d"
                    ),
                    {"seven_days_ago": seven_days_ago},
                )
            ).fetchone()
            if kg_row:
                entity_count = int(kg_row[0] or 0)
                rel_count = int(kg_row[1] or 0)
                isolated_entities = int(kg_row[2] or 0)
                new_experiences_7d = int(kg_row[3] or 0)
                new_entities_7d = int(kg_row[4] or 0)

            # 4. Search logs within window
            sl_rows = (
                await session.execute(
                    sa_text(
                        "SELECT created_at, result_ids, stage_metrics, stage_counts, returned_tokens, "
                        "is_noise, was_used, relevance_score "
                        "FROM search_logs "
                        "WHERE created_at >= :start_ts "
                        "ORDER BY created_at ASC"
                    ),
                    {"start_ts": start_ts},
                )
            ).fetchall()

            for (
                created_at,
                result_ids,
                stage_metrics,
                stage_counts,
                ret_tokens,
                is_noise,
                was_used,
                relevance_score,
            ) in sl_rows:
                if created_at is None:
                    continue
                dt = created_at if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
                dt_utc = dt.astimezone(timezone.utc)
                dk = dt_utc.date().isoformat()
                hit = _is_search_hit(result_ids)
                g_hit = _is_graph_assisted(stage_counts)
                lat = _extract_total_latency_ms(stage_metrics)
                tok = int(ret_tokens) if isinstance(ret_tokens, (int, float)) and ret_tokens > 0 else None

                if dk in search_buckets:
                    b = search_buckets[dk]
                    b["searches"] += 1
                    if hit:
                        b["hits"] += 1
                    if g_hit:
                        b["graph_hits"] += 1
                    if lat is not None:
                        b["latencies"].append(lat)
                    if tok is not None:
                        b["tokens"].append(tok)

                if dt_utc >= seven_days_ago:
                    searches_7d += 1
                    if hit:
                        hits_7d += 1
                    if g_hit:
                        graph_hits_7d += 1
                    if lat is not None:
                        latencies_7d.append(lat)
                    if tok is not None:
                        tokens_7d.append(tok)

                if is_noise is not True:
                    if dt_utc >= workdays_3_start_ts:
                        non_noise_searches_3wd += 1
                    if dt_utc >= seven_days_ago:
                        if was_used is not None:
                            judged_non_noise_7d += 1
                            if was_used is True:
                                adopted_7d += 1
                        if isinstance(relevance_score, (int, float)):
                            relevances_7d.append(float(relevance_score))

            # 5. Feedback loop stats (explicit vs implicit)
            try:
                fb_row = (
                    await session.execute(
                        sa_text(
                            """
                            SELECT
                                COUNT(*) FILTER (
                                    WHERE COALESCE(source, 'explicit_user') NOT IN ('implicit_judge', 'implicit_rule')
                                ) AS exp_tot,
                                COUNT(*) FILTER (
                                    WHERE source IN ('implicit_judge', 'implicit_rule')
                                ) AS imp_tot,
                                COUNT(*) FILTER (
                                    WHERE COALESCE(source, 'explicit_user') NOT IN ('implicit_judge', 'implicit_rule')
                                      AND created_at >= :seven_days_ago
                                ) AS exp_7d,
                                COUNT(*) FILTER (
                                    WHERE source IN ('implicit_judge', 'implicit_rule')
                                      AND created_at >= :seven_days_ago
                                ) AS imp_7d,
                                COUNT(*) FILTER (
                                    WHERE source IN ('implicit_judge', 'implicit_rule') AND rating >= 4
                                      AND created_at >= :seven_days_ago
                                ) AS imp_pos_7d,
                                COUNT(*) FILTER (
                                    WHERE source IN ('implicit_judge', 'implicit_rule') AND rating <= 2
                                      AND created_at >= :seven_days_ago
                                ) AS imp_neg_7d,
                                COUNT(*) FILTER (
                                    WHERE source IN ('implicit_judge', 'implicit_rule') AND (rating >= 4 OR rating <= 2)
                                      AND created_at >= :workdays_3_start_ts
                                ) AS imp_3wd
                            FROM experience_feedbacks
                            """
                        ),
                        {
                            "seven_days_ago": seven_days_ago,
                            "workdays_3_start_ts": workdays_3_start_ts,
                        },
                    )
                ).fetchone()
                if fb_row:
                    feedback_stats = {
                        "explicit_total": int(fb_row[0] or 0),
                        "implicit_total": int(fb_row[1] or 0),
                        "explicit_7d": int(fb_row[2] or 0),
                        "implicit_7d": int(fb_row[3] or 0),
                        "implicit_positive_7d": int(fb_row[4] or 0),
                        "implicit_negative_7d": int(fb_row[5] or 0),
                    }
                    implicit_feedback_3wd = int(fb_row[6] or 0)
            except Exception as fb_exc:
                logger.debug("Feedback stats query skipped: %s", fb_exc)

            # 5b. Scoring buffer backlog & contradiction counts (response_buffer)
            try:
                pending_row = (
                    await session.execute(
                        sa_text(
                            """
                            SELECT COUNT(*)
                            FROM response_buffer rb
                            LEFT JOIN search_logs sl ON rb.search_log_id = sl.id
                            WHERE rb.evaluated = FALSE
                              AND sl.is_noise IS NOT TRUE
                              AND NOT (char_length(rb.query) < 12 AND rb.query !~ '[A-Za-z]{4,}')
                            """
                        )
                    )
                ).fetchone()
                if pending_row:
                    pending_eval_buffer = int(pending_row[0] or 0)

                contra_rows = (
                    await session.execute(
                        sa_text(
                            """
                            SELECT judge_reasoning
                            FROM response_buffer
                            WHERE evaluated = TRUE
                              AND created_at >= :seven_days_ago
                              AND judge_reasoning IS NOT NULL
                              AND judge_reasoning LIKE '%contradicted%'
                            """
                        ),
                        {"seven_days_ago": seven_days_ago},
                    )
                ).fetchall()
                contradicted_7d = _count_contradicted_from_reasonings([r[0] for r in contra_rows])
            except Exception as rb_exc:
                logger.debug("Response buffer scoring stats query skipped: %s", rb_exc)

            # 6. LLM & Embedding usage ledger aggregation (7d / 30d by caller)
            try:
                llm_usage_stats = await aggregate_usage_windows(session, now_utc=now_utc)
            except Exception as usage_exc:
                logger.debug("LLM usage ledger query skipped: %s", usage_exc)

            # 7. Data quality invariant probes
            quality_probes = await _collect_quality_probes(session, seven_days_ago)
            quality_probes["hook_delivery_24h"] = collect_hook_delivery_probe(hours=24)

    except Exception as exc:
        logger.warning("Observability DB query failed: %s", exc)
        pg_status = "down"

    # Assemble Ingestion
    write_series = [write_buckets[d] for d in date_keys]
    last_7_totals = [b["total"] for b in write_series[-7:]]
    prev_7_totals = [b["total"] for b in write_series[-14:-7]]
    avg_7d = round(sum(last_7_totals) / max(1, len(last_7_totals)), 1)
    prev_7d_avg = round(sum(prev_7_totals) / max(1, len(prev_7_totals)), 1) if prev_7_totals else 0.0
    zero_write_workdays = count_consecutive_zero_write_workdays(write_series, today=today)

    # Extract daemon queue stats if present
    pending_queue = daemon_data.get("pending_queue") or daemon_data.get("queue") or {}
    queue_pending = int(pending_queue.get("pending", 0) or 0)
    queue_failed = int(pending_queue.get("failed", 0) or 0)

    ingestion = {
        "today_total": write_series[-1]["total"] if write_series else 0,
        "avg_7d": avg_7d,
        "prev_7d_avg": prev_7d_avg,
        "zero_write_workdays": zero_write_workdays,
        "queue_pending": queue_pending,
        "queue_failed": queue_failed,
        "daily_series": write_series,
    }

    # Assemble Maintenance (AutoDream & Janitor)
    dream_stats = _read_json_file(cache_dir / "last_dream_stats.json")
    dream_ts = _parse_iso_datetime(dream_stats.get("ran_at")) or _read_text_timestamp(cache_dir / "last_dream.txt")
    janitor_ts = _read_text_timestamp(cache_dir / "last_janitor.txt")

    dream_age_h = round((now_utc - dream_ts).total_seconds() / 3600.0, 1) if dream_ts else None
    janitor_age_h = round((now_utc - janitor_ts).total_seconds() / 3600.0, 1) if janitor_ts else None
    merged = int(dream_stats.get("merged", 0) or 0)
    superseded = int(dream_stats.get("superseded", 0) or 0)
    pruned = int(dream_stats.get("pruned", 0) or 0)
    distilled = int(dream_stats.get("distilled", 0) or 0)
    total_dream_output = merged + superseded + pruned + distilled
    zero_output_streak = int(dream_stats.get("zero_output_streak", 0) or 0)
    if total_dream_output == 0 and dream_stats and zero_output_streak == 0:
        zero_output_streak = 1

    maintenance = {
        "autodream": {
            "last_run_at": dream_ts.isoformat() if dream_ts else None,
            "age_hours": dream_age_h,
            "merged": merged,
            "superseded": superseded,
            "pruned": pruned,
            "distilled": distilled,
            "total_output": total_dream_output,
            "zero_output_streak": zero_output_streak,
            "success": dream_stats.get("success", True if dream_ts else None),
        },
        "janitor": {
            "last_run_at": janitor_ts.isoformat() if janitor_ts else None,
            "age_hours": janitor_age_h,
            "decayed": int(dream_stats.get("decayed", 0) or 0),
            "purged": pruned,
        },
    }

    # Assemble Golden Eval history
    eval_history = load_eval_history(history_path, limit=20)
    latest_eval = eval_history[-1] if eval_history else None
    prev_eval = eval_history[-2] if len(eval_history) >= 2 else None
    latest_graph_lift = latest_eval.get("graph_lift") if latest_eval else None

    eval_recall_delta: float | None = None
    if latest_eval and prev_eval:
        cur_r = ((latest_eval.get("modes") or {}).get("full") or {}).get("recall_at_5")
        prev_r = ((prev_eval.get("modes") or {}).get("full") or {}).get("recall_at_5")
        if cur_r is not None and prev_r is not None:
            eval_recall_delta = round(float(cur_r) - float(prev_r), 4)

    # Assemble Knowledge Graph
    isolated_rate = round(isolated_entities / entity_count, 4) if entity_count > 0 else 0.0
    graph_assist_rate_7d = round(graph_hits_7d / searches_7d, 4) if searches_7d > 0 else 0.0
    knowledge_graph = {
        "entities": entity_count,
        "relationships": rel_count,
        "isolated_entities": isolated_entities,
        "isolated_rate": isolated_rate,
        "graph_assist_rate_7d": graph_assist_rate_7d,
        "latest_graph_lift": latest_graph_lift,
        "new_experiences_7d": new_experiences_7d,
        "new_entities_7d": new_entities_7d,
    }

    # Assemble Retrieval
    retrieval_series: list[dict[str, Any]] = []
    for d in date_keys:
        b = search_buckets[d]
        cnt = b["searches"]
        retrieval_series.append(
            {
                "date": d,
                "searches": cnt,
                "hit_rate": round(b["hits"] / cnt, 4) if cnt > 0 else 0.0,
                "p50_ms": round(compute_percentile(b["latencies"], 50), 1) if b["latencies"] else 0.0,
                "p95_ms": round(compute_percentile(b["latencies"], 95), 1) if b["latencies"] else 0.0,
                "graph_assist_rate": round(b["graph_hits"] / cnt, 4) if cnt > 0 else 0.0,
                "avg_tokens": round(sum(b["tokens"]) / len(b["tokens"]), 1) if b["tokens"] else 0.0,
            }
        )

    retrieval = {
        "searches_7d": searches_7d,
        "hit_rate_7d": round(hits_7d / searches_7d, 4) if searches_7d > 0 else 0.0,
        "p50_ms_7d": round(compute_percentile(latencies_7d, 50), 1) if latencies_7d else 0.0,
        "p95_ms_7d": round(compute_percentile(latencies_7d, 95), 1) if latencies_7d else 0.0,
        "avg_tokens_7d": round(sum(tokens_7d) / len(tokens_7d), 1) if tokens_7d else 0.0,
        "eval_recall_delta": eval_recall_delta,
        "feedback": feedback_stats,
        "daily_series": retrieval_series,
        "latest_eval": latest_eval,
        "eval_history": eval_history,
    }

    # Assemble Infra
    embedding_coverage = round(embedded_exps / total_exps, 4) if total_exps > 0 else 1.0
    backup_info = inspect_latest_backup(now_utc=now_utc)
    infra = {
        "total_experiences": total_exps,
        "embedded_experiences": embedded_exps,
        "embedding_coverage": embedding_coverage,
        "pg_status": pg_status,
        "pg_latency_ms": pg_latency_ms,
        "daemon_status": "up" if daemon_up else "down",
        "llm_usage": llm_usage_stats,
        **backup_info,
    }

    # Assemble Scoring loop health
    adopted_rate_7d = round(adopted_7d / judged_non_noise_7d, 4) if judged_non_noise_7d > 0 else None
    avg_relevance_7d = round(sum(relevances_7d) / len(relevances_7d), 4) if relevances_7d else None
    scoring = {
        "implicit_positive_7d": feedback_stats["implicit_positive_7d"],
        "implicit_negative_7d": feedback_stats["implicit_negative_7d"],
        "explicit_feedback_7d": feedback_stats["explicit_7d"],
        "adopted_rate_7d": adopted_rate_7d,
        "adopted_7d": adopted_7d,
        "judged_non_noise_7d": judged_non_noise_7d,
        "non_noise_searches_3wd": non_noise_searches_3wd,
        "implicit_feedback_3wd": implicit_feedback_3wd,
        "contradicted_7d": contradicted_7d,
        "avg_relevance_7d": avg_relevance_7d,
        "pending_eval_buffer": pending_eval_buffer,
    }

    overall_status, alerts = evaluate_subsystem_statuses(
        ingestion=ingestion,
        maintenance=maintenance,
        knowledge_graph=knowledge_graph,
        retrieval=retrieval,
        infra=infra,
        scoring=scoring,
        quality_probes=quality_probes,
    )

    return {
        "generated_at": now_utc.isoformat(),
        "days": days,
        "overall_status": overall_status,
        "alerts": alerts,
        "llm_usage": llm_usage_stats,
        "quality_probes": quality_probes,
        "subsystems": {
            "ingestion": ingestion,
            "maintenance": maintenance,
            "knowledge_graph": knowledge_graph,
            "retrieval": retrieval,
            "infra": infra,
            "scoring": scoring,
        },
    }


# ============================================================
# Exception-Driven Ops Digest Formatting & Webhook Push
# ============================================================

_LAMP_ICON = {"green": "🟢", "yellow": "🟡", "red": "🔴"}


def format_ops_digest(
    overview: dict[str, Any],
    *,
    alert_only: bool = False,
    weekly: bool = False,
) -> str:
    """Format observability overview for CLI / Feishu ops digest.

    - `alert_only=True`: returns empty string when overall_status == "green".
    - `weekly=True`: compact <= 10-line health digest with WoW deltas.
    """
    overall = overview.get("overall_status", "green")
    alerts = overview.get("alerts") or []
    subs = overview.get("subsystems") or {}

    if alert_only and overall == "green":
        return ""

    if alert_only:
        lines = [f"{_LAMP_ICON.get(overall, '⚪')} TeamMemory 异常告警 ({len(alerts)} 项)"]
        for a in alerts:
            icon = _LAMP_ICON.get(a.get("level", "yellow"), "🟡")
            lines.append(f"- {icon} [{a.get('subsystem')}] {a.get('message')}")
        return "\n".join(lines)

    ing = subs.get("ingestion") or {}
    maint = subs.get("maintenance") or {}
    kg = subs.get("knowledge_graph") or {}
    ret = subs.get("retrieval") or {}
    inf = subs.get("infra") or {}
    scoring = subs.get("scoring") or {}

    lamp_items: list[tuple[str, str]] = [
        ("ingestion", "写入"),
        ("maintenance", "维护"),
        ("knowledge_graph", "图谱"),
        ("retrieval", "召回"),
        ("infra", "底座"),
    ]
    if scoring:
        lamp_items.append(("scoring", "评分"))

    lamp_bar = " ".join(
        f"{_LAMP_ICON.get((subs.get(k) or {}).get('status', 'green'), '⚪')}{label}"
        for k, label in lamp_items
    )

    avg_7d = float(ing.get("avg_7d", 0.0))
    prev_7d = float(ing.get("prev_7d_avg", 0.0))
    wow_str = f"{((avg_7d - prev_7d) / prev_7d * 100):+.0f}%" if prev_7d > 0 else "N/A"

    latest_eval = ret.get("latest_eval") or {}
    full_m = (latest_eval.get("modes") or {}).get("full") or {}
    eval_line = (
        f"Recall@5={full_m.get('recall_at_5', 0):.3f} MRR@5={full_m.get('mrr_at_5', 0):.3f} "
        f"GraphLift={float(latest_eval.get('graph_lift', 0)):+.4f}"
        if full_m
        else "尚未运行 Golden Eval"
    )

    iso_pct = float(kg.get("isolated_rate", 0)) * 100
    assist_pct = float(kg.get("graph_assist_rate_7d", 0)) * 100
    hit_pct = float(ret.get("hit_rate_7d", 0)) * 100
    cov_pct = float(inf.get("embedding_coverage", 1)) * 100
    p50_ms = float(ret.get("p50_ms_7d", 0))
    p95_ms = float(ret.get("p95_ms_7d", 0))

    backup_suffix = ""
    if "backup_age_hours" in inf or "backup_status" in inf:
        b_age = inf.get("backup_age_hours")
        backup_suffix = f" · 备份 {float(b_age):.1f}h前" if b_age is not None else " · 备份 缺失"

    lines = [
        f"TeamMemory 健康周报 | 总状态 {_LAMP_ICON.get(overall, '⚪')} {overall.upper()}",
        f"状态灯: {lamp_bar}",
        (
            f"写入: 近7日均 {avg_7d}/天 (环比 {wow_str}) · 今日 {ing.get('today_total', 0)} · "
            f"队列 {ing.get('queue_pending', 0)}/{ing.get('queue_failed', 0)}失败"
        ),
        f"维护: {maint.get('reason', '-')}",
        (
            f"图谱: {kg.get('entities', 0)}点/{kg.get('relationships', 0)}边 · "
            f"孤立率 {iso_pct:.1f}% · 图谱辅助 {assist_pct:.1f}%"
            + (
                f" | {kg['reason']}"
                if kg.get("status") not in (None, "green") and kg.get("reason")
                else ""
            )
        ),
        (
            f"召回: 7d搜索 {ret.get('searches_7d', 0)}次 · 命中率 {hit_pct:.1f}% · "
            f"P50/P95 {p50_ms:.0f}/{p95_ms:.0f}ms"
        ),
        f"评测: {eval_line}",
        (
            f"底座: 向量覆盖 {cov_pct:.2f}% ({inf.get('embedded_experiences', 0)}/"
            f"{inf.get('total_experiences', 0)}) · PG {inf.get('pg_latency_ms', 0)}ms · "
            f"Daemon {inf.get('daemon_status', 'down')}{backup_suffix}"
        ),
    ]
    if scoring:
        s_status = scoring.get("status", "green")
        s_rate = scoring.get("adopted_rate_7d")
        s_rate_str = f"{float(s_rate) * 100:.1f}%" if s_rate is not None else "N/A"
        s_rel = scoring.get("avg_relevance_7d")
        s_rel_str = f"{float(s_rel):.2f}" if s_rel is not None else "N/A"
        scoring_line = (
            f"评分: {_LAMP_ICON.get(s_status, '⚪')} 采纳率 {s_rate_str} · "
            f"隐式+{scoring.get('implicit_positive_7d', 0)}/-{scoring.get('implicit_negative_7d', 0)} "
            f"显式{scoring.get('explicit_feedback_7d', 0)} · "
            f"矛盾 {scoring.get('contradicted_7d', 0)} · 相关度 {s_rel_str} · "
            f"待评 {scoring.get('pending_eval_buffer', 0)}"
        )
        if s_status != "green" and scoring.get("reason"):
            scoring_line += f" | {scoring['reason']}"
        lines.append(scoring_line)

    qp = overview.get("quality_probes") or {}
    if qp:
        qp_status = qp.get("status", "green")
        qp_reason = qp.get("reason", "7项数据不变式全部通过")
        lines.append(f"质检: {_LAMP_ICON.get(qp_status, '⚪')} {qp_reason}")

    if alerts:
        top_alerts = "；".join(str(a.get("message", "")) for a in alerts[:3])
        lines.append(f"异常: {top_alerts}")
    return "\n".join(lines[:10] if weekly else lines)


async def send_feishu_webhook(webhook_url: str, text: str) -> bool:
    """Send plain text digest to a Feishu bot webhook."""
    url = (webhook_url or os.environ.get("TEAM_MEMORY_FEISHU_WEBHOOK") or "").strip()
    if not url or not text:
        return False
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(url, json={"msg_type": "text", "content": {"text": text}})
            return resp.status_code < 300
    except Exception as exc:
        logger.warning("Failed to send Feishu webhook: %s", exc)
        return False
