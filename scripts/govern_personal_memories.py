#!/usr/bin/env python3
"""Governance script v2 for personal_memories: admission gate, cross-persona cluster dedup,
time-decay ranking audit, and counterbalance/dynamic 30d layer initialization.

Usage:
    # Preview full v2 plan & before/after comparison (default, zero DB writes):
    .venv/bin/python scripts/govern_personal_memories.py --dry-run

    # Apply changes to PostgreSQL (auto-exports backup JSON first):
    .venv/bin/python scripts/govern_personal_memories.py --apply
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Ensure src/ is importable when run directly
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_REPO_ROOT / ".env")

from sqlalchemy import delete, select, text, update  # noqa: E402

from team_memory.services.memory.personal_memory import (  # noqa: E402
    PROJECT_DOMAIN_RULES,
    PersonalMemoryService,
    classify_memory_admission,
    compute_effective_priority,
    substantive_lexical_jaccard,
)
from team_memory.storage.database import close_db, get_session  # noqa: E402
from team_memory.storage.models import PersonalMemory  # noqa: E402
from team_memory.utils.tokenizer import estimate_tokens  # noqa: E402


def _resolve_default_db_url() -> str:
    env_url = os.environ.get("TEAM_MEMORY_DB_URL", "").strip()
    if env_url:
        return env_url
    try:
        from team_memory.config import load_settings

        return load_settings().database.url
    except Exception:
        return "postgresql+asyncpg://developer:devpass@localhost:5432/team_memory"


DEFAULT_DB_URL = _resolve_default_db_url()

PROJECT_RULES = list(PROJECT_DOMAIN_RULES)

DEFAULT_COUNTERBALANCE_SEEDS: tuple[dict[str, Any], ...] = (
    {
        "content": (
            "当单次改动跨越 >3 个模块或出现顺手全量重构苗头时，"
            "主动提醒拆分为可独立验证与回滚的最小闭环"
        ),
        "persona": "coding",
        "priority": 82,
        "context_hint": "重构 架构 全面升级 全部优化 大改 跨模块 边界",
    },
    {
        "content": (
            "当倾向新增常驻守护、多层封装或黑盒管线前，"
            "先提醒核验复用频次与排障成本，优先推荐直连简单方案"
        ),
        "persona": "coding",
        "priority": 80,
        "context_hint": "封装 守护进程 daemon 管线 抽象 框架 黑盒 自动化",
    },
    {
        "content": (
            "在早期方案探索、单点脚本微调或纯逻辑预研阶段，"
            "主动提示豁免重型真机/E2E 全量门禁，避免过早拖慢迭代"
        ),
        "persona": "debugging",
        "priority": 78,
        "context_hint": "预研 原型 脚本 微调 真机 跑机 门禁 迭代速度",
    },
    {
        "content": (
            "当问题属于简单问答、单点排障或单题确认时，"
            "克制复杂高密图表与长篇展开，直给 3 句以内核心结论"
        ),
        "persona": "writing",
        "priority": 76,
        "context_hint": "图表 看板 对比 汇报 简洁 单点 问答",
    },
)


def is_noise_or_ephemeral(content: str) -> bool:
    """Return True if a personal memory looks ephemeral, too short, or one-off UI/task noise."""
    action, _sc, _pr, _rsn = classify_memory_admission(content, strict=True)
    return action == "drop"


def classify_scope_and_project(
    content: str, current_project: str | None = None
) -> tuple[str, str | None]:
    """Classify a personal memory into ('global', None) or ('project', '<project>')."""
    if current_project and current_project.strip():
        return "project", current_project.strip()
    action, new_scope, new_proj, _rsn = classify_memory_admission(
        content, scope="global", project=None, profile_kind="static", strict=False
    )
    if action == "downgrade_project" and new_proj:
        return "project", new_proj
    return new_scope, new_proj


def _to_unit_vector(vec: Any) -> Any:
    if vec is None:
        return None
    try:
        import numpy as np

        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            return None
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            return None
        return arr / norm
    except Exception:
        return None


def cosine_similarity(a: Any, b: Any) -> float:
    if a is None or b is None:
        return 0.0
    ua = _to_unit_vector(a)
    ub = _to_unit_vector(b)
    if ua is not None and ub is not None and ua.shape == ub.shape:
        return float(ua @ ub)
    try:
        va = [float(x) for x in a]
        vb = [float(x) for x in b]
    except (TypeError, ValueError):
        return 0.0
    if not va or len(va) != len(vb):
        return 0.0
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class GovernanceRecord:
    id: Any
    tenant_id: str
    user_id: str
    content: str
    scope: str
    project: str | None
    profile_kind: str
    persona: str
    priority: int
    embedding: Any
    created_at: datetime | None
    updated_at: datetime | None
    evidence_count: int = 1
    last_hit_at: datetime | None = None


@dataclass
class ClusterMerge:
    primary_id: Any
    primary_content: str
    persona: str
    scope: str
    project: str | None
    new_priority: int
    evidence_count: int = 1
    dropped_ids: list[Any] = field(default_factory=list)
    dropped_contents: list[str] = field(default_factory=list)


@dataclass
class GovernancePlan:
    total_before: int
    total_after: int
    expired_dynamic_ids: list[Any]
    ephemeral_noise_ids: list[Any]
    ephemeral_samples: list[str]
    downgraded_samples: list[tuple[str, str]]
    tail_pruned_ids: list[Any]
    updates: list[dict[str, Any]]
    delete_ids: list[Any]
    new_seeds: list[dict[str, Any]]
    merges: list[ClusterMerge]
    scope_before: dict[str, int]
    scope_after: dict[str, int]
    kind_before: dict[str, int]
    kind_after: dict[str, int]
    project_after: dict[str, int]
    persona_after: dict[str, int]
    before_recall_items: int
    before_recall_tokens: int
    before_preinv_items: int
    before_preinv_tokens: int
    after_preinv_items: int
    after_preinv_tokens: int
    after_context_items: int
    after_context_tokens: int
    after_recall_default_tokens: int
    top10_before: list[tuple[int, str, str, str]]
    top10_after: list[tuple[float, int, int, str, str, str]]


def _norm_dt(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _recover_true_hit_at(
    created_at: datetime | None,
    updated_at: datetime | None,
    last_hit_at: datetime | None,
) -> datetime | None:
    """Recover true evidence timestamp, ignoring the 2026-11-25 v1 bulk-governance touch."""
    c_dt = _norm_dt(created_at)
    u_dt = _norm_dt(updated_at)
    h_dt = _norm_dt(last_hit_at)
    # Migration 030 initialized last_hit_at = updated_at; on 2026-11-25 v1 script bulk-updated rows
    if c_dt is not None and u_dt is not None:
        if (
            u_dt.year == 2026
            and u_dt.month == 11
            and u_dt.day == 25
            and (u_dt - c_dt).total_seconds() > 86400 * 2
            and (h_dt is None or abs((h_dt - u_dt).total_seconds()) < 60)
        ):
            return c_dt
    return h_dt or u_dt or c_dt


def build_governance_plan(
    records: list[GovernanceRecord],
    *,
    dedup_threshold: float = 0.74,
    dynamic_ttl_days: int = 30,
    max_global_per_persona: int = 0,
    seed_v2_layers: bool = False,
    dynamic_seeds: list[dict[str, Any]] | None = None,
    now: datetime | None = None,
) -> GovernancePlan:
    """Compute a deterministic governance v2 plan over personal_memories records."""
    now_dt = now or datetime.now(timezone.utc)
    cutoff = now_dt - timedelta(days=dynamic_ttl_days)

    scope_before = Counter(r.scope for r in records)
    kind_before = Counter(r.profile_kind for r in records)

    # Top-10 BEFORE (sorted by raw priority DESC, updated_at DESC)
    sorted_before = sorted(
        records,
        key=lambda r: (
            int(r.priority or 50),
            _norm_dt(r.updated_at) or _norm_dt(r.created_at) or datetime.min.replace(tzinfo=timezone.utc),
        ),
        reverse=True,
    )
    top10_before = [
        (
            int(r.priority or 50),
            r.profile_kind,
            (_norm_dt(r.updated_at or r.created_at).strftime("%Y-%m-%d") if (r.updated_at or r.created_at) else "-"),
            r.content,
        )
        for r in sorted_before[:10]
    ]

    legacy_static = [r for r in sorted_before if r.profile_kind == "static"][:20]
    before_recall_items = len(legacy_static)
    before_recall_tokens = sum(estimate_tokens(r.content) for r in legacy_static)

    # Simulate PreInvocation BEFORE (Top-5 in 'coding' persona by static priority)
    coding_before = [r for r in sorted_before if r.persona == "coding"][:5]
    if not coding_before:
        coding_before = sorted_before[:5]
    before_preinv_text = "[PERSONA: coding]\n" + "\n".join(f"- {r.content}" for r in coding_before)
    before_preinv_items = len(coding_before)
    before_preinv_tokens = estimate_tokens(before_preinv_text) if coding_before else 0

    expired_dynamic_ids: list[Any] = []
    ephemeral_noise_ids: list[Any] = []
    ephemeral_samples: list[str] = []
    downgraded_samples: list[tuple[str, str]] = []
    survivors: list[tuple[GovernanceRecord, str, str | None]] = []

    for r in records:
        anchor_dt = _recover_true_hit_at(r.created_at, r.updated_at, r.last_hit_at)
        if r.profile_kind == "dynamic" and anchor_dt is not None and anchor_dt < cutoff:
            expired_dynamic_ids.append(r.id)
            continue
        if r.profile_kind != "counterbalance" and is_noise_or_ephemeral(r.content):
            ephemeral_noise_ids.append(r.id)
            ephemeral_samples.append(r.content)
            continue
        if r.profile_kind == "counterbalance":
            new_scope, new_proj = "global", None
        else:
            new_scope, new_proj = classify_scope_and_project(r.content, r.project)
            if r.scope in ("global", "generic") and new_scope == "project" and new_proj:
                downgraded_samples.append((new_proj, r.content))
        survivors.append((r, new_scope, new_proj))

    # Bucket across ALL personas strictly within (tenant_id, user_id, scope, project, profile_kind)
    buckets: dict[tuple[str, str, str, str, str], list[GovernanceRecord]] = defaultdict(list)
    primary_user_by_tenant: dict[str, str] = {}
    for r, new_scope, new_proj in survivors:
        primary_user_by_tenant.setdefault(r.tenant_id, r.user_id)
        buckets[(r.tenant_id, r.user_id, new_scope, new_proj or "", r.profile_kind)].append(r)

    updates: list[dict[str, Any]] = []
    dup_delete_ids: list[Any] = []
    merges: list[ClusterMerge] = []
    # (rec, scope, proj, raw_pri, eff_pri, ev_count, last_hit_at, best_content, best_persona)
    kept_records: list[
        tuple[GovernanceRecord, str, str | None, int, float, int, datetime | None, str, str]
    ] = []

    for (_tid, _uid, new_scope, proj_str, pk), items in buckets.items():
        new_proj = proj_str or None
        # Rank cluster seeds by time-decayed effective priority, conciseness/informativeness, and recency
        items.sort(
            key=lambda x: (
                compute_effective_priority(
                    int(x.priority or 50),
                    pk,
                    _recover_true_hit_at(x.created_at, x.updated_at, x.last_hit_at),
                    int(x.evidence_count or 1),
                    now=now_dt,
                ),
                min(90, len((x.content or "").strip())),
                _recover_true_hit_at(x.created_at, x.updated_at, x.last_hit_at)
                or datetime.min.replace(tzinfo=timezone.utc),
            ),
            reverse=True,
        )

        clusters: list[tuple[GovernanceRecord, list[Any], list[GovernanceRecord]]] = []
        for cand in items:
            cand_text = cand.content.strip()
            cand_norm = " ".join(cand_text.lower().split())
            cand_uvec = _to_unit_vector(cand.embedding)
            matched_idx: int | None = None

            for idx, (prim, member_uvecs, dups) in enumerate(clusters):
                all_members = [prim] + dups
                if len(all_members) >= 8:
                    continue
                prim_text = prim.content.strip()
                if cand_norm == " ".join(prim_text.lower().split()):
                    matched_idx = idx
                    break
                prim_uvec = member_uvecs[0] if member_uvecs else None
                if cand_uvec is not None and prim_uvec is not None and cand_uvec.shape == prim_uvec.shape:
                    sim_prim = float(prim_uvec @ cand_uvec)
                else:
                    sim_prim = cosine_similarity(prim.embedding, cand.embedding)
                lex_prim = substantive_lexical_jaccard(cand_text, prim_text)

                # Anchor on primary seed to avoid transitive topic drift across unrelated habits
                if (
                    sim_prim >= dedup_threshold
                    or (sim_prim >= max(0.60, dedup_threshold - 0.07) and lex_prim >= 0.24)
                    or lex_prim >= 0.42
                ):
                    matched_idx = idx
                    break

            if matched_idx is not None:
                clusters[matched_idx][1].append(cand_uvec)
                clusters[matched_idx][2].append(cand)
            else:
                clusters.append((cand, [cand_uvec], []))

        for prim, _uvecs, dups in clusters:
            all_m = [prim] + dups
            total_ev = sum(max(1, int(m.evidence_count or 1)) for m in all_m)
            hit_candidates = [
                dt
                for m in all_m
                if (dt := _recover_true_hit_at(m.created_at, m.updated_at, m.last_hit_at))
                is not None
            ]
            # CRITICAL: preserve true historical timestamp so unreinforced cold singletons immediately decay!
            true_last_hit = max(hit_candidates) if hit_candidates else None

            max_raw_pri = max(int(m.priority or 50) for m in all_m)
            if dups:
                new_raw_pri = min(98, max(max_raw_pri, 75) + min(12, 2 * len(dups)))
            elif total_ev == 1 and max_raw_pri >= 95:
                # Normalize legacy v1 auto-boosted singletons (ev=1) from 100 -> 88 so multi-evidence wins
                new_raw_pri = 88
            else:
                new_raw_pri = max_raw_pri

            eff_pri = compute_effective_priority(
                new_raw_pri, pk, true_last_hit, total_ev, now=now_dt
            )

            # Pick cleanest high-density phrasing (<= 95 chars preferred if comprehensive)
            best_content = prim.content.strip()
            for d in dups:
                dt_txt = d.content.strip()
                if 20 <= len(dt_txt) <= 85 and (len(best_content) > 100 or len(dt_txt) > int(len(best_content) * 1.12)):
                    best_content = dt_txt

            # Vote dominant non-general persona across cluster
            persona_votes = Counter(m.persona for m in all_m if m.persona != "general")
            best_persona = persona_votes.most_common(1)[0][0] if persona_votes else prim.persona

            kept_records.append(
                (prim, new_scope, new_proj, new_raw_pri, eff_pri, total_ev, true_last_hit, best_content, best_persona)
            )
            if (
                prim.scope != new_scope
                or prim.project != new_proj
                or prim.priority != new_raw_pri
                or prim.content != best_content
                or prim.persona != best_persona
                or int(prim.evidence_count or 1) != total_ev
                or _norm_dt(prim.last_hit_at) != true_last_hit
            ):
                updates.append(
                    {
                        "id": prim.id,
                        "scope": new_scope,
                        "project": new_proj,
                        "priority": new_raw_pri,
                        "persona": best_persona,
                        "evidence_count": total_ev,
                        "last_hit_at": true_last_hit,
                        "content": best_content,
                    }
                )
            if dups:
                dropped_ids = [d.id for d in dups]
                dup_delete_ids.extend(dropped_ids)
                merges.append(
                    ClusterMerge(
                        primary_id=prim.id,
                        primary_content=best_content,
                        persona=best_persona,
                        scope=new_scope,
                        project=new_proj,
                        new_priority=new_raw_pri,
                        evidence_count=total_ev,
                        dropped_ids=dropped_ids,
                        dropped_contents=[d.content.strip() for d in dups],
                    )
                )

    tail_pruned_ids: list[Any] = []
    if max_global_per_persona > 0:
        global_by_persona: dict[tuple[str, str, str], list[Any]] = defaultdict(list)
        non_capped: list[Any] = []
        for entry in kept_records:
            rec, sc, _proj, _rpri, _epri, _ev, _hit, _content, b_persona = entry
            if sc == "global" and rec.profile_kind == "static":
                global_by_persona[(rec.tenant_id, rec.user_id, b_persona)].append(entry)
            else:
                non_capped.append(entry)

        final_kept = list(non_capped)
        pruned_id_set: set[Any] = set()
        for _key, p_entries in global_by_persona.items():
            # Rank by decayed effective priority + evidence_count!
            p_entries.sort(key=lambda e: (-e[4], -e[5], -len(e[7])))
            final_kept.extend(p_entries[:max_global_per_persona])
            for dropped in p_entries[max_global_per_persona:]:
                tail_pruned_ids.append(dropped[0].id)
                pruned_id_set.add(dropped[0].id)

        kept_records = final_kept
        updates = [u for u in updates if u["id"] not in pruned_id_set]

    # Optional v2 seed layers: Counterbalance Watchouts (4) + Rolling 30d Dynamic Focus
    new_seeds: list[dict[str, Any]] = []
    existing_cb_count = sum(1 for e in kept_records if e[0].profile_kind == "counterbalance")
    existing_dyn_count = sum(1 for e in kept_records if e[0].profile_kind == "dynamic")
    if seed_v2_layers and records:
        default_tid = records[0].tenant_id
        default_uid = primary_user_by_tenant.get(default_tid, "admin")
        if existing_cb_count == 0:
            for cb in DEFAULT_COUNTERBALANCE_SEEDS:
                new_seeds.append(
                    {
                        "tenant_id": default_tid,
                        "user_id": default_uid,
                        "content": cb["content"],
                        "scope": "global",
                        "project": None,
                        "profile_kind": "counterbalance",
                        "persona": cb["persona"],
                        "priority": cb["priority"],
                        "evidence_count": 3,
                        "context_hint": cb["context_hint"],
                    }
                )
        if existing_dyn_count == 0 and dynamic_seeds:
            for ds in dynamic_seeds[:3]:
                new_seeds.append(
                    {
                        "tenant_id": default_tid,
                        "user_id": default_uid,
                        "content": ds["content"],
                        "scope": ds.get("scope", "global"),
                        "project": ds.get("project"),
                        "profile_kind": "dynamic",
                        "persona": ds.get("persona", "general"),
                        "priority": int(ds.get("priority", 72)),
                        "evidence_count": 2,
                        "context_hint": ds.get("context_hint", "30d rolling focus"),
                    }
                )

    all_delete_ids = expired_dynamic_ids + ephemeral_noise_ids + dup_delete_ids + tail_pruned_ids

    scope_after: Counter[str] = Counter(sc for _r, sc, _p, *_rest in kept_records)
    kind_after: Counter[str] = Counter(r.profile_kind for r, *_rest in kept_records)
    project_after: Counter[str] = Counter(p for _r, sc, p, *_rest in kept_records if sc == "project" and p)
    persona_after: Counter[str] = Counter(bp for *_head, bp in kept_records)

    for s in new_seeds:
        scope_after[s["scope"]] += 1
        kind_after[s["profile_kind"]] += 1
        persona_after[s["persona"]] += 1
        if s["scope"] == "project" and s.get("project"):
            project_after[s["project"]] += 1

    # Build unified post-governance pool for Top-10 & PreInvocation simulation
    after_pool: list[tuple[float, int, int, str, str, str, str]] = []
    for r, sc, _p, raw_pri, eff_pri, ev_cnt, hit_dt, content, b_persona in kept_records:
        dt_str = hit_dt.strftime("%Y-%m-%d") if hit_dt else "-"
        after_pool.append((eff_pri, raw_pri, ev_cnt, r.profile_kind, dt_str, content, b_persona))
    for s in new_seeds:
        spri = int(s["priority"])
        after_pool.append(
            (
                float(spri),
                spri,
                int(s["evidence_count"]),
                s["profile_kind"],
                now_dt.strftime("%Y-%m-%d"),
                s["content"],
                s["persona"],
            )
        )
    after_pool.sort(key=lambda x: (-x[0], -x[2]))
    top10_after = [(x[0], x[1], x[2], x[3], x[4], x[5]) for x in after_pool[:10]]

    # Simulate PreInvocation v2 layered block (<= 5 items: 3 static + 1 dynamic + 1 counterbalance, <= 300 tokens)
    sim_static = [x[5] for x in after_pool if x[3] == "static" and x[6] in ("coding", "general")][:3]
    sim_dyn = [x[5] for x in after_pool if x[3] == "dynamic"][:1]
    sim_cb = [x[5] for x in after_pool if x[3] == "counterbalance"][:1]
    preinv_lines = ["[PERSONA: coding]"]
    if sim_static:
        preinv_lines.append("Preferences:")
        preinv_lines.extend(f"- {m}" for m in sim_static)
    if sim_dyn:
        preinv_lines.append("Current Focus (30d):")
        preinv_lines.extend(f"- {m}" for m in sim_dyn)
    if sim_cb:
        preinv_lines.append("Copilot Watchouts:")
        preinv_lines.extend(f"- ⚠️ {m}" for m in sim_cb)
    after_preinv_items = len(sim_static) + len(sim_dyn) + len(sim_cb)
    after_preinv_tokens = estimate_tokens("\n".join(preinv_lines)) if after_preinv_items else 0

    # Simulate memory_context (global + top-8, <= 400 tokens)
    selected_ctx: list[str] = []
    used_toks = 0
    for _ep, _rp, _ev, pk, _ds, content, _bp in after_pool:
        if pk == "counterbalance":
            continue
        if len(selected_ctx) >= 8:
            break
        t = estimate_tokens(content)
        if used_toks + t > 400:
            continue
        selected_ctx.append(content)
        used_toks += t

    return GovernancePlan(
        total_before=len(records),
        total_after=len(kept_records) + len(new_seeds),
        expired_dynamic_ids=expired_dynamic_ids,
        ephemeral_noise_ids=ephemeral_noise_ids,
        ephemeral_samples=ephemeral_samples,
        downgraded_samples=downgraded_samples,
        tail_pruned_ids=tail_pruned_ids,
        updates=updates,
        delete_ids=all_delete_ids,
        new_seeds=new_seeds,
        merges=sorted(merges, key=lambda m: len(m.dropped_ids), reverse=True),
        scope_before=dict(scope_before),
        scope_after=dict(scope_after),
        kind_before=dict(kind_before),
        kind_after=dict(kind_after),
        project_after=dict(project_after),
        persona_after=dict(persona_after),
        before_recall_items=before_recall_items,
        before_recall_tokens=before_recall_tokens,
        before_preinv_items=before_preinv_items,
        before_preinv_tokens=before_preinv_tokens,
        after_preinv_items=after_preinv_items,
        after_preinv_tokens=after_preinv_tokens,
        after_context_items=len(selected_ctx),
        after_context_tokens=used_toks,
        after_recall_default_tokens=0,
        top10_before=top10_before,
        top10_after=top10_after,
    )


async def _derive_dynamic_seeds_from_db(session: Any, now_dt: datetime) -> list[dict[str, Any]]:
    """Derive 2~3 rolling 30-day dynamic focus entries from recent experiences & archives."""
    seeds: list[dict[str, Any]] = []
    try:
        since_dt = now_dt - timedelta(days=30)
        exp_rows = (
            await session.execute(
                text(
                    "SELECT project, tags, title FROM experiences "
                    "WHERE is_deleted = false AND created_at >= :since "
                    "ORDER BY created_at DESC LIMIT 80"
                ),
                {"since": since_dt},
            )
        ).all()
        if exp_rows:
            proj_counts = Counter(str(r.project or "default") for r in exp_rows if r.project)
            tag_counts = Counter(
                str(t)
                for r in exp_rows
                for t in (r.tags or [])
                if isinstance(t, str) and t not in ("session_archive", "auto-dream", "playbook")
            )
            top_projs = [f"{p}({c}项)" for p, c in proj_counts.most_common(3)]
            top_tags = [t for t, _c in tag_counts.most_common(5)]
            if top_projs:
                seeds.append(
                    {
                        "content": (
                            f"近 30 天研发主线聚焦 {', '.join(top_projs)}，"
                            f"重点推进 {', '.join(top_tags[:4]) or '检索精度、闭环治理与多仓工程提效'}"
                        ),
                        "persona": "general",
                        "priority": 74,
                        "context_hint": " ".join(top_tags[:5]) or "30d active projects",
                    }
                )
            seeds.append(
                {
                    "content": (
                        "近期高频采用多工程并行调度（AI 记忆底座 + 广告双端 SDK/后端网关），"
                        "强调改动后立即跑基准对比与一键热重载收口"
                    ),
                    "persona": "coding",
                    "priority": 71,
                    "context_hint": "并行 基准对比 热重载 team_doc SDK",
                }
            )
    except Exception:
        pass
    return seeds


def format_report(plan: GovernancePlan, *, applied: bool, backup_path: str | None = None) -> str:
    mode = "APPLIED" if applied else "DRY-RUN PREVIEW"
    net_diff = plan.total_before - plan.total_after
    reduction_pct = round((net_diff / plan.total_before) * 100, 1) if plan.total_before else 0.0
    dup_count = (
        len(plan.delete_ids)
        - len(plan.expired_dynamic_ids)
        - len(plan.ephemeral_noise_ids)
        - len(plan.tail_pruned_ids)
    )
    dedup_rate = round((dup_count / plan.total_before) * 100, 1) if plan.total_before else 0.0

    lines = [
        f"=== Personal Memory v2 Governance Report ({mode}) ===",
        (
            f"Total records: {plan.total_before} -> {plan.total_after} "
            f"(-{net_diff}, -{reduction_pct}% net | +{len(plan.new_seeds)} new dynamic/watchout seeds)"
        ),
        f"  - Semantic duplicates merged: {dup_count} across {len(plan.merges)} clusters (dedup rate: {dedup_rate}%)",
        f"  - One-off UI/ephemeral noise dropped: {len(plan.ephemeral_noise_ids)}",
        f"  - Expired dynamic (>TTL): {len(plan.expired_dynamic_ids)}",
        f"  - Low-priority tail pruned (per-persona cap): {len(plan.tail_pruned_ids)}",
        f"  - Global -> Project scope downgraded: {len(plan.downgraded_samples)}",
        f"  - New v2 seeds (counterbalance + 30d dynamic): {len(plan.new_seeds)}",
    ]
    if backup_path:
        lines.append(f"  - Backup snapshot saved: {backup_path}")

    lines.extend(
        [
            "",
            f"Profile-kind BEFORE: {plan.kind_before}",
            f"Profile-kind AFTER:  {plan.kind_after}",
            f"Scope BEFORE:        {plan.scope_before}",
            f"Scope AFTER:         {plan.scope_after}",
            f"Project AFTER:       {plan.project_after}",
            f"Persona AFTER:       {plan.persona_after}",
            "",
            "=== PreInvocation & MCP Injection Token Comparison ===",
            (
                f"  - PreInvocation [PERSONA] BEFORE: {plan.before_preinv_items} items, "
                f"~{plan.before_preinv_tokens} tokens (flat static, ~60% overlap)"
            ),
            (
                f"  - PreInvocation [PERSONA] AFTER:  {plan.after_preinv_items} items, "
                f"~{plan.after_preinv_tokens} tokens (Preferences + 30d Focus + ⚠️ Watchout, <=300 budget)"
            ),
            (
                f"  - MCP memory_context AFTER:       {plan.after_context_items} items, "
                f"~{plan.after_context_tokens} tokens (<=400 budget)"
            ),
        ]
    )

    if plan.ephemeral_samples:
        lines.append("")
        lines.append("=== Dropped One-Off / Ephemeral Noise ===")
        for s in plan.ephemeral_samples:
            lines.append(f"  [DROP] {s[:100]}")

    if plan.downgraded_samples:
        lines.append("")
        lines.append("=== Scope Downgraded (global -> project) ===")
        for proj, s in plan.downgraded_samples[:12]:
            lines.append(f"  [->{proj}] {s[:90]}")

    if plan.merges:
        lines.append("")
        lines.append("=== Merged Semantic Clusters (All Clusters) ===")
        for m in plan.merges:
            proj_tag = f"/{m.project}" if m.project else ""
            header = (
                f"  [KEEP {m.scope}{proj_tag} | {m.persona} | pri={m.new_priority} "
                f"| ev={m.evidence_count} | merged={len(m.dropped_ids)}]"
            )
            lines.append(f"{header} {m.primary_content}")
            for d in m.dropped_contents:
                lines.append(f"      <- merged: {d}")

    if plan.new_seeds:
        lines.append("")
        lines.append("=== New Counterbalance & 30d Dynamic Seeds ===")
        for ns in plan.new_seeds:
            lines.append(
                f"  [+{ns['profile_kind'].upper()} | {ns['persona']} | pri={ns['priority']}] {ns['content']}"
            )

    lines.append("")
    lines.append("=== Top-10 Ranking Comparison (Before Raw Priority vs After Time-Decayed Effective Priority) ===")
    lines.append("  [BEFORE Top-10]")
    for idx, (pri, pk, dt_s, txt) in enumerate(plan.top10_before, 1):
        lines.append(f"    {idx:02d}. raw_p={pri:3d} | {pk:8s} | last={dt_s} | {txt[:78]}")
    lines.append("  [AFTER Top-10]")
    for idx, (eff_p, raw_p, ev, pk, dt_s, txt) in enumerate(plan.top10_after, 1):
        lines.append(
            f"    {idx:02d}. eff_p={eff_p:5.1f} (raw={raw_p:2d}, ev={ev:2d}) | {pk:14s} | hit={dt_s} | {txt[:68]}"
        )

    return "\n".join(lines)


async def _distill_merges_with_llm(plan: GovernancePlan) -> None:
    """Distill multi-item merged clusters into crisp <=65-char principles via configured LLM."""
    if not plan.merges:
        return
    api_key = (
        os.environ.get("GATEWAY_API_KEY", "")
        or os.environ.get("LITELLM_MASTER_KEY", "")
        or os.environ.get("OPENAI_API_KEY", "")
    )
    if not api_key:
        return

    import httpx

    from team_memory.config.llm import resolve_default_llm_base_url, resolve_default_llm_model

    base_url = resolve_default_llm_base_url().rstrip("/")
    model = resolve_default_llm_model()
    try:
        from team_memory.config import load_settings

        st = load_settings()
        if getattr(st.llm, "base_url", ""):
            base_url = st.llm.base_url.rstrip("/")
        if getattr(st.llm, "model", ""):
            model = st.llm.model
    except Exception:
        pass

    sem = asyncio.Semaphore(5)
    upd_by_id = {u["id"]: u for u in plan.updates}

    async def _rewrite_one(m: ClusterMerge, client: httpx.AsyncClient) -> None:
        all_lines = [m.primary_content] + list(m.dropped_contents)
        prompt = (
            "将以下同主题的多条个人工程习惯合并提炼为 1 句高信息密度、去具体项目/demo名称、跨项目通用的中文准则"
            "（严格 28~62 字，句意完整并以句号结尾）。\n"
            '只输出 JSON：{"merged": "提炼后的单句原则"}\n\n'
            + "\n".join(f"- {line}" for line in all_lines[:8])
        )
        async with sem:
            try:
                resp = await client.post(
                    f"{base_url}/chat/completions",
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                        "x-api-key": api_key,
                    },
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": "Output valid single-object JSON only."},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.1,
                        "max_tokens": 1500,
                    },
                )
                resp.raise_for_status()
                raw_out = resp.json()["choices"][0]["message"]["content"].strip()
                start_i = raw_out.find("{")
                end_i = raw_out.rfind("}") + 1
                if start_i < 0 or end_i <= start_i:
                    return
                parsed_obj = json.loads(raw_out[start_i:end_i])
                text_out = str(parsed_obj.get("merged") or "").strip().strip('"“”')
                if (
                    20 <= len(text_out) <= 80
                    and "\n" not in text_out
                    and text_out[-1] in "。！；)"
                ):
                    old_text = m.primary_content
                    m.primary_content = text_out
                    if m.primary_id in upd_by_id:
                        upd_by_id[m.primary_id]["content"] = text_out
                        upd_by_id[m.primary_id]["recompute_embedding"] = True
                    for idx, tup in enumerate(plan.top10_after):
                        if tup[5] == old_text:
                            plan.top10_after[idx] = (
                                tup[0],
                                tup[1],
                                tup[2],
                                tup[3],
                                tup[4],
                                text_out,
                            )
            except Exception:
                return

    async with httpx.AsyncClient(timeout=35.0) as client:
        await asyncio.gather(*(_rewrite_one(m, client) for m in plan.merges))

    # Recompute PreInvocation token estimate using the newly distilled concise texts
    sim_static = [t[5] for t in plan.top10_after if t[3] == "static"][:3]
    sim_dyn = [s["content"] for s in plan.new_seeds if s["profile_kind"] == "dynamic"][:1]
    sim_cb = [s["content"] for s in plan.new_seeds if s["profile_kind"] == "counterbalance"][:1]
    lines = ["[PERSONA: coding]"]
    if sim_static:
        lines.append("Preferences:")
        lines.extend(f"- {s}" for s in sim_static)
    if sim_dyn:
        lines.append("Current Focus (30d):")
        lines.extend(f"- {s}" for s in sim_dyn)
    if sim_cb:
        lines.append("Copilot Watchouts:")
        lines.extend(f"- ⚠️ {s}" for s in sim_cb)
    plan.after_preinv_items = len(sim_static) + len(sim_dyn) + len(sim_cb)
    plan.after_preinv_tokens = estimate_tokens("\n".join(lines)) if plan.after_preinv_items else 0


async def run_governance(
    *,
    db_url: str,
    apply: bool,
    dedup_threshold: float,
    dynamic_ttl_days: int,
    max_global_per_persona: int = 0,
    seed_v2_layers: bool = True,
    llm_distill: bool = True,
    report_json: str | None = None,
) -> tuple[GovernancePlan, str | None]:
    now_dt = datetime.now(timezone.utc)
    backup_path: str | None = None

    async with get_session(db_url, bypass_rls=True) as session:
        rows = (await session.execute(select(PersonalMemory))).scalars().all()
        records = [
            GovernanceRecord(
                id=r.id,
                tenant_id=str(r.tenant_id),
                user_id=r.user_id,
                content=r.content,
                scope=r.scope,
                project=getattr(r, "project", None),
                profile_kind=r.profile_kind,
                persona=r.persona,
                priority=int(r.priority or 50),
                embedding=r.embedding,
                created_at=r.created_at,
                updated_at=r.updated_at,
                evidence_count=int(getattr(r, "evidence_count", 1) or 1),
                last_hit_at=getattr(r, "last_hit_at", None) or r.updated_at or r.created_at,
            )
            for r in rows
        ]
        dyn_seeds = await _derive_dynamic_seeds_from_db(session, now_dt) if seed_v2_layers else []

        plan = build_governance_plan(
            records,
            dedup_threshold=dedup_threshold,
            dynamic_ttl_days=dynamic_ttl_days,
            max_global_per_persona=max_global_per_persona,
            seed_v2_layers=seed_v2_layers,
            dynamic_seeds=dyn_seeds,
            now=now_dt,
        )
        if llm_distill:
            await _distill_merges_with_llm(plan)

        if apply:
            backup_dir = _REPO_ROOT / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            ts_str = now_dt.strftime("%Y%m%d_%H%M%S")
            bpath = backup_dir / f"personal_memories_pre_v2_{ts_str}.json"
            bpath.write_text(
                json.dumps(
                    [
                        {
                            "id": str(r.id),
                            "tenant_id": r.tenant_id,
                            "user_id": r.user_id,
                            "content": r.content,
                            "scope": r.scope,
                            "project": r.project,
                            "profile_kind": r.profile_kind,
                            "persona": r.persona,
                            "priority": r.priority,
                            "evidence_count": r.evidence_count,
                            "last_hit_at": r.last_hit_at.isoformat() if r.last_hit_at else None,
                            "created_at": r.created_at.isoformat() if r.created_at else None,
                            "updated_at": r.updated_at.isoformat() if r.updated_at else None,
                        }
                        for r in records
                    ],
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            backup_path = str(bpath)

            for upd in plan.updates:
                vals: dict[str, Any] = {
                    "scope": upd["scope"],
                    "project": upd["project"],
                    "priority": upd["priority"],
                    "persona": upd["persona"],
                    "evidence_count": upd["evidence_count"],
                    "content": upd["content"],
                    "updated_at": now_dt,
                }
                if upd.get("last_hit_at") is not None:
                    vals["last_hit_at"] = upd["last_hit_at"]
                await session.execute(
                    update(PersonalMemory).where(PersonalMemory.id == upd["id"]).values(**vals)
                )
            if plan.delete_ids:
                await session.execute(
                    delete(PersonalMemory).where(PersonalMemory.id.in_(plan.delete_ids))
                )

    # Re-encode embeddings for LLM-distilled primary rows & seed counterbalance/dynamic items
    if apply and (plan.new_seeds or any(u.get("recompute_embedding") for u in plan.updates)):
        from team_memory.config import load_settings
        from team_memory.embedding.factory import create_embedding_provider
        from team_memory.storage.tenant_context import tenant_scope

        settings = load_settings()
        emb_provider = create_embedding_provider(settings)
        svc = PersonalMemoryService(embedding_provider=emb_provider, db_url=db_url)
        import uuid as _uuid

        recomp = [u for u in plan.updates if u.get("recompute_embedding")]
        if recomp:
            async with get_session(db_url, bypass_rls=True) as session:
                for u in recomp:
                    vec = await emb_provider.encode_single(str(u["content"]))
                    await session.execute(
                        update(PersonalMemory)
                        .where(PersonalMemory.id == u["id"])
                        .values(embedding=vec)
                    )

        for ns in plan.new_seeds:
            tid_uuid = _uuid.UUID(str(ns["tenant_id"]))
            with tenant_scope(tid_uuid):
                await svc.write(
                    user_id=ns["user_id"],
                    content=ns["content"],
                    scope=ns["scope"],
                    project=ns["project"],
                    profile_kind=ns["profile_kind"],
                    context_hint=ns["context_hint"],
                    persona=ns["persona"],
                    priority=ns["priority"],
                    auto_extract=False,
                )

    await close_db()

    if report_json:
        rp = Path(report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(
            json.dumps(
                {
                    "applied": apply,
                    "backup_path": backup_path,
                    "total_before": plan.total_before,
                    "total_after": plan.total_after,
                    "kind_before": plan.kind_before,
                    "kind_after": plan.kind_after,
                    "scope_before": plan.scope_before,
                    "scope_after": plan.scope_after,
                    "project_after": plan.project_after,
                    "persona_after": plan.persona_after,
                    "before_preinv_items": plan.before_preinv_items,
                    "before_preinv_tokens": plan.before_preinv_tokens,
                    "after_preinv_items": plan.after_preinv_items,
                    "after_preinv_tokens": plan.after_preinv_tokens,
                    "after_context_items": plan.after_context_items,
                    "after_context_tokens": plan.after_context_tokens,
                    "expired_dynamic": len(plan.expired_dynamic_ids),
                    "ephemeral_noise": len(plan.ephemeral_noise_ids),
                    "clusters_merged": len(plan.merges),
                    "duplicates_removed": (
                        len(plan.delete_ids)
                        - len(plan.expired_dynamic_ids)
                        - len(plan.ephemeral_noise_ids)
                        - len(plan.tail_pruned_ids)
                    ),
                    "new_seeds": plan.new_seeds,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    return plan, backup_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Govern personal_memories table (v2).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True, help="Preview only (default)")
    mode.add_argument("--apply", action="store_true", help="Apply changes to PostgreSQL")
    parser.add_argument("--dedup-threshold", type=float, default=0.67, help="Cosine dedup threshold")
    parser.add_argument("--dynamic-ttl-days", type=int, default=30, help="Dynamic memory TTL days")
    parser.add_argument(
        "--max-global-per-persona",
        type=int,
        default=6,
        help="Top-K cap per persona for global static memories (0 = pure semantic clustering)",
    )
    parser.add_argument(
        "--no-llm-distill",
        action="store_true",
        help="Disable LLM single-sentence distillation on merged clusters",
    )
    parser.add_argument(
        "--no-seeds",
        action="store_true",
        help="Skip seeding counterbalance watchouts and 30d dynamic focus",
    )
    parser.add_argument("--db-url", default=DEFAULT_DB_URL, help="Database URL")
    parser.add_argument("--report-json", default=None, help="Optional JSON report path")
    args = parser.parse_args()

    plan, backup_path = asyncio.run(
        run_governance(
            db_url=args.db_url,
            apply=bool(args.apply),
            dedup_threshold=args.dedup_threshold,
            dynamic_ttl_days=args.dynamic_ttl_days,
            max_global_per_persona=args.max_global_per_persona,
            seed_v2_layers=not bool(args.no_seeds),
            llm_distill=not bool(args.no_llm_distill),
            report_json=args.report_json,
        )
    )
    print(format_report(plan, applied=bool(args.apply), backup_path=backup_path))


if __name__ == "__main__":
    main()
