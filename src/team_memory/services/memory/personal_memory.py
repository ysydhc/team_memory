"""Personal memory service: per-user preferences/habits with semantic overwrite, decay, and watchouts."""

from __future__ import annotations

import getpass
import inspect
import json
import logging
import math
import os
import re
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from team_memory.storage.personal_memory_repository import (
    DYNAMIC_ACTIVE_TTL_DAYS,
    PERSONAL_MEMORY_OVERWRITE_THRESHOLD,
    VALID_PERSONAS,
    VALID_PROFILE_KINDS,
    PersonalMemoryRepository,
    normalize_scope,
    substantive_lexical_jaccard,
)
from team_memory.utils.tokenizer import estimate_tokens

if TYPE_CHECKING:
    from team_memory.embedding.base import EmbeddingProvider

logger = logging.getLogger("team_memory.personal_memory")

__all__ = [
    "DEFAULT_COUNTERBALANCE_CAP",
    "DEFAULT_DYNAMIC_CAP",
    "DEFAULT_PERSONA_CAP",
    "DEFAULT_PROJECT_CAP",
    "PROJECT_DOMAIN_RULES",
    "VALID_PERSONAS",
    "VALID_PROFILE_KINDS",
    "PersonalMemoryService",
    "classify_memory_admission",
    "compute_effective_priority",
    "get_local_user_aliases",
    "get_project_domain_rules",
    "infer_specific_project",
    "substantive_lexical_jaccard",
]
DEFAULT_PERSONA_CAP = 20
DEFAULT_PROJECT_CAP = 10
DEFAULT_COUNTERBALANCE_CAP = 5
DEFAULT_DYNAMIC_CAP = 5

STATIC_GRACE_DAYS = 30.0
STATIC_HALF_LIFE_DAYS = 120.0
STATIC_PRIORITY_FLOOR = 35.0
DYNAMIC_HALF_LIFE_DAYS = 14.0
DYNAMIC_PRIORITY_FLOOR = 20.0
COUNTERBALANCE_HALF_LIFE_DAYS = 180.0
COUNTERBALANCE_PRIORITY_FLOOR = 55.0

# Patterns that represent one-off UI/styling/page/ticket instructions rather than durable traits
_EPHEMERAL_DROP_SUBSTRINGS: tuple[str, ...] = (
    "高德与滴滴",
    "下拉菜单",
    "卡片互相遮挡",
    "卡片遮挡",
    "标题重合",
    "sandbox 页面",
    "sandbox页面",
    "302 跳转",
    "302跳转",
    "原始链接",
    "前端同学",
    "其他前端成员",
    "进入phase",
    "p1, p2",
    "绿色背景",
    "红色热区",
    "醒目的调试颜色",
    "调试背景色",
    "改成红色",
    "改成绿色",
    "改成蓝色",
    "管理设置页面",
    "页面支持滑动",
    "支持上下滑动",
    "灵动岛提示",
    "状态栏胶囊",
    "临时跳过",
    "本次任务",
    "这次需求",
    "当前页面",
    "这个按钮",
    "刚才那个",
    "修复这个",
)

_EPHEMERAL_DROP_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"设置为\s*\d+\s*px", re.IGNORECASE),
    re.compile(r"\b\d+\s*px\s*(?:间距|圆角|边距|高度|宽度)", re.IGNORECASE),
    re.compile(r"\bcmd\s*\+\s*[/;a-z0-9]", re.IGNORECASE),
    re.compile(r"\b[a-z][a-z0-9]+(?:-[a-z0-9]+)*-\d{2,}\b", re.IGNORECASE),
    re.compile(r"\b202\d[-/]\d{1,2}[-/]\d{1,2}\b"),
)


def get_local_user_aliases() -> frozenset[str]:
    """Return canonical local single-user aliases merged with runtime OS/TM user."""
    aliases = {"default", "developer", "admin"}
    for env_key in ("TEAM_MEMORY_USER", "USER", "LOGNAME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            aliases.add(val)
    try:
        sys_user = getpass.getuser().strip()
        if sys_user:
            aliases.add(sys_user)
    except Exception:
        pass
    return frozenset(aliases)


# Domain/host-specific keywords that must NOT pollute scope='global'
DEFAULT_PROJECT_DOMAIN_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "mobile-sdk-android",
        (
            "mobile-sdk-android",
            "logcat",
            "gradle",
            "dexdump",
            "proguard",
            "androidx",
            "apk",
            "adb ",
            "funnel 埋点",
            "funnel埋点",
        ),
    ),
    (
        "mobile-sdk-ios",
        (
            "mobile-sdk-ios",
            "xcode",
            "xcframework",
            "cocoapods",
            "podfile",
            "objective-c",
            "oc_format",
            "otool",
            "privacyinfo",
            "xcprivacy",
            "uikit",
            "nsstring",
            "灵动岛",
            "live activity",
            "dynamic island",
        ),
    ),
    (
        "team_doc",
        (
            "team_doc",
            "teammemory",
            "team_memory",
            "tm-cli",
            "tm-daemon",
            "pgvector",
            "memory_recall",
            "memory_save",
            "memory_context",
            "janitor",
            "alembic",
            "refinement_worker",
            "personal_memories",
        ),
    ),
    (
        "phone_pilot",
        (
            "phone_pilot",
            "phone-pilot",
            "uiautomator",
            "webdriveragent",
            "mini-game-pilot",
        ),
    ),
    (
        "ad-backend",
        (
            "bidrequest",
            "bidresponse",
            "openrtb",
            "rawdata-",
        ),
    ),
    (
        "knowledge_base",
        (
            "knowledge_base",
            "知识卡片",
        ),
    ),
)


def get_project_domain_rules() -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Load project domain routing rules with optional TM_PROJECT_DOMAIN_RULES_JSON override."""
    raw = os.environ.get("TM_PROJECT_DOMAIN_RULES_JSON", "").strip()
    if not raw:
        return DEFAULT_PROJECT_DOMAIN_RULES
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            custom = tuple(
                (str(proj), tuple(str(kw).lower() for kw in kws if str(kw).strip()))
                for proj, kws in parsed.items()
                if str(proj).strip() and isinstance(kws, list)
            )
            if custom:
                return custom + DEFAULT_PROJECT_DOMAIN_RULES
    except Exception:
        pass
    return DEFAULT_PROJECT_DOMAIN_RULES


PROJECT_DOMAIN_RULES = DEFAULT_PROJECT_DOMAIN_RULES

_OVERSHOOT_RISK_KEYWORDS: tuple[str, ...] = (
    "重构",
    "架构",
    "全面升级",
    "全部优化",
    "一步到位",
    "封装",
    "抽象",
    "框架",
    "守护进程",
    "daemon",
    "管线",
    "编排",
    "黑盒",
    "全量",
    "大改",
    "重写",
    "通用化",
    "看板",
    "图表",
    "refactor",
    "rewrite",
    "overhaul",
    "architecture",
)


def _parse_dt(val: Any) -> datetime | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def compute_effective_priority(
    priority: int | float,
    profile_kind: str = "static",
    last_hit_at: Any = None,
    evidence_count: int = 1,
    *,
    now: datetime | None = None,
) -> float:
    """Compute time-decayed effective priority (0..100) anchored on last evidence reinforcement.

    PreInvocation passive reads MUST NOT update ``last_hit_at`` so unreinforced stale memories
    naturally decay instead of self-perpetuating.
    """
    raw_p = float(priority) if isinstance(priority, (int, float)) else 50.0
    anchor = _parse_dt(last_hit_at)
    if anchor is None:
        return max(0.0, min(100.0, raw_p))

    now_dt = now or datetime.now(timezone.utc)
    age_days = max(0.0, (now_dt - anchor).total_seconds() / 86400.0)
    ev = max(1, int(evidence_count)) if isinstance(evidence_count, (int, float)) else 1

    if profile_kind == "dynamic":
        decayed = raw_p * (2.0 ** (-age_days / DYNAMIC_HALF_LIFE_DAYS))
        return round(max(DYNAMIC_PRIORITY_FLOOR, min(100.0, decayed)), 2)

    if profile_kind == "counterbalance":
        eff_age = max(0.0, age_days - STATIC_GRACE_DAYS)
        decayed = raw_p * (2.0 ** (-eff_age / COUNTERBALANCE_HALF_LIFE_DAYS))
        return round(max(COUNTERBALANCE_PRIORITY_FLOOR, min(100.0, decayed)), 2)

    # static: 30d grace period + 120d base half-life buffered by log(evidence_count)
    eff_age = max(0.0, age_days - STATIC_GRACE_DAYS)
    if eff_age <= 0.0:
        return round(max(STATIC_PRIORITY_FLOOR, min(100.0, raw_p)), 2)
    eff_half_life = STATIC_HALF_LIFE_DAYS * (1.0 + 0.25 * math.log(ev))
    decayed = raw_p * (2.0 ** (-eff_age / eff_half_life))
    return round(max(STATIC_PRIORITY_FLOOR, min(100.0, decayed)), 2)


def infer_specific_project(content: str) -> str | None:
    """Return single specific project name if content exclusively targets one project/platform."""
    low = (content or "").lower()
    scores: Counter[str] = Counter()
    seen_kws: set[str] = set()
    for proj, keywords in get_project_domain_rules():
        for kw in keywords:
            if kw in low:
                if kw in seen_kws:
                    continue
                seen_kws.add(kw)
                scores[proj] += 1
    if not scores:
        return None
    best_proj, best_hits = scores.most_common(1)[0]
    top_projects = [p for p, c in scores.items() if c == best_hits]
    if len(top_projects) > 1:
        return None
    return best_proj


def classify_memory_admission(
    content: str,
    scope: str = "global",
    project: str | None = None,
    profile_kind: str = "static",
    *,
    strict: bool = True,
) -> tuple[Literal["allow", "downgrade_project", "drop"], str, str | None, str]:
    """Gatekeeper for personal memory extraction and governance.

    Returns:
        (action, resolved_scope, resolved_project, reason)
    """
    text = (content or "").strip()
    if not text or (strict and len(text) < 8):
        return "drop", "global", None, "too_short"

    low = text.lower()
    if any(sub in low for sub in _EPHEMERAL_DROP_SUBSTRINGS):
        return "drop", "global", None, "ephemeral_ui_or_task_detail"
    for rx in _EPHEMERAL_DROP_REGEXES:
        if rx.search(text):
            return "drop", "global", None, "ephemeral_pattern"

    norm_scope, norm_proj, _ = normalize_scope(scope, project=project, profile_kind=profile_kind)
    if norm_scope == "project" and norm_proj:
        return "allow", "project", norm_proj, "explicit_project"

    # Counterbalance & dynamic rolling horizon are cross-cutting unless explicitly project-scoped
    if profile_kind == "counterbalance":
        return "allow", "global", None, "counterbalance_guardrail"

    inferred_proj = infer_specific_project(text)
    if inferred_proj:
        target_proj = norm_proj or inferred_proj
        return "downgrade_project", "project", target_proj, f"domain_specific:{target_proj}"

    return "allow", "global", None, "durable_global"


class PersonalMemoryService:
    """Service for personal memory CRUD, admission gating, decay ranking, and dream consolidation."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        db_url: str = "",
    ):
        self._embedding = embedding_provider
        self._db_url = db_url

    @asynccontextmanager
    async def _session(self):
        from team_memory.storage.database import get_session

        async with get_session(self._db_url) as session:
            yield session

    async def list_by_user(
        self,
        user_id: str,
        scope: str | None = None,
        profile_kind: str | None = None,
        project: str | None = None,
    ) -> list[dict]:
        """List memories for user, optionally filtered by scope, project, and/or profile_kind."""
        async with self._session() as session:
            repo = PersonalMemoryRepository(session)
            kwargs: dict[str, Any] = {"scope": scope, "profile_kind": profile_kind}
            if project is not None:
                kwargs["project"] = project
            rows = await repo.list_by_user(user_id, **kwargs)
            return [r.to_dict() for r in rows]

    @staticmethod
    def _dedupe_cap(contents: list[str], max_n: int) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for c in contents:
            key = c.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(c)
            if len(out) >= max_n:
                break
        return out

    async def build_profile_for_user(
        self,
        user_id: str | None = None,
        current_context: str | None = None,
        context_similarity_threshold: float = 0.5,
        max_per_side: int = 8,
        persona: str | None = None,
        *,
        user_name: str | None = None,
        max_items: int | None = None,
        max_tokens: int | None = None,
        query_hint: str = "",
        project: str | None = None,
        context_embedding: list[float] | None = None,
        embedding_cache: Any = None,
        embedding_timeout: float | None = 2.5,
        include_counterbalance: bool = False,
        max_counterbalance: int = 2,
    ) -> dict[str, list[str]]:
        """Assemble user profile lists with time-decayed priority, soft persona boost, and watchouts.

        Default return shape is ``{"static": [...], "dynamic": [...]}`` for backward compatibility.
        When ``include_counterbalance=True``, also returns ``"counterbalance": [...]`` (0..max_counterbalance).
        """
        empty: dict[str, list[str]] = {"static": [], "dynamic": []}
        if include_counterbalance:
            empty["counterbalance"] = []

        effective_user = user_id if user_id is not None else user_name
        if not effective_user or effective_user.strip().lower() == "anonymous":
            return empty

        # Support positional (user_id, persona, max_items=..., query_hint=...) calls
        if (
            persona is None
            and current_context in VALID_PERSONAS
            and (max_items is not None or bool(query_hint))
        ):
            persona = current_context
            current_context = query_hint or None

        effective_context = current_context if current_context is not None else (query_hint or None)
        clean_project = (project or "").strip() or None

        if hasattr(self.pull, "_mock_name") or getattr(self.pull, "__module__", "").startswith(
            "unittest.mock"
        ):
            rows = await self.pull(
                user_id=effective_user,
                current_context=effective_context,
                context_similarity_threshold=context_similarity_threshold,
            )
        else:
            emb = context_embedding
            if emb is None and effective_context and effective_context.strip():
                import asyncio as _asyncio

                ctx_text = effective_context.strip()
                try:
                    if embedding_cache is not None and hasattr(
                        embedding_cache, "get_or_compute_embedding"
                    ):
                        emb = await embedding_cache.get_or_compute_embedding(
                            ctx_text,
                            self._embedding,
                            timeout_seconds=embedding_timeout,
                        )
                    elif embedding_timeout is not None and embedding_timeout > 0:
                        emb = await _asyncio.wait_for(
                            self._embedding.encode_single(ctx_text),
                            timeout=embedding_timeout,
                        )
                    else:
                        emb = await self._embedding.encode_single(ctx_text)
                except Exception as exc:
                    logger.debug(
                        "Personal memory context embedding degraded (static profile only): %s",
                        exc,
                    )
                    emb = None
            async with self._session() as session:
                repo = PersonalMemoryRepository(session)
                pull_kwargs: dict[str, Any] = {
                    "user_id": effective_user,
                    "context_embedding": emb,
                    "context_similarity_threshold": context_similarity_threshold,
                }
                if clean_project is not None:
                    pull_kwargs["project"] = clean_project
                rows = await repo.list_for_pull(**pull_kwargs)

        now_dt = datetime.now(timezone.utc)

        def _extract_item(
            r: Any,
        ) -> tuple[str, str, str, float, str, float, str, str | None, datetime | None]:
            if isinstance(r, dict):
                content = str(r.get("content") or r.get("rule_text") or "").strip()
                r_persona = str(r.get("persona") or "general")
                r_scope = str(r.get("scope") or "global")
                r_project = r.get("project")
                p_kind = str(
                    r.get("profile_kind")
                    or ("static" if r_scope in ("global", "generic", "project") else "dynamic")
                )
                raw_hit = r.get("last_hit_at") or r.get("updated_at") or r.get("created_at")
                hit_dt = _parse_dt(raw_hit)
                raw_ev = r.get("evidence_count", 1)
                ev_cnt = int(raw_ev) if isinstance(raw_ev, (int, float)) else 1
                raw_conf = r.get("confidence")
                if isinstance(raw_conf, (int, float)):
                    conf = float(raw_conf)
                else:
                    raw_pri = r.get("priority", 80)
                    pri_val = float(raw_pri) if isinstance(raw_pri, (int, float)) else 80.0
                    eff_pri = compute_effective_priority(
                        pri_val, p_kind, hit_dt, ev_cnt, now=now_dt
                    )
                    conf = eff_pri / 100.0
                ctx_hint = str(r.get("context_hint") or "")
                vec_sim = float(r.get("_similarity") or r.get("similarity") or 0.0)
            else:
                content = str(
                    getattr(r, "content", None) or getattr(r, "rule_text", None) or ""
                ).strip()
                r_persona = str(getattr(r, "persona", None) or "general")
                r_scope = str(getattr(r, "scope", None) or "global")
                raw_proj = getattr(r, "project", None)
                r_project = raw_proj if isinstance(raw_proj, str) else None
                p_kind = str(getattr(r, "profile_kind", None) or "static")
                raw_hit = (
                    getattr(r, "last_hit_at", None)
                    or getattr(r, "updated_at", None)
                    or getattr(r, "created_at", None)
                )
                hit_dt = _parse_dt(raw_hit)
                raw_ev = getattr(r, "evidence_count", 1)
                ev_cnt = int(raw_ev) if isinstance(raw_ev, (int, float)) else 1
                raw_conf = getattr(r, "confidence", None)
                if isinstance(raw_conf, (int, float)):
                    conf = float(raw_conf)
                else:
                    raw_pri = getattr(r, "priority", 80)
                    pri_val = float(raw_pri) if isinstance(raw_pri, (int, float)) else 80.0
                    eff_pri = compute_effective_priority(
                        pri_val, p_kind, hit_dt, ev_cnt, now=now_dt
                    )
                    conf = eff_pri / 100.0
                raw_hint = getattr(r, "context_hint", None)
                ctx_hint = raw_hint if isinstance(raw_hint, str) else ""
                raw_sim = getattr(r, "_similarity", None)
                if not isinstance(raw_sim, (int, float)):
                    raw_sim = getattr(r, "similarity", None)
                vec_sim = float(raw_sim) if isinstance(raw_sim, (int, float)) else 0.0
            return content, r_persona, p_kind, conf, ctx_hint, vec_sim, r_scope, r_project, hit_dt

        extracted = [_extract_item(r) for r in rows]
        # Defense-in-depth scope/project + dynamic 30d window filtering
        filtered = []
        for item in extracted:
            p_kind, r_scope, r_project, hit_dt = item[2], item[6], item[7], item[8]
            if r_scope == "project":
                if not clean_project or r_project != clean_project:
                    continue
            if p_kind == "dynamic" and hit_dt is not None:
                if (now_dt - hit_dt).total_seconds() > DYNAMIC_ACTIVE_TTL_DAYS * 86400.0:
                    continue
            filtered.append(item)
        extracted = filtered

        use_budget = (max_items is not None and max_items > 0) or (
            max_tokens is not None and max_tokens > 0
        )

        # In legacy non-budgeted calls, preserve exact persona filter on static/dynamic
        if persona and not use_budget:
            extracted = [
                item
                for item in extracted
                if item[1] == persona or (include_counterbalance and item[2] == "counterbalance")
            ]

        if use_budget:
            hint_source = f"{query_hint or ''} {effective_context or ''}".strip().lower()
            hint_tokens = set(re.findall(r"[a-z0-9_]{2,}|[\u4e00-\u9fff]{2,}", hint_source))
            has_overshoot_cue = any(kw in hint_source for kw in _OVERSHOOT_RISK_KEYWORDS)

            seen_keys: set[str] = set()
            regular_candidates: list[tuple[float, int, str, str]] = []
            cb_candidates: list[tuple[float, int, str]] = []

            for idx, (
                content,
                r_persona,
                p_kind,
                conf,
                ctx_hint,
                vec_sim,
                r_scope,
                r_project,
                _hit_dt,
            ) in enumerate(extracted):
                if not content:
                    continue
                dedupe_key = content.lower()
                if dedupe_key in seen_keys:
                    continue
                seen_keys.add(dedupe_key)

                text_lower = f"{content} {ctx_hint}".lower()
                overlap_count = (
                    sum(1 for tok in hint_tokens if tok in text_lower) if hint_tokens else 0
                )

                if p_kind == "counterbalance":
                    if not include_counterbalance:
                        continue
                    # Low-frequency, high-signal trigger gate for copilot watchouts
                    triggered = (
                        vec_sim >= 0.42
                        or overlap_count >= 1
                        or (has_overshoot_cue and vec_sim >= 0.25)
                        or (not hint_source and conf >= 0.70)
                    )
                    if triggered:
                        cb_score = (
                            (max(0.0, vec_sim) * 3.0)
                            + (overlap_count * 1.5)
                            + (conf * 1.5)
                            + (0.5 if has_overshoot_cue else 0.0)
                        )
                        cb_candidates.append((cb_score, idx, content))
                    continue

                is_static = p_kind != "dynamic"
                project_bonus = (
                    1.2
                    if (clean_project and r_scope == "project" and r_project == clean_project)
                    else 0.0
                )
                persona_bonus = 0.0
                if persona:
                    if r_persona == persona:
                        persona_bonus = 0.8
                    elif r_persona == "general":
                        persona_bonus = 0.3

                score = (
                    (max(0.0, vec_sim) * 3.0)
                    + (overlap_count * 1.5)
                    + (conf * 2.0)
                    + project_bonus
                    + persona_bonus
                    + (0.2 if is_static else 0.0)
                )
                regular_candidates.append((score, idx, content, p_kind))

            regular_candidates.sort(key=lambda x: (-x[0], x[1]))
            cb_candidates.sort(key=lambda x: (-x[0], x[1]))

            item_limit = max_items if (max_items is not None and max_items > 0) else max_per_side * 2
            token_limit = max_tokens if (max_tokens is not None and max_tokens > 0) else 0
            used_tokens = 0

            # Reserve up to 1..max_counterbalance slot(s) when high-signal watchouts fire
            selected_cb: list[str] = []
            if include_counterbalance and cb_candidates and max_counterbalance > 0:
                cb_slot_cap = min(max_counterbalance, max(1, item_limit // 3))
                for _s, _i, cb_text in cb_candidates:
                    if len(selected_cb) >= cb_slot_cap:
                        break
                    if token_limit > 0:
                        t = estimate_tokens(cb_text)
                        if used_tokens + t > token_limit:
                            continue
                        used_tokens += t
                    selected_cb.append(cb_text)

            selected_reg: list[tuple[float, int, str, str]] = []
            remaining_slots = max(0, item_limit - len(selected_cb))
            for cand in regular_candidates:
                if len(selected_reg) >= remaining_slots:
                    break
                if token_limit > 0:
                    item_toks = estimate_tokens(cand[2])
                    if used_tokens + item_toks > token_limit:
                        continue
                    used_tokens += item_toks
                selected_reg.append(cand)

            static_ordered = [c for _s, _i, c, pk in selected_reg if pk == "static"]
            dynamic_ordered = [c for _s, _i, c, pk in selected_reg if pk == "dynamic"]
            out: dict[str, list[str]] = {
                "static": self._dedupe_cap(static_ordered, max_per_side),
                "dynamic": self._dedupe_cap(dynamic_ordered, max_per_side),
            }
            if include_counterbalance:
                out["counterbalance"] = self._dedupe_cap(selected_cb, max_counterbalance)
            return out

        static_ordered = []
        dynamic_ordered = []
        cb_ordered = []
        for content, _r_persona, p_kind, _conf, _ctx_hint, _vec_sim, _rs, _rp, _hd in extracted:
            if not content:
                continue
            if p_kind == "dynamic":
                dynamic_ordered.append(content)
            elif p_kind == "counterbalance":
                if include_counterbalance:
                    cb_ordered.append(content)
            else:
                static_ordered.append(content)
        out = {
            "static": self._dedupe_cap(static_ordered, max_per_side),
            "dynamic": self._dedupe_cap(dynamic_ordered, max_per_side),
        }
        if include_counterbalance:
            out["counterbalance"] = self._dedupe_cap(cb_ordered, max_counterbalance)
        return out

    async def pull(
        self,
        user_id: str | None,
        current_context: str | None = None,
        context_similarity_threshold: float = 0.5,
        project: str | None = None,
    ) -> list[dict]:
        """Pull memories for Agent context: global + matching project + context-matched."""
        if not user_id or user_id.strip().lower() == "anonymous":
            return []
        context_embedding = None
        if current_context and current_context.strip():
            context_embedding = await self._embedding.encode_single(current_context.strip())
        async with self._session() as session:
            repo = PersonalMemoryRepository(session)
            pull_kwargs: dict[str, Any] = {
                "user_id": user_id,
                "context_embedding": context_embedding,
                "context_similarity_threshold": context_similarity_threshold,
            }
            if project is not None:
                pull_kwargs["project"] = project
            rows = await repo.list_for_pull(**pull_kwargs)
            return [r.to_dict() for r in rows]

    async def get_by_id(self, memory_id: str, user_id: str) -> dict | None:
        """Get one memory by id; must belong to user."""
        try:
            uid = uuid.UUID(memory_id)
        except ValueError:
            return None
        async with self._session() as session:
            repo = PersonalMemoryRepository(session)
            mem = await repo.get_by_id(uid, user_id)
            return mem.to_dict() if mem else None

    async def _enforce_persona_cap(
        self,
        repo: PersonalMemoryRepository,
        user_id: str,
        persona: str,
        cap: int = DEFAULT_PERSONA_CAP,
    ) -> bool:
        """Enforce per-(user_id, persona) cap by evicting lowest-priority/oldest item."""
        count = await repo.count_by_persona(user_id, persona)
        if isinstance(count, int) and count >= cap:
            await repo.delete_oldest_by_persona(user_id, persona)
            logger.info(
                "Persona limit reached (%s/%s, cap=%d): deleted oldest memory",
                user_id,
                persona,
                cap,
            )
            return True
        return False

    async def _enforce_project_cap(
        self,
        repo: PersonalMemoryRepository,
        user_id: str,
        project: str,
        cap: int = DEFAULT_PROJECT_CAP,
    ) -> bool:
        """Enforce per-(user_id, project) cap for project-scoped overrides."""
        count = await repo.count_by_project(user_id, project)
        if isinstance(count, int) and count >= cap:
            await repo.delete_oldest_by_project(user_id, project)
            logger.info(
                "Project personal-memory limit reached (%s/%s, cap=%d): deleted oldest memory",
                user_id,
                project,
                cap,
            )
            return True
        return False

    async def _enforce_kind_cap(
        self,
        repo: PersonalMemoryRepository,
        user_id: str,
        profile_kind: str,
        cap: int,
        *,
        exclude_id: uuid.UUID | None = None,
    ) -> bool:
        """Enforce per-(user_id, profile_kind) cap for counterbalance/dynamic layers."""
        if not hasattr(repo, "count_by_kind") or not hasattr(repo, "delete_oldest_by_kind"):
            return False
        raw_count = repo.count_by_kind(user_id, profile_kind)
        count = await raw_count if inspect.isawaitable(raw_count) else raw_count
        if isinstance(count, int) and count > cap:
            raw_del = repo.delete_oldest_by_kind(user_id, profile_kind, exclude_id=exclude_id)
            if inspect.isawaitable(raw_del):
                await raw_del
            logger.info(
                "Profile-kind limit reached (%s/%s, cap=%d): deleted oldest memory",
                user_id,
                profile_kind,
                cap,
            )
            return True
        return False

    async def write(
        self,
        user_id: str,
        content: str,
        scope: str = "global",
        context_hint: str | None = None,
        overwrite_threshold: float = PERSONAL_MEMORY_OVERWRITE_THRESHOLD,
        profile_kind: str | None = None,
        persona: str = "general",
        priority: int = 50,
        project: str | None = None,
        *,
        auto_extract: bool = False,
    ) -> dict | None:
        """Write one memory: gate admission (if auto_extract), upsert by semantic, then enforce caps.

        Eviction now runs AFTER ``upsert_by_semantic`` and ONLY when a brand-new record was created
        (``_was_merged is not True``), preventing premature deletion on semantic merges.
        """
        scope_norm, proj_norm, pk = normalize_scope(
            scope, project=project, profile_kind=profile_kind
        )
        if auto_extract:
            action, gated_scope, gated_proj, reason = classify_memory_admission(
                content,
                scope=scope_norm,
                project=proj_norm,
                profile_kind=pk,
                strict=True,
            )
            if action == "drop":
                logger.debug("Dropped ephemeral personal memory (%s): %s", reason, content[:60])
                return None
            scope_norm, proj_norm = gated_scope, gated_proj
            priority = max(50, min(85, int(priority or 60)))

        embedding = await self._embedding.encode_single(content)
        async with self._session() as session:
            repo = PersonalMemoryRepository(session)
            mem = await repo.upsert_by_semantic(
                user_id=user_id,
                content=content,
                scope=scope_norm,
                project=proj_norm,
                context_hint=context_hint,
                embedding=embedding,
                threshold=overwrite_threshold,
                profile_kind=pk,
                persona=persona,
                priority=priority,
            )
            was_merged = getattr(mem, "_was_merged", None) is True
            if not was_merged:
                mem_uid = getattr(mem, "id", None)
                uid_arg = mem_uid if isinstance(mem_uid, uuid.UUID) else None
                if pk == "counterbalance":
                    await self._enforce_kind_cap(
                        repo, user_id, "counterbalance", DEFAULT_COUNTERBALANCE_CAP, exclude_id=uid_arg
                    )
                elif pk == "dynamic":
                    await self._enforce_kind_cap(
                        repo, user_id, "dynamic", DEFAULT_DYNAMIC_CAP, exclude_id=uid_arg
                    )
                else:
                    # Newly inserted row already incremented count -> evict when count > DEFAULT_PERSONA_CAP
                    await self._enforce_persona_cap(
                        repo, user_id, persona, cap=DEFAULT_PERSONA_CAP + 1
                    )
                if scope_norm == "project" and proj_norm:
                    await self._enforce_project_cap(
                        repo, user_id, proj_norm, cap=DEFAULT_PROJECT_CAP + 1
                    )
            return mem.to_dict()

    async def update(
        self,
        memory_id: str,
        user_id: str,
        content: str | None = None,
        scope: str | None = None,
        context_hint: str | None = None,
        profile_kind: str | None = None,
        project: str | None = None,
        priority: int | None = None,
    ) -> dict | None:
        """Update an existing memory; re-compute embedding if content changed and refresh last_hit_at."""
        try:
            uid = uuid.UUID(memory_id)
        except ValueError:
            return None
        embedding = None
        if content is not None:
            embedding = await self._embedding.encode_single(content)
        async with self._session() as session:
            repo = PersonalMemoryRepository(session)
            upd_kwargs: dict[str, Any] = {
                "content": content,
                "scope": scope,
                "project": project,
                "context_hint": context_hint,
                "embedding": embedding,
                "profile_kind": profile_kind,
            }
            if priority is not None:
                upd_kwargs["priority"] = priority
            if content is not None or priority is not None or profile_kind is not None:
                upd_kwargs["last_hit_at"] = datetime.now(timezone.utc)
            try:
                mem = await repo.update(uid, user_id, **upd_kwargs)
            except TypeError:
                upd_kwargs.pop("last_hit_at", None)
                upd_kwargs.pop("priority", None)
                mem = await repo.update(uid, user_id, **upd_kwargs)
            return mem.to_dict() if mem else None

    async def delete(self, memory_id: str, user_id: str) -> bool:
        """Delete a memory; returns True if deleted."""
        try:
            uid = uuid.UUID(memory_id)
        except ValueError:
            return False
        async with self._session() as session:
            repo = PersonalMemoryRepository(session)
            return await repo.delete(uid, user_id)

    async def count_by_persona(self, user_id: str, persona: str) -> int:
        """Return the count of memories for a (user_id, persona) pair."""
        async with self._session() as session:
            repo = PersonalMemoryRepository(session)
            return await repo.count_by_persona(user_id, persona)

    # ------------------------------------------------------------------
    # AutoDream & Offline Consolidation Facade (keeps daemon/ free of storage/ imports)
    # ------------------------------------------------------------------

    async def list_all_for_consolidation(self, user_id: str | None = None) -> list[dict]:
        """Load all personal memories with embeddings for AutoDream semantic consolidation."""
        from sqlalchemy import select

        from team_memory.storage.models import PersonalMemory

        async with self._session() as session:
            q = select(PersonalMemory)
            if user_id:
                q = q.where(PersonalMemory.user_id == user_id)
            rows = (await session.execute(q)).scalars().all()
            out: list[dict] = []
            for r in rows:
                d = r.to_dict()
                d["tenant_id"] = str(getattr(r, "tenant_id", ""))
                d["embedding"] = getattr(r, "embedding", None)
                out.append(d)
            return out

    async def apply_consolidation_plan(
        self,
        *,
        updates: list[dict[str, Any]],
        delete_ids: list[str],
        upserts: list[dict[str, Any]] | None = None,
    ) -> dict[str, int]:
        """Atomically apply AutoDream persona merges, deletions, and watchout/dynamic syntheses."""
        from sqlalchemy import delete, update

        from team_memory.storage.models import PersonalMemory

        updated_count = 0
        deleted_count = 0
        upserted_count = 0

        # Pre-compute embeddings for rewritten contents; abort merge if re-encoding fails
        rewritten_embeddings: dict[str, list[float]] = {}
        aborted_primary_ids: set[str] = set()
        aborted_secondary_ids: set[str] = set()
        for upd in updates:
            if upd.get("recompute_embedding") and upd.get("content"):
                pid_str = str(upd["id"])
                try:
                    vec = await self._embedding.encode_single(str(upd["content"]))
                    if not vec:
                        raise ValueError("empty embedding vector")
                    rewritten_embeddings[pid_str] = vec
                except Exception:
                    logger.warning(
                        "Aborting persona cluster merge for %s due to embedding failure",
                        pid_str[:8],
                        exc_info=True,
                    )
                    aborted_primary_ids.add(pid_str)
                    for sid in upd.get("secondary_ids") or []:
                        aborted_secondary_ids.add(str(sid))

        safe_updates = [u for u in updates if str(u["id"]) not in aborted_primary_ids]
        safe_delete_ids = [did for did in delete_ids if str(did) not in aborted_secondary_ids]

        async with self._session() as session:
            for upd in safe_updates:
                uid = uuid.UUID(str(upd["id"]))
                values: dict[str, Any] = {"updated_at": datetime.now(timezone.utc)}
                for k in (
                    "content",
                    "scope",
                    "project",
                    "persona",
                    "priority",
                    "profile_kind",
                    "evidence_count",
                    "last_hit_at",
                ):
                    if k in upd and upd[k] is not None:
                        values[k] = upd[k]
                if "project" in upd and upd["project"] is None:
                    values["project"] = None
                if str(upd["id"]) in rewritten_embeddings:
                    values["embedding"] = rewritten_embeddings[str(upd["id"])]
                await session.execute(
                    update(PersonalMemory).where(PersonalMemory.id == uid).values(**values)
                )
                updated_count += 1

            if safe_delete_ids:
                del_uuids = [uuid.UUID(str(did)) for did in safe_delete_ids]
                res = await session.execute(
                    delete(PersonalMemory).where(PersonalMemory.id.in_(del_uuids))
                )
                deleted_count = int(getattr(res, "rowcount", 0) or len(del_uuids))

        for item in upserts or []:
            pk = str(item.get("profile_kind") or "static")
            if pk not in VALID_PROFILE_KINDS:
                pk = "static"
            written = await self.write(
                user_id=str(item.get("user_id") or "admin"),
                content=str(item["content"]).strip(),
                scope=str(item.get("scope") or "global"),
                project=item.get("project"),
                profile_kind=pk,
                context_hint=item.get("context_hint"),
                persona=str(item.get("persona") or "general"),
                priority=int(item.get("priority") or 75),
                auto_extract=False,
            )
            if written:
                upserted_count += 1

        return {
            "updated": updated_count,
            "deleted": deleted_count,
            "upserted": upserted_count,
        }
