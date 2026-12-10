"""Personal memory repository -- CRUD + semantic overwrite for per-user memories."""

from __future__ import annotations

import math
import re
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, case, delete, desc, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from team_memory.storage.models import PersonalMemory

PERSONAL_MEMORY_OVERWRITE_THRESHOLD = 0.82
PERSONAL_MEMORY_GREY_THRESHOLD = 0.74
PERSONAL_MEMORY_LEXICAL_JACCARD = 0.42
DYNAMIC_ACTIVE_TTL_DAYS = 30

VALID_PERSONAS = ("coding", "debugging", "writing", "research", "general")
VALID_SCOPES = ("global", "project")
VALID_PROFILE_KINDS = ("static", "dynamic", "counterbalance")
_GLOBAL_COMPAT_SCOPES = ("global", "generic", "context")

_GENERIC_PERSONA_FILLERS = (
    "倾向于",
    "倾向",
    "偏好",
    "习惯于",
    "习惯",
    "要求",
    "喜欢",
    "总是",
    "优先",
    "坚持",
    "进行",
    "通过",
    "方式",
    "过程",
    "需要",
    "应该",
    "必须",
    "使用",
    "在开发",
    "开发中",
    "处理",
    "时候",
)

__all__ = [
    "DYNAMIC_ACTIVE_TTL_DAYS",
    "PERSONAL_MEMORY_GREY_THRESHOLD",
    "PERSONAL_MEMORY_LEXICAL_JACCARD",
    "PERSONAL_MEMORY_OVERWRITE_THRESHOLD",
    "VALID_PERSONAS",
    "VALID_PROFILE_KINDS",
    "VALID_SCOPES",
    "normalize_scope",
    "substantive_lexical_jaccard",
    "PersonalMemoryRepository",
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _substantive_tokens(text: str) -> set[str]:
    """Extract substantive ASCII tokens + CJK 2-grams after stripping generic persona framing."""
    cleaned = (text or "").strip().lower()
    for filler in _GENERIC_PERSONA_FILLERS:
        cleaned = cleaned.replace(filler, " ")
    tokens: set[str] = set(re.findall(r"[a-z0-9_-]{2,}", cleaned))
    for span in re.findall(r"[\u4e00-\u9fff]{2,}", cleaned):
        for i in range(len(span) - 1):
            tokens.add(span[i : i + 2])
    return tokens


def substantive_lexical_jaccard(a: str, b: str) -> float:
    """Compute Jaccard similarity over substantive domain/habit tokens."""
    ta = _substantive_tokens(a)
    tb = _substantive_tokens(b)
    if not ta or not tb:
        return 0.0
    union = ta | tb
    if not union:
        return 0.0
    return len(ta & tb) / len(union)


def normalize_scope(
    scope: str | None = None,
    *,
    project: str | None = None,
    profile_kind: str | None = None,
) -> tuple[str, str | None, str]:
    """Normalize (scope, project, profile_kind) into canonical values.

    Canonical scopes:
      - ``global``: cross-project personal preference (project=None)
      - ``project``: project-scoped personal override (project='<name>')

    Canonical profile_kinds:
      - ``static``: durable long-term preference/habit
      - ``dynamic``: rolling 30-day focus/context
      - ``counterbalance``: copilot watchout / anti-overshoot guardrail
    """
    raw_scope = (scope or "").strip().lower()
    clean_project = (project or "").strip() or None

    if profile_kind in VALID_PROFILE_KINDS:
        pk = profile_kind
    else:
        pk = "dynamic" if raw_scope == "context" else "static"

    if raw_scope == "project" and clean_project:
        return "project", clean_project, pk
    if raw_scope == "context" and clean_project:
        return "project", clean_project, pk
    if not raw_scope and clean_project:
        return "project", clean_project, pk
    # global / generic / context-without-project / project-without-name -> global
    return "global", None, pk


class PersonalMemoryRepository:
    """Repository for PersonalMemory CRUD and semantic overwrite."""

    def __init__(self, session: AsyncSession):
        self._session = session

    async def list_by_user(
        self,
        user_id: str,
        scope: str | None = None,
        profile_kind: str | None = None,
        project: str | None = None,
    ) -> list[PersonalMemory]:
        q = select(PersonalMemory).where(PersonalMemory.user_id == user_id)
        if scope:
            if scope == "global":
                q = q.where(PersonalMemory.scope.in_(("global", "generic")))
            else:
                q = q.where(PersonalMemory.scope == scope)
        if project:
            q = q.where(PersonalMemory.project == project)
        if profile_kind:
            q = q.where(PersonalMemory.profile_kind == profile_kind)
        q = q.order_by(desc(PersonalMemory.priority), desc(PersonalMemory.updated_at))
        result = await self._session.execute(q)
        return list(result.scalars().all())

    @staticmethod
    def _scope_filter(project: str | None):
        """Return SQLAlchemy filter matching global memories + matching project memories."""
        clean_proj = (project or "").strip() or None
        if clean_proj:
            return or_(
                PersonalMemory.scope.in_(_GLOBAL_COMPAT_SCOPES),
                and_(
                    PersonalMemory.scope == "project",
                    PersonalMemory.project == clean_proj,
                ),
            )
        return PersonalMemory.scope.in_(_GLOBAL_COMPAT_SCOPES)

    async def list_for_pull(
        self,
        user_id: str,
        context_embedding: list[float] | None = None,
        context_similarity_threshold: float = 0.5,
        project: str | None = None,
    ) -> list[PersonalMemory]:
        """Pull global + matching-project memories (static + active dynamic + counterbalance)."""
        scope_cond = self._scope_filter(project)
        dynamic_cutoff = _utcnow() - timedelta(days=DYNAMIC_ACTIVE_TTL_DAYS)
        dynamic_fresh_cond = (
            func.coalesce(
                PersonalMemory.last_hit_at,
                PersonalMemory.updated_at,
                PersonalMemory.created_at,
            )
            >= dynamic_cutoff
        )

        if not context_embedding:
            q_static = (
                select(PersonalMemory)
                .where(PersonalMemory.user_id == user_id)
                .where(scope_cond)
                .where(PersonalMemory.profile_kind == "static")
                .order_by(desc(PersonalMemory.priority), desc(PersonalMemory.updated_at))
            )
            q_dynamic = (
                select(PersonalMemory)
                .where(PersonalMemory.user_id == user_id)
                .where(scope_cond)
                .where(PersonalMemory.profile_kind == "dynamic")
                .where(dynamic_fresh_cond)
                .order_by(desc(PersonalMemory.priority), desc(PersonalMemory.updated_at))
            )
            q_cb = (
                select(PersonalMemory)
                .where(PersonalMemory.user_id == user_id)
                .where(scope_cond)
                .where(PersonalMemory.profile_kind == "counterbalance")
                .order_by(desc(PersonalMemory.priority), desc(PersonalMemory.updated_at))
            )
            static_rows = list((await self._session.execute(q_static)).scalars().all())
            dynamic_rows = list((await self._session.execute(q_dynamic)).scalars().all())
            cb_rows = list((await self._session.execute(q_cb)).scalars().all())
            return static_rows + dynamic_rows + cb_rows

        similarity_expr = (1 - PersonalMemory.embedding.cosine_distance(context_embedding)).label(
            "similarity"
        )
        q_static = (
            select(PersonalMemory, similarity_expr)
            .where(PersonalMemory.user_id == user_id)
            .where(scope_cond)
            .where(PersonalMemory.profile_kind == "static")
            .order_by(desc(PersonalMemory.priority), desc(PersonalMemory.updated_at))
        )
        res_static = await self._session.execute(q_static)
        static_rows = []
        for mem, sim in res_static.all():
            mem._similarity = float(sim) if sim is not None else 0.0
            static_rows.append(mem)

        q_dynamic = (
            select(PersonalMemory, similarity_expr)
            .where(PersonalMemory.user_id == user_id)
            .where(scope_cond)
            .where(PersonalMemory.profile_kind == "dynamic")
            .where(dynamic_fresh_cond)
            .where(PersonalMemory.embedding.is_not(None))
            .where(similarity_expr >= context_similarity_threshold)
            .order_by(desc(similarity_expr), desc(PersonalMemory.updated_at))
        )
        res_dynamic = await self._session.execute(q_dynamic)
        dynamic_items: list[PersonalMemory] = []
        for mem, sim in res_dynamic.all():
            mem._similarity = float(sim) if sim is not None else 0.0
            dynamic_items.append(mem)

        q_cb = (
            select(PersonalMemory, similarity_expr)
            .where(PersonalMemory.user_id == user_id)
            .where(scope_cond)
            .where(PersonalMemory.profile_kind == "counterbalance")
            .order_by(desc(PersonalMemory.priority), desc(PersonalMemory.updated_at))
        )
        res_cb = await self._session.execute(q_cb)
        cb_items: list[PersonalMemory] = []
        for mem, sim in res_cb.all():
            mem._similarity = float(sim) if sim is not None else 0.0
            cb_items.append(mem)

        return static_rows + dynamic_items + cb_items

    async def get_by_id(self, memory_id: uuid.UUID, user_id: str) -> PersonalMemory | None:
        result = await self._session.execute(
            select(PersonalMemory).where(
                PersonalMemory.id == memory_id,
                PersonalMemory.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    async def find_most_similar(
        self,
        user_id: str,
        embedding: list[float],
        threshold: float,
        profile_kind: str,
        *,
        scope: str | None = None,
        project: str | None = None,
        content_text: str | None = None,
        binary_quantize: bool | None = None,
        oversample: int | None = None,
    ) -> PersonalMemory | None:
        if not embedding:
            return None
        from sqlalchemy.orm import aliased

        from team_memory.storage.query_builders import (
            binary_quantize_hamming_distance,
            compute_bq_stage1_limit,
            enable_hnsw_iterative_scan,
            resolve_binary_quantize_settings,
        )

        enable_grey = bool(content_text and threshold > PERSONAL_MEMORY_GREY_THRESHOLD)
        min_sim = PERSONAL_MEMORY_GREY_THRESHOLD if enable_grey else threshold
        top_n = 5 if enable_grey else 1

        use_bq, bq_oversample = resolve_binary_quantize_settings(binary_quantize, oversample)
        if use_bq:
            await enable_hnsw_iterative_scan(self._session)
            stage1_limit = compute_bq_stage1_limit(limit=top_n, oversample=bq_oversample)
            bq_distance = binary_quantize_hamming_distance(PersonalMemory.embedding, embedding)
            stage1_q = (
                select(PersonalMemory)
                .where(PersonalMemory.user_id == user_id)
                .where(PersonalMemory.profile_kind == profile_kind)
                .where(PersonalMemory.embedding.is_not(None))
            )
            if scope == "project" and project:
                stage1_q = stage1_q.where(
                    PersonalMemory.scope == "project", PersonalMemory.project == project
                )
            elif scope == "global":
                stage1_q = stage1_q.where(PersonalMemory.scope.in_(("global", "generic")))
            candidates_cte = (
                stage1_q.order_by(bq_distance).limit(stage1_limit).cte("bq_pm_candidates")
            )
            pm_alias = aliased(PersonalMemory, candidates_cte)
            similarity_expr = (1 - pm_alias.embedding.cosine_distance(embedding)).label(
                "similarity"
            )
            q = (
                select(pm_alias, similarity_expr)
                .where(similarity_expr >= min_sim)
                .order_by(desc(similarity_expr))
                .limit(top_n)
            )
        else:
            similarity_expr = (1 - PersonalMemory.embedding.cosine_distance(embedding)).label(
                "similarity"
            )
            q = (
                select(PersonalMemory, similarity_expr)
                .where(PersonalMemory.user_id == user_id)
                .where(PersonalMemory.profile_kind == profile_kind)
                .where(PersonalMemory.embedding.is_not(None))
                .where(similarity_expr >= min_sim)
            )
            if scope == "project" and project:
                q = q.where(PersonalMemory.scope == "project", PersonalMemory.project == project)
            elif scope == "global":
                q = q.where(PersonalMemory.scope.in_(("global", "generic")))
            q = q.order_by(desc(similarity_expr)).limit(top_n)

        result = await self._session.execute(q)
        rows = result.all()
        for row in rows:
            cand = row[0]
            sim = float(row[1]) if len(row) > 1 and row[1] is not None else threshold
            if sim >= threshold:
                return cand
            if enable_grey and content_text:
                cand_text = str(getattr(cand, "content", "") or "")
                if (
                    substantive_lexical_jaccard(content_text, cand_text)
                    >= PERSONAL_MEMORY_LEXICAL_JACCARD
                ):
                    return cand
        return None

    async def create(
        self,
        user_id: str,
        content: str,
        scope: str = "global",
        context_hint: str | None = None,
        embedding: list[float] | None = None,
        profile_kind: str | None = None,
        persona: str = "general",
        priority: int = 50,
        project: str | None = None,
        evidence_count: int = 1,
        last_hit_at: datetime | None = None,
    ) -> PersonalMemory:
        scope_norm, proj_norm, pk = normalize_scope(
            scope, project=project, profile_kind=profile_kind
        )
        mem = PersonalMemory(
            user_id=user_id,
            content=content,
            scope=scope_norm,
            project=proj_norm,
            profile_kind=pk,
            context_hint=context_hint,
            embedding=embedding,
            persona=persona,
            priority=priority,
            evidence_count=max(1, int(evidence_count or 1)),
            last_hit_at=last_hit_at or _utcnow(),
        )
        mem._was_merged = False
        self._session.add(mem)
        await self._session.flush()
        return mem

    async def update(
        self,
        memory_id: uuid.UUID,
        user_id: str,
        content: str | None = None,
        scope: str | None = None,
        context_hint: str | None = None,
        embedding: list[float] | None = None,
        profile_kind: str | None = None,
        persona: str | None = None,
        priority: int | None = None,
        project: str | None = None,
        evidence_count: int | None = None,
        last_hit_at: datetime | None = None,
    ) -> PersonalMemory | None:
        mem = await self.get_by_id(memory_id, user_id)
        if mem is None:
            return None
        if content is not None:
            mem.content = content
        if scope is not None or project is not None:
            eff_scope = scope if scope is not None else getattr(mem, "scope", "global")
            eff_proj = project if project is not None else getattr(mem, "project", None)
            eff_pk = profile_kind if profile_kind is not None else getattr(mem, "profile_kind", "static")
            scope_norm, proj_norm, pk_norm = normalize_scope(
                eff_scope, project=eff_proj, profile_kind=eff_pk
            )
            mem.scope = scope_norm
            mem.project = proj_norm
            if profile_kind is not None:
                mem.profile_kind = pk_norm
        elif profile_kind is not None:
            mem.profile_kind = profile_kind
        if context_hint is not None:
            mem.context_hint = context_hint
        if embedding is not None:
            mem.embedding = embedding
        if persona is not None:
            mem.persona = persona
        if priority is not None:
            mem.priority = priority
        if evidence_count is not None:
            mem.evidence_count = max(1, int(evidence_count))
        if last_hit_at is not None:
            mem.last_hit_at = last_hit_at
        await self._session.flush()
        return mem

    async def delete(self, memory_id: uuid.UUID, user_id: str) -> bool:
        result = await self._session.execute(
            delete(PersonalMemory).where(
                PersonalMemory.id == memory_id,
                PersonalMemory.user_id == user_id,
            )
        )
        return result.rowcount > 0

    async def upsert_by_semantic(
        self,
        user_id: str,
        content: str,
        embedding: list[float],
        scope: str = "global",
        context_hint: str | None = None,
        threshold: float = PERSONAL_MEMORY_OVERWRITE_THRESHOLD,
        profile_kind: str | None = None,
        persona: str = "general",
        priority: int = 50,
        project: str | None = None,
    ) -> PersonalMemory:
        """Insert or overwrite by semantic/grey-zone similarity within (scope, project, profile_kind)."""
        scope_norm, proj_norm, pk = normalize_scope(
            scope, project=project, profile_kind=profile_kind
        )
        try:
            existing = await self.find_most_similar(
                user_id,
                embedding,
                threshold,
                pk,
                scope=scope_norm,
                project=proj_norm,
                content_text=content,
            )
        except TypeError:
            existing = await self.find_most_similar(
                user_id,
                embedding,
                threshold,
                pk,
                scope=scope_norm,
                project=proj_norm,
            )

        if existing:
            raw_prev_pri = getattr(existing, "priority", 50)
            prev_pri = int(raw_prev_pri) if isinstance(raw_prev_pri, (int, float)) else 50
            in_pri = int(priority or 50)
            raw_ev = getattr(existing, "evidence_count", 1)
            prev_ev = max(1, int(raw_ev)) if isinstance(raw_ev, (int, float)) else 1
            new_ev = prev_ev + 1
            # Diminishing boost: +10 on 1st repeat (prev_ev=1), tapering to +7, +6, +5...; cap auto-boost at 95
            boost = max(2, int(round(10.0 / math.sqrt(prev_ev))))
            cap_pri = max(95, prev_pri)
            boosted_priority = min(cap_pri, max(prev_pri, in_pri) + boost)

            # Keep richer existing wording if incoming phrasing is significantly shorter and less informative
            existing_text = str(getattr(existing, "content", "") or "").strip()
            chosen_content = content
            chosen_emb = embedding
            if existing_text and len(content.strip()) < int(len(existing_text) * 0.7):
                chosen_content = existing_text
                existing_emb = getattr(existing, "embedding", None)
                if existing_emb is not None:
                    chosen_emb = existing_emb

            await self.update(
                existing.id,
                user_id,
                content=chosen_content,
                scope=scope_norm,
                project=proj_norm,
                context_hint=context_hint,
                embedding=chosen_emb,
                profile_kind=pk,
                persona=persona,
                priority=boosted_priority,
                evidence_count=new_ev,
                last_hit_at=_utcnow(),
            )
            await self._session.refresh(existing)
            existing._was_merged = True
            return existing

        return await self.create(
            user_id=user_id,
            content=content,
            scope=scope_norm,
            project=proj_norm,
            context_hint=context_hint,
            embedding=embedding,
            profile_kind=pk,
            persona=persona,
            priority=priority,
            evidence_count=1,
            last_hit_at=_utcnow(),
        )

    async def count_by_persona(self, user_id: str, persona: str) -> int:
        """Count memories for a (user_id, persona) pair."""
        q = (
            select(func.count())
            .select_from(PersonalMemory)
            .where(PersonalMemory.user_id == user_id)
            .where(PersonalMemory.persona == persona)
        )
        result = await self._session.execute(q)
        return result.scalar_one()

    async def delete_oldest_by_persona(self, user_id: str, persona: str) -> bool:
        """Delete the lowest-priority/oldest memory for a (user_id, persona) pair."""
        q = (
            select(PersonalMemory.id)
            .where(PersonalMemory.user_id == user_id)
            .where(PersonalMemory.persona == persona)
            .order_by(
                case((PersonalMemory.profile_kind == "dynamic", 0), else_=1).asc(),
                PersonalMemory.priority.asc(),
                PersonalMemory.created_at.asc(),
            )
            .limit(1)
        )
        result = await self._session.execute(q)
        oldest_id = result.scalar_one_or_none()
        if oldest_id is None:
            return False
        await self._session.execute(delete(PersonalMemory).where(PersonalMemory.id == oldest_id))
        return True

    async def count_by_kind(self, user_id: str, profile_kind: str) -> int:
        """Count memories for a (user_id, profile_kind) pair."""
        q = (
            select(func.count())
            .select_from(PersonalMemory)
            .where(PersonalMemory.user_id == user_id)
            .where(PersonalMemory.profile_kind == profile_kind)
        )
        result = await self._session.execute(q)
        return result.scalar_one()

    async def delete_oldest_by_kind(
        self,
        user_id: str,
        profile_kind: str,
        *,
        exclude_id: uuid.UUID | None = None,
    ) -> bool:
        """Delete the lowest-priority/oldest memory for a (user_id, profile_kind) pair."""
        q = (
            select(PersonalMemory.id)
            .where(PersonalMemory.user_id == user_id)
            .where(PersonalMemory.profile_kind == profile_kind)
        )
        if exclude_id is not None:
            q = q.where(PersonalMemory.id != exclude_id)
        q = q.order_by(
            PersonalMemory.priority.asc(),
            func.coalesce(PersonalMemory.last_hit_at, PersonalMemory.updated_at, PersonalMemory.created_at).asc(),
        ).limit(1)
        result = await self._session.execute(q)
        oldest_id = result.scalar_one_or_none()
        if oldest_id is None:
            return False
        await self._session.execute(delete(PersonalMemory).where(PersonalMemory.id == oldest_id))
        return True

    async def count_by_project(self, user_id: str, project: str) -> int:
        """Count project-scoped memories for a (user_id, project) pair."""
        q = (
            select(func.count())
            .select_from(PersonalMemory)
            .where(PersonalMemory.user_id == user_id)
            .where(PersonalMemory.scope == "project")
            .where(PersonalMemory.project == project)
        )
        result = await self._session.execute(q)
        return result.scalar_one()

    async def delete_oldest_by_project(self, user_id: str, project: str) -> bool:
        """Delete the lowest-priority/oldest project-scoped memory for (user_id, project)."""
        q = (
            select(PersonalMemory.id)
            .where(PersonalMemory.user_id == user_id)
            .where(PersonalMemory.scope == "project")
            .where(PersonalMemory.project == project)
            .order_by(
                case((PersonalMemory.profile_kind == "dynamic", 0), else_=1).asc(),
                PersonalMemory.priority.asc(),
                PersonalMemory.created_at.asc(),
            )
            .limit(1)
        )
        result = await self._session.execute(q)
        oldest_id = result.scalar_one_or_none()
        if oldest_id is None:
            return False
        await self._session.execute(delete(PersonalMemory).where(PersonalMemory.id == oldest_id))
        return True
