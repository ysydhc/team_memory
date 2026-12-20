"""Experience data repository — CRUD operations + vector/FTS search (MVP)."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

from sqlalchemy import desc, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from team_memory.storage.models import (
    Experience,
    ExperienceFeedback,
    Relationship,
)

logger = logging.getLogger("team_memory.storage.repository")

UNBOUNDED_QUERY_LIMIT = 1000


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _fts_tokenized_text(title: str, description: str, solution: str | None) -> str:
    """Return concatenated tokenized text for FTS."""
    from team_memory.utils.tokenizer import tokenize

    parts = [tokenize(title or ""), tokenize(description or ""), tokenize(solution or "")]
    return " ".join(p for p in parts if p)


def _build_fts_tsvector_expr(
    title: str | None,
    description: str | None,
    solution: str | None,
    tags: list[str] | None = None,
):
    """Build weighted PostgreSQL tsvector expression using the unified tokenizer.

    Weights match the DB trigger and backfill script:
      - A: title
      - B: description + tags
      - C: solution
    """
    from sqlalchemy import literal_column

    from team_memory.utils.tokenizer import tokenize

    t_title = tokenize(title or "")
    tags_str = " ".join(str(t) for t in (tags or []) if t)
    desc_and_tags = f"{description or ''} {tags_str}".strip()
    t_desc = tokenize(desc_and_tags)
    t_sol = tokenize(solution or "")
    return (
        func.setweight(func.to_tsvector("simple", t_title), literal_column("'A'"))
        .op("||")(func.setweight(func.to_tsvector("simple", t_desc), literal_column("'B'")))
        .op("||")(func.setweight(func.to_tsvector("simple", t_sol), literal_column("'C'")))
    )


# Dedup scan (Web UI): keep pair only if child-title Jaccard ≥ this (see test_find_duplicates_*).
CHILD_TITLE_JACCARD_MIN = 0.2


def _pair_passes_child_title_filter(exp_a: Experience, exp_b: Experience) -> bool:
    """Exclude pairs of groups whose child titles barely overlap (same parent embedding trap)."""
    ch_a = list(exp_a.children or [])
    ch_b = list(exp_b.children or [])
    if not ch_a or not ch_b:
        return True
    ta = {(c.title or "").strip().lower() for c in ch_a if (c.title or "").strip()}
    tb = {(c.title or "").strip().lower() for c in ch_b if (c.title or "").strip()}
    if not ta or not tb:
        return True
    union = ta | tb
    if not union:
        return True
    jaccard = len(ta & tb) / len(union)
    return jaccard >= CHILD_TITLE_JACCARD_MIN


def _summarize_exp_for_dedup(exp: Experience) -> dict:
    ch = list(exp.children or [])
    previews = [(c.title or "")[:80] for c in ch[:5]]
    return {
        "id": str(exp.id),
        "title": exp.title,
        "project": exp.project,
        "children_count": len(ch),
        "children_preview": previews,
    }


class ExperienceRepository:
    """Repository for Experience CRUD, vector search, and FTS operations.

    All methods require an AsyncSession to be passed in,
    allowing the caller to manage transaction boundaries.
    """

    def __init__(self, session: AsyncSession):
        self._session = session

    def _is_postgres(self) -> bool:
        """Return True when the session is bound to a PostgreSQL dialect."""
        sync_sess = getattr(self._session, "sync_session", None)
        bind = getattr(sync_sess, "bind", None) if sync_sess is not None else None
        if bind is None:
            bind = getattr(self._session, "bind", None)
        dialect = getattr(bind, "dialect", None)
        return getattr(dialect, "name", None) == "postgresql"

    # ====================== Filter helpers ======================

    @staticmethod
    def _active_filter(current_user: str | None = None):
        """Visibility filter: published for all; drafts for creator only."""
        from team_memory.storage.query_builders import active_filter

        return active_filter(current_user)

    @staticmethod
    def _project_value(project: str | None) -> str:
        """Normalize project value for filtering/writes."""
        from team_memory.storage.query_builders import project_value

        return project_value(project)

    @staticmethod
    def _apply_scope_filter(query, project: str, scope: str | None, current_user: str | None):
        """Apply visibility-aware project filter."""
        from team_memory.storage.query_builders import apply_scope_filter

        return apply_scope_filter(query, project, scope, current_user)

    # Valid status transitions
    VALID_STATUS_TRANSITIONS = {
        "draft": ["published", "promoted"],
        "published": ["draft", "promoted"],
        "promoted": ["published", "draft"],
    }

    # ======================== CREATE ========================

    async def create(
        self,
        title: str,
        description: str,
        solution: str | None = None,
        created_by: str = "system",
        tags: list[str] | None = None,
        embedding: list[float] | None = None,
        source: str = "manual",
        parent_id: uuid.UUID | None = None,
        experience_type: str = "general",
        project: str = "default",
        group_key: str | None = None,
        visibility: str = "project",
        exp_status: str = "published",
        epistemic_tier: str = "auto_extract",
        evidence_anchors: dict | None = None,
        staleness_status: str = "fresh",
    ) -> Experience:
        """Create a new experience record."""
        fts_expr = (
            _build_fts_tsvector_expr(title, description, solution, tags)
            if self._is_postgres()
            else None
        )
        experience = Experience(
            id=uuid.uuid4(),
            title=title,
            description=description,
            solution=solution,
            created_by=created_by,
            tags=tags or [],
            embedding=embedding,
            fts=fts_expr,
            source=source,
            parent_id=parent_id,
            experience_type=experience_type,
            project=self._project_value(project),
            group_key=group_key,
            visibility=visibility,
            exp_status=exp_status,
            epistemic_tier=epistemic_tier or "auto_extract",
            evidence_anchors=evidence_anchors if isinstance(evidence_anchors, dict) else {},
            staleness_status=staleness_status or "fresh",
        )
        self._session.add(experience)
        await self._session.flush()
        return experience

    async def create_group(
        self,
        parent_data: dict,
        children_data: list[dict],
        created_by: str,
    ) -> Experience:
        """Create a parent experience with children in one transaction."""
        parent_fields = {**parent_data}
        parent_fields.pop("created_by", None)
        parent = await self.create(created_by=created_by, **parent_fields)
        parent_project = parent.project
        for child_data in children_data:
            child_fields = {**child_data}
            child_fields.pop("created_by", None)
            if "project" not in child_fields:
                child_fields["project"] = parent_project
            await self.create(
                created_by=created_by,
                parent_id=parent.id,
                **child_fields,
            )
        return await self.get_with_children(parent.id)

    async def find_or_create_group_parent(
        self,
        project: str,
        group_key: str,
        created_by: str,
        session: AsyncSession | None = None,
    ) -> Experience:
        """Find existing parent by group_key, or create a new one.

        Used for automatic grouping: experiences with the same group_key
        are attached as children of a shared parent.
        """
        sess = session or self._session
        proj = self._project_value(project)
        query = (
            select(Experience)
            .where(Experience.parent_id.is_(None))
            .where(Experience.group_key == group_key)
            .where(Experience.project == proj)
            .where(Experience.is_deleted == False)  # noqa: E712
        )
        result = await sess.execute(query)
        parent = result.scalar_one_or_none()
        if parent is not None:
            return parent

        # Create a new parent with group_key as title
        return await self.create(
            title=group_key,
            description=f"Auto-created group: {group_key}",
            created_by=created_by,
            project=project,
            group_key=group_key,
            exp_status="published",
        )

    # ======================== READ ========================

    async def get_by_id(self, experience_id: uuid.UUID, include_deleted: bool = False) -> Experience | None:
        """Get an experience by its ID."""
        query = select(Experience).where(Experience.id == experience_id)
        if not include_deleted:
            query = query.where(Experience.is_deleted == False)  # noqa: E712
        result = await self._session.execute(query)
        return result.scalar_one_or_none()

    async def get_with_children(self, experience_id: uuid.UUID, include_deleted: bool = False) -> Experience | None:
        """Get an experience with its children eagerly loaded."""
        query = (
            select(Experience)
            .where(Experience.id == experience_id)
            .options(
                selectinload(Experience.children),
                selectinload(Experience.feedbacks),
            )
        )
        if not include_deleted:
            query = query.where(Experience.is_deleted == False)  # noqa: E712
        result = await self._session.execute(query)
        return result.scalar_one_or_none()

    async def get_children(self, parent_id: uuid.UUID, include_deleted: bool = False) -> list[Experience]:
        """Get all children of a parent experience."""
        query = select(Experience).where(Experience.parent_id == parent_id).order_by(Experience.created_at)
        if not include_deleted:
            query = query.where(Experience.is_deleted == False)  # noqa: E712
        result = await self._session.execute(query)
        return list(result.scalars().all())

    # ======================== LIST / COUNT ========================

    async def list_root_ids_with_children(self, project: str | None = None) -> list[uuid.UUID]:
        """Return root experience IDs that have at least one non-deleted child."""
        subq = (
            select(Experience.parent_id)
            .where(Experience.parent_id.isnot(None))
            .where(Experience.is_deleted == False)  # noqa: E712
            .distinct()
        )
        query = (
            select(Experience.id)
            .where(Experience.parent_id.is_(None))
            .where(Experience.id.in_(subq))
            .where(Experience.is_deleted == False)  # noqa: E712
            .where(Experience.project == self._project_value(project))
            .limit(UNBOUNDED_QUERY_LIMIT)
        )
        result = await self._session.execute(query)
        rows = [row[0] for row in result.all()]
        if len(rows) >= UNBOUNDED_QUERY_LIMIT:
            logger.warning(
                "list_root_ids_with_children hit %d limit for project=%s",
                UNBOUNDED_QUERY_LIMIT,
                project,
            )
        return rows

    async def list_recent(
        self,
        limit: int = 10,
        offset: int = 0,
        include_all_statuses: bool = False,
        project: str | None = None,
        scope: str | None = None,
        current_user: str | None = None,
    ) -> list[Experience]:
        """List root/standalone experiences ordered by creation time (newest first)."""
        proj = self._project_value(project)
        query = (
            select(Experience)
            .where(Experience.parent_id.is_(None))
            .options(selectinload(Experience.children))
            .order_by(desc(Experience.created_at))
        )
        query = self._apply_scope_filter(query, proj, scope, current_user)
        if not include_all_statuses:
            for f in self._active_filter(current_user):
                query = query.where(f)
        else:
            query = query.where(Experience.is_deleted == False)  # noqa: E712
        result = await self._session.execute(query.limit(limit).offset(offset))
        return list(result.scalars().all())

    async def count(
        self,
        include_deleted: bool = False,
        project: str | None = None,
        scope: str | None = None,
        current_user: str | None = None,
    ) -> int:
        """Count root/standalone experiences (excludes children)."""
        query = select(func.count()).select_from(Experience).where(Experience.parent_id.is_(None))
        proj = self._project_value(project)
        query = self._apply_scope_filter(query, proj, scope, current_user)
        if not include_deleted:
            for f in self._active_filter(current_user):
                query = query.where(f)
        result = await self._session.execute(query)
        return result.scalar_one()

    # ======================== SEARCH ========================

    async def search_by_vector(
        self,
        query_embedding: list[float],
        max_results: int = 5,
        min_similarity: float = 0.6,
        tags: list[str] | None = None,
        project: str | None = None,
        current_user: str | None = None,
        offset: int = 0,
        include_promoted: bool = False,
        include_superseded: bool = False,
        include_drafts: bool = False,
        binary_quantize: bool | None = None,
        oversample: int | None = None,
    ) -> list[dict]:
        """Search experiences by vector similarity using pgvector."""
        from team_memory.storage.query_builders import (
            build_vector_search,
            enable_hnsw_iterative_scan,
            resolve_binary_quantize_settings,
        )

        use_bq, bq_oversample = resolve_binary_quantize_settings(binary_quantize, oversample)
        if use_bq:
            await enable_hnsw_iterative_scan(self._session)

        stmt = build_vector_search(
            query_embedding,
            project=project,
            current_user=current_user,
            tags=tags,
            min_similarity=min_similarity,
            limit=max_results,
            offset=offset,
            include_promoted=include_promoted,
            include_superseded=include_superseded,
            include_drafts=include_drafts,
            binary_quantize=use_bq,
            oversample=bq_oversample,
        )
        result = await self._session.execute(stmt)
        rows = result.all()

        results = []
        for exp, similarity in rows:
            data = exp.to_dict()
            data["similarity"] = round(float(similarity), 4)
            results.append(data)
        return results

    async def search_by_fts(
        self,
        query_text: str,
        max_results: int = 5,
        tags: list[str] | None = None,
        project: str | None = None,
        current_user: str | None = None,
        offset: int = 0,
        include_promoted: bool = False,
        include_superseded: bool = False,
        include_drafts: bool = False,
    ) -> list[dict]:
        """Full-text search using PostgreSQL tsvector/tsquery with unified technical tokenizer."""
        from team_memory.storage.query_builders import build_fts_search
        from team_memory.utils.tokenizer import tokenize

        tokenized_query = tokenize(query_text)
        stmt = build_fts_search(
            tokenized_query,
            project=project,
            current_user=current_user,
            tags=tags,
            limit=max_results,
            offset=offset,
            include_promoted=include_promoted,
            include_superseded=include_superseded,
            include_drafts=include_drafts,
        )
        result = await self._session.execute(stmt)
        rows = result.all()

        results = []
        for exp, rank in rows:
            data = exp.to_dict()
            data["fts_rank"] = round(float(rank), 4)
            results.append(data)
        return results

    async def check_similar(
        self,
        embedding: list[float],
        threshold: float = 0.90,
        limit: int = 5,
        project: str | None = None,
        current_user: str | None = None,
        binary_quantize: bool | None = None,
        oversample: int | None = None,
    ) -> list[dict]:
        """Quick similarity check for dedup-on-save."""
        from sqlalchemy.orm import aliased

        from team_memory.storage.query_builders import (
            binary_quantize_hamming_distance,
            compute_bq_stage1_limit,
            enable_hnsw_iterative_scan,
            resolve_binary_quantize_settings,
        )

        use_bq, bq_oversample = resolve_binary_quantize_settings(binary_quantize, oversample)
        if use_bq and embedding:
            await enable_hnsw_iterative_scan(self._session)
            stage1_limit = compute_bq_stage1_limit(limit=limit, oversample=bq_oversample)
            bq_distance = binary_quantize_hamming_distance(Experience.embedding, embedding)
            stage1_q = (
                select(Experience)
                .where(Experience.embedding.is_not(None))
                .where(Experience.parent_id.is_(None))
                .where(Experience.project == self._project_value(project))
            )
            for f in self._active_filter(current_user):
                stage1_q = stage1_q.where(f)
            candidates_cte = stage1_q.order_by(bq_distance).limit(stage1_limit).cte("bq_candidates")
            exp_alias = aliased(Experience, candidates_cte)
            similarity_expr = (1 - exp_alias.embedding.cosine_distance(embedding)).label("similarity")
            query = (
                select(exp_alias, similarity_expr)
                .where(similarity_expr >= threshold)
                .order_by(desc(similarity_expr))
                .limit(limit)
            )
        else:
            similarity_expr = (1 - Experience.embedding.cosine_distance(embedding)).label("similarity")

            query = (
                select(Experience, similarity_expr)
                .where(Experience.embedding.is_not(None))
                .where(Experience.parent_id.is_(None))
                .where(Experience.project == self._project_value(project))
                .where(similarity_expr >= threshold)
                .order_by(desc(similarity_expr))
                .limit(limit)
            )
            for f in self._active_filter(current_user):
                query = query.where(f)

        result = await self._session.execute(query)
        rows = result.all()

        return [
            {
                "id": str(exp.id),
                "title": exp.title,
                "tags": exp.tags or [],
                "similarity": round(float(sim), 4),
                "description": ((exp.description[:200] + "...") if len(exp.description) > 200 else exp.description),
                "solution": (
                    (exp.solution[:300] + "...") if exp.solution and len(exp.solution) > 300 else exp.solution
                ),
                "is_pinned": bool(getattr(exp, "is_pinned", False)),
                "epistemic_tier": getattr(exp, "epistemic_tier", "auto_extract") or "auto_extract",
                "staleness_status": getattr(exp, "staleness_status", "fresh") or "fresh",
                "evidence_anchors": getattr(exp, "evidence_anchors", None) or {},
            }
            for exp, sim in rows
        ]

    async def find_duplicates(
        self,
        threshold: float = 0.9,
        limit: int = 50,
        project: str | None = None,
    ) -> list[dict]:
        """Find published root pairs with cosine similarity >= threshold (pgvector <=>).

        Applies a child-title Jaccard filter when both roots have children, so groups
        that share a parent embedding but differ in substance are not listed.
        """
        from team_memory.storage.query_builders import build_duplicate_detection, project_value

        proj = project_value(project)
        pair_cap = min(max(limit * 8, limit), 500)

        sql = build_duplicate_detection(project=project, threshold=threshold, pair_cap=pair_cap)
        result = await self._session.execute(
            sql,
            {
                "proj": proj,
                "threshold": float(threshold),
                "pair_cap": int(pair_cap),
            },
        )
        raw_pairs = result.all()
        if not raw_pairs:
            return []

        ids: set[uuid.UUID] = set()
        for row in raw_pairs:
            ids.add(uuid.UUID(str(row.id_a)))
            ids.add(uuid.UUID(str(row.id_b)))

        exps_result = await self._session.execute(
            select(Experience).where(Experience.id.in_(ids)).options(selectinload(Experience.children))
        )
        by_id: dict[uuid.UUID, Experience] = {e.id: e for e in exps_result.scalars()}

        out: list[dict] = []
        for row in raw_pairs:
            if len(out) >= limit:
                break
            ua = uuid.UUID(str(row.id_a))
            ub = uuid.UUID(str(row.id_b))
            ea = by_id.get(ua)
            eb = by_id.get(ub)
            if ea is None or eb is None:
                continue
            if not _pair_passes_child_title_filter(ea, eb):
                continue
            sim_v = float(row.similarity)
            out.append(
                {
                    "similarity": round(sim_v, 4),
                    "exp_a": _summarize_exp_for_dedup(ea),
                    "exp_b": _summarize_exp_for_dedup(eb),
                }
            )
        return out

    # ======================== UPDATE ========================

    async def update(
        self,
        experience_id: uuid.UUID,
        **kwargs,
    ) -> Experience | None:
        """Update an experience record."""
        experience = await self.get_by_id(experience_id, include_deleted=True)
        if experience is None:
            return None

        for key, value in kwargs.items():
            if hasattr(experience, key):
                setattr(experience, key, value)

        if self._is_postgres() and ({"title", "description", "solution", "tags"} & set(kwargs.keys())):
            experience.fts = _build_fts_tsvector_expr(
                experience.title,
                experience.description,
                experience.solution,
                experience.tags,
            )

        experience.updated_at = datetime.now(timezone.utc)
        await self._session.flush()
        return experience

    async def expire_relationships_for_experience(
        self,
        experience_id: uuid.UUID | str,
        *,
        now: datetime | None = None,
    ) -> int:
        """Bi-temporally expire entity relationships whose only active evidence is experience_id.

        When an experience is superseded, any Relationship edge in the knowledge graph
        whose supporting evidence exclusively relies on the superseded experience (or has no
        remaining active experiences in its evidence list) gets ``valid_until`` set to ``now``.
        """
        ts = now or _utcnow()
        exp_str = str(experience_id)
        expired_count = 0
        try:
            stmt = select(Relationship).where(Relationship.valid_until.is_(None))
            result = await self._session.execute(stmt)
            scalars = result.scalars()
            rows = scalars.all() if hasattr(scalars, "all") else []
            if not isinstance(rows, list):
                return 0

            # Collect candidate relationships that reference exp_str in evidence
            affected: list[Relationship] = []
            other_exp_ids: set[uuid.UUID] = set()
            for rel in rows:
                ev_list = getattr(rel, "evidence", None) or []
                if not isinstance(ev_list, list):
                    continue
                ev_strs = [str(x) for x in ev_list if x]
                if exp_str in ev_strs:
                    affected.append(rel)
                    for other in ev_strs:
                        if other != exp_str:
                            try:
                                other_exp_ids.add(uuid.UUID(other))
                            except ValueError:
                                pass

            if not affected:
                return 0

            active_other_ids: set[str] = set()
            if other_exp_ids:
                active_stmt = select(Experience.id).where(
                    Experience.id.in_(other_exp_ids),
                    Experience.is_deleted == False,  # noqa: E712
                    Experience.valid_until.is_(None),
                )
                active_res = await self._session.execute(active_stmt)
                active_rows = active_res.all() if hasattr(active_res, "all") else []
                if isinstance(active_rows, list):
                    active_other_ids = {str(r[0]) for r in active_rows if r}

            for rel in affected:
                ev_strs = [str(x) for x in (rel.evidence or []) if x]
                remaining_active = [e for e in ev_strs if e != exp_str and e in active_other_ids]
                if not remaining_active:
                    rel.valid_until = ts
                    expired_count += 1
        except Exception:
            logger.debug(
                "expire_relationships_for_experience skipped or failed for %s",
                exp_str,
                exc_info=True,
            )
        return expired_count

    async def supersede_experience(
        self,
        old_experience_id: uuid.UUID,
        new_experience_id: uuid.UUID,
        *,
        reason: str = "",
        actor: str = "system",
    ) -> Experience | None:
        """Mark an existing experience as superseded by a newer experience."""
        old_exp = await self.get_by_id(old_experience_id, include_deleted=True)
        if old_exp is None:
            return None

        now = _utcnow()
        old_exp.valid_until = now
        old_exp.superseded_by_id = new_experience_id
        old_exp.updated_at = now

        old_history = list(old_exp.mutation_history) if isinstance(old_exp.mutation_history, list) else []
        old_history.append(
            {
                "action": "SUPERSEDE",
                "superseded_by_id": str(new_experience_id),
                "reason": reason,
                "actor": actor,
                "timestamp": now.isoformat(),
            }
        )
        old_exp.mutation_history = old_history

        new_exp = await self.get_by_id(new_experience_id, include_deleted=True)
        if new_exp is not None:
            new_exp.last_verified_at = now
            new_history = list(new_exp.mutation_history) if isinstance(new_exp.mutation_history, list) else []
            new_history.append(
                {
                    "action": "SUPERSEDE_REPLACES",
                    "supersedes_id": str(old_experience_id),
                    "reason": reason,
                    "actor": actor,
                    "timestamp": now.isoformat(),
                }
            )
            new_exp.mutation_history = new_history

        await self.expire_relationships_for_experience(old_experience_id, now=now)
        await self._session.flush()
        return old_exp

    async def merge_experience(
        self,
        target_experience_id: uuid.UUID,
        *,
        merged_solution: str | None = None,
        merged_description: str | None = None,
        merged_tags: list[str] | None = None,
        merged_evidence_anchors: dict | None = None,
        merged_epistemic_tier: str | None = None,
        embedding: list[float] | None = None,
        reason: str = "",
        actor: str = "system",
    ) -> Experience | None:
        """Merge complementary content into an existing active experience."""
        exp = await self.get_by_id(target_experience_id, include_deleted=False)
        if exp is None:
            return None

        if merged_solution is not None:
            exp.solution = merged_solution
        if merged_description is not None:
            exp.description = merged_description
        if merged_tags is not None:
            existing_tags = list(exp.tags) if isinstance(exp.tags, list) else []
            combined_tags: list[str] = []
            for t in existing_tags + list(merged_tags):
                if t and t not in combined_tags:
                    combined_tags.append(t)
            exp.tags = combined_tags
        if merged_evidence_anchors is not None:
            from team_memory.services.memory.evidence_anchors import merge_evidence_anchors

            exp.evidence_anchors = merge_evidence_anchors(
                getattr(exp, "evidence_anchors", None),
                merged_evidence_anchors,
            )
        if merged_epistemic_tier is not None:
            from team_memory.services.memory.evidence_anchors import promote_epistemic_tier

            exp.epistemic_tier = promote_epistemic_tier(
                getattr(exp, "epistemic_tier", None),
                merged_epistemic_tier,
            )
        if embedding is not None:
            exp.embedding = embedding

        now = _utcnow()
        exp.updated_at = now
        exp.last_verified_at = now
        exp.staleness_status = "fresh"

        history = list(exp.mutation_history) if isinstance(exp.mutation_history, list) else []
        history.append(
            {
                "action": "MERGE",
                "reason": reason,
                "actor": actor,
                "timestamp": now.isoformat(),
            }
        )
        exp.mutation_history = history

        await self._session.flush()
        return exp

    async def touch_verified(
        self,
        experience_id: uuid.UUID,
        *,
        reason: str = "NOOP duplicate verification",
        actor: str = "system",
    ) -> Experience | None:
        """Touch last_verified_at and record NOOP audit entry when duplicate knowledge is re-verified."""
        exp = await self.get_by_id(experience_id, include_deleted=False)
        if exp is None:
            return None

        now = _utcnow()
        exp.last_verified_at = now
        exp.staleness_status = "fresh"

        history = list(exp.mutation_history) if isinstance(exp.mutation_history, list) else []
        history.append(
            {
                "action": "NOOP",
                "reason": reason,
                "actor": actor,
                "timestamp": now.isoformat(),
            }
        )
        exp.mutation_history = history

        await self._session.flush()
        return exp

    async def change_status(
        self,
        experience_id: uuid.UUID,
        new_status: str,
        visibility: str | None = None,
        changed_by: str = "system",
        is_admin: bool = False,
    ) -> Experience | None:
        """Change experience status with validation."""
        experience = await self.get_by_id(experience_id, include_deleted=False)
        if experience is None:
            return None

        current_status = experience.exp_status
        if current_status not in ("draft", "published", "promoted"):
            current_status = "draft"
        allowed = self.VALID_STATUS_TRANSITIONS.get(current_status, [])

        if is_admin and current_status == "draft" and new_status == "published":
            pass
        elif new_status not in allowed:
            raise ValueError(f"Cannot transition from '{current_status}' to '{new_status}'. Allowed: {allowed}")

        experience.exp_status = new_status
        if visibility is not None:
            experience.visibility = visibility
        experience.updated_at = _utcnow()
        await self._session.flush()
        return experience

    # ======================== DELETE ========================

    async def soft_delete(self, experience_id: uuid.UUID) -> bool:
        """Soft-delete an experience by ID."""
        experience = await self.get_by_id(experience_id)
        if experience is None:
            return False
        experience.is_deleted = True
        experience.deleted_at = datetime.now(timezone.utc)
        await self._session.flush()
        return True

    async def restore(self, experience_id: uuid.UUID) -> bool:
        """Restore a soft-deleted experience."""
        experience = await self.get_by_id(experience_id, include_deleted=True)
        if experience is None or not experience.is_deleted:
            return False
        experience.is_deleted = False
        experience.deleted_at = None
        await self._session.flush()
        return True

    async def delete(self, experience_id: uuid.UUID) -> bool:
        """Hard-delete an experience (CASCADE deletes children)."""
        experience = await self.get_by_id(experience_id, include_deleted=True)
        if experience is None:
            return False
        await self._session.delete(experience)
        await self._session.flush()
        return True

    # ======================== FEEDBACK ========================

    async def add_feedback(
        self,
        experience_id: uuid.UUID,
        rating: int,
        feedback_by: str,
        comment: str | None = None,
        fitness_score: int | None = None,
        source: str = "explicit_user",
        weight: float = 1.0,
        search_log_id: uuid.UUID | None = None,
    ) -> ExperienceFeedback:
        """Add feedback to an experience. rating: 1-5."""
        feedback = ExperienceFeedback(
            experience_id=experience_id,
            rating=rating,
            fitness_score=fitness_score,
            comment=comment,
            feedback_by=feedback_by,
            source=source,
            weight=weight,
            search_log_id=search_log_id,
        )
        self._session.add(feedback)
        await self._session.flush()
        return feedback

    # ======================== METRICS ========================

    async def increment_recall_count(self, experience_id: uuid.UUID) -> None:
        """Increment recall_count (experience appeared in search results)."""
        await self._session.execute(
            update(Experience)
            .where(Experience.id == experience_id)
            .values(recall_count=func.coalesce(Experience.recall_count, 0) + 1)
        )

    async def increment_recall_counts(self, experience_ids: Sequence[uuid.UUID]) -> None:
        """Atomically increment recall_count by 1 for unique IDs in a single UPDATE."""
        unique_ids: list[uuid.UUID] = []
        seen: set[uuid.UUID] = set()
        for raw_id in experience_ids:
            uid = raw_id if isinstance(raw_id, uuid.UUID) else uuid.UUID(str(raw_id))
            if uid not in seen:
                seen.add(uid)
                unique_ids.append(uid)
        if not unique_ids:
            return
        for offset in range(0, len(unique_ids), 900):
            chunk = unique_ids[offset : offset + 900]
            await self._session.execute(
                update(Experience)
                .where(Experience.id.in_(chunk))
                .values(recall_count=func.coalesce(Experience.recall_count, 0) + 1)
            )

    async def increment_used_count(self, experience_id: uuid.UUID) -> None:
        """Increment used_count (agent actually referenced the experience)."""
        await self._session.execute(
            update(Experience).where(Experience.id == experience_id).values(used_count=Experience.used_count + 1)
        )

    async def increment_negative_feedback_count(self, experience_id: uuid.UUID) -> None:
        """Increment negative_feedback_count (experience received rating <= 2)."""
        await self._session.execute(
            update(Experience)
            .where(Experience.id == experience_id)
            .values(negative_feedback_count=Experience.negative_feedback_count + 1)
        )

    async def increment_implicit_positive_count(self, experience_id: uuid.UUID) -> None:
        """Increment implicit_positive_count (high-faithfulness judge adoption)."""
        await self._session.execute(
            update(Experience)
            .where(Experience.id == experience_id)
            .values(implicit_positive_count=Experience.implicit_positive_count + 1)
        )

    async def increment_implicit_negative_count(self, experience_id: uuid.UUID) -> None:
        """Increment implicit_negative_count (repeated high-relevance non-adoption)."""
        await self._session.execute(
            update(Experience)
            .where(Experience.id == experience_id)
            .values(implicit_negative_count=Experience.implicit_negative_count + 1)
        )

    # ======================== PROJECT ========================

    async def list_projects(self) -> list[str]:
        """Return distinct project names."""
        result = await self._session.execute(
            text("""
                SELECT DISTINCT project FROM experiences
                WHERE is_deleted = false
                ORDER BY project
                LIMIT :lim
            """),
            {"lim": UNBOUNDED_QUERY_LIMIT},
        )
        rows = [row[0] for row in result.all()]
        if len(rows) >= UNBOUNDED_QUERY_LIMIT:
            logger.warning(
                "list_projects hit %d limit",
                UNBOUNDED_QUERY_LIMIT,
            )
        return rows

    # ======================== QUALITY SCORING ========================

    async def list_for_score_decay(self, project: str | None = None, batch_size: int = 500) -> list[Experience]:
        """List experiences that need score decay (last_scored_at > 24h ago)."""
        cutoff_time = _utcnow() - timedelta(hours=24)
        proj = self._project_value(project)

        query = (
            select(Experience)
            .where(Experience.is_deleted == False)  # noqa: E712
            .where(Experience.is_pinned == False)  # noqa: E712
            .where(Experience.exp_status == "published")
            .where(Experience.parent_id.is_(None))  # Only root nodes
            .where(Experience.last_scored_at < cutoff_time)
            .where(Experience.project == proj)
            .order_by(Experience.last_scored_at)
            .limit(batch_size)
        )

        result = await self._session.execute(query)
        return list(result.scalars().all())

    async def batch_update_scores(self, updates: list[tuple]) -> int:
        """Batch update quality scores and tiers.

        Args:
            updates: List of (experience_id, quality_score, quality_tier, last_scored_at) tuples

        Returns:
            Number of updated records
        """
        if not updates:
            return 0

        # Build update statements for each record
        updated_count = 0
        for experience_id, quality_score, quality_tier, last_scored_at in updates:
            result = await self._session.execute(
                update(Experience)
                .where(Experience.id == experience_id)
                .values(
                    quality_score=quality_score,
                    quality_tier=quality_tier,
                    last_scored_at=last_scored_at,
                    updated_at=_utcnow(),
                )
            )
            updated_count += result.rowcount

        await self._session.flush()
        return updated_count

    async def list_outdated(self, project: str | None = None, limit: int = 100) -> list[Experience]:
        """List experiences marked as outdated."""
        proj = self._project_value(project)

        query = (
            select(Experience)
            .where(Experience.quality_tier == "Outdated")
            .where(Experience.is_deleted == False)  # noqa: E712
            .where(Experience.project == proj)
            .order_by(Experience.updated_at.desc())
            .limit(limit)
        )

        result = await self._session.execute(query)
        return list(result.scalars().all())

    async def list_soft_deleted_older_than(self, days: int) -> list[Experience]:
        """List soft-deleted experiences older than specified days."""
        cutoff_time = _utcnow() - timedelta(days=days)

        query = (
            select(Experience)
            .where(Experience.is_deleted == True)  # noqa: E712
            .where(Experience.deleted_at < cutoff_time)
            .order_by(Experience.deleted_at)
        )

        result = await self._session.execute(query)
        return list(result.scalars().all())

    async def list_expired_drafts(self, older_than_days: int = 30, project: str | None = None) -> list[Experience]:
        """List draft experiences older than specified days."""
        cutoff_time = _utcnow() - timedelta(days=older_than_days)
        proj = self._project_value(project)

        query = (
            select(Experience)
            .where(Experience.exp_status == "draft")
            .where(Experience.created_at < cutoff_time)
            .where(Experience.is_deleted == False)  # noqa: E712
            .where(Experience.project == proj)
            .order_by(Experience.created_at)
        )

        result = await self._session.execute(query)
        return list(result.scalars().all())

    def _calculate_quality_tier(self, score: float) -> str:
        """Calculate quality tier based on score."""
        if score >= 120.0:
            return "Gold"
        elif score >= 100.0:
            return "Silver"
        elif score >= 80.0:
            return "Bronze"
        else:
            return "Outdated"

    async def increment_quality_score(self, experience_id: uuid.UUID, delta: float) -> bool:
        """Increment quality score and update tier and timestamp.

        Args:
            experience_id: Experience ID to update
            delta: Score change (can be negative)

        Returns:
            True if update succeeded, False if experience not found
        """
        experience = await self.get_by_id(experience_id, include_deleted=False)
        if experience is None:
            return False

        new_score = max(0.0, experience.quality_score + delta)
        new_tier = self._calculate_quality_tier(new_score)
        now = _utcnow()

        result = await self._session.execute(
            update(Experience)
            .where(Experience.id == experience_id)
            .values(quality_score=new_score, quality_tier=new_tier, last_scored_at=now, updated_at=now)
        )

        await self._session.flush()
        return result.rowcount > 0
