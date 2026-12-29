"""Search orchestrator — owns the read path (search + implicit feedback).

Extracted from ExperienceService to separate read (search) from write
(save/update/delete/feedback) concerns.
"""

from __future__ import annotations

import inspect
import logging
import time
import uuid
from dataclasses import dataclass

from team_memory import io_logger
from team_memory.embedding.base import EmbeddingProvider
from team_memory.services.analysis.evaluation import EvaluationService
from team_memory.services.infra.intent_router import DefaultIntentRouter, IntentRouter
from team_memory.storage.repository import ExperienceRepository

logger = logging.getLogger("team_memory.search_orchestrator")


@dataclass
class OrchestratedSearchResult:
    """Search hits plus pipeline metadata for MCP/API."""

    results: list[dict]
    reranked: bool = False
    cached: bool = False
    intent_type: str = "general"
    stage_metrics: dict | None = None
    stage_counts: dict | None = None
    degraded: bool = False
    degraded_reason: str | None = None
    low_confidence: bool = False


def resolve_fallback_projects(
    project: str | None,
    *,
    source: str = "mcp",
    search_config: object | None = None,
) -> list[str] | None:
    """Build ordered cross-project fallback list (sibling projects first, then '*' for mcp/hook)."""
    if project in (None, "", "*", "all") or source not in ("mcp", "hook", "cli"):
        return None

    from team_memory.project_resolver import (
        canonicalize_project_name,
        is_valid_project_name,
        resolve_alias,
    )

    if not is_valid_project_name(project):
        return None
    resolved_proj = resolve_alias(project) or project
    canon_proj = canonicalize_project_name(resolved_proj)
    if not canon_proj:
        return None
    fallbacks: list[str] = []

    sibling_map = getattr(search_config, "sibling_projects", None)
    if isinstance(sibling_map, dict) and sibling_map:
        for key in dict.fromkeys((project, resolved_proj, canon_proj)):
            raw_sibs = sibling_map.get(key)
            if isinstance(raw_sibs, str):
                raw_sibs = [raw_sibs]
            for sib in raw_sibs or []:
                sib_resolved = resolve_alias(str(sib)) or str(sib)
                sib_canon = canonicalize_project_name(sib_resolved)
                if sib_canon and sib_canon != canon_proj and sib_canon not in fallbacks:
                    fallbacks.append(sib_canon)

    if getattr(search_config, "auto_platform_siblings", True) is not False:
        if canon_proj.endswith("_ios") and len(canon_proj) > 4:
            auto_sib = f"{canon_proj[:-4]}_android"
            if auto_sib not in fallbacks:
                fallbacks.append(auto_sib)
        elif canon_proj.endswith("_android") and len(canon_proj) > 8:
            auto_sib = f"{canon_proj[:-8]}_ios"
            if auto_sib not in fallbacks:
                fallbacks.append(auto_sib)

    if source in ("mcp", "hook") and "*" not in fallbacks:
        fallbacks.append("*")

    return fallbacks or None


class SearchOrchestrator:
    """Orchestrates search queries through the pipeline with implicit feedback.

    Accepts only search-related dependencies: SearchPipeline, EmbeddingProvider,
    and db_url.  ExperienceService no longer owns search.
    """

    def __init__(
        self,
        search_pipeline: object | None,
        embedding_provider: EmbeddingProvider,
        db_url: str,
        intent_router: IntentRouter | None = None,
        evaluation_service: EvaluationService | None = None,
    ) -> None:
        self._search_pipeline = search_pipeline
        self._embedding = embedding_provider
        self._db_url = db_url
        self._intent_router = intent_router or DefaultIntentRouter()
        self._evaluation_service = evaluation_service

    async def search(
        self,
        query: str,
        tags: list[str] | None = None,
        max_results: int = 5,
        min_similarity: float = 0.6,
        user_name: str = "",
        source: str = "mcp",
        grouped: bool = False,
        top_k_children: int = 3,
        project: str | None = None,
        include_archives: bool = False,
        include_promoted: bool = False,
        include_superseded: bool = False,
        include_drafts: bool = False,
    ) -> OrchestratedSearchResult:
        """Search experiences using the enhanced search pipeline.

        If a SearchPipeline is configured, uses the full pipeline
        (hybrid search +
        RRF fusion + adaptive filter + optional rerank + compression).
        Otherwise, falls back to legacy vector/FTS search.
        """
        from team_memory.project_resolver import is_valid_project_name, sanitize_project_name
        from team_memory.storage.database import get_session
        from team_memory.utils.query_noise import normalize_ephemeral_paths_in_query

        query = normalize_ephemeral_paths_in_query(query)
        if project is not None and project.strip() and not is_valid_project_name(project):
            project = sanitize_project_name(project, fallback="default")

        # Classify query intent
        intent_start = time.monotonic()
        intent = await self._intent_router.classify(query)
        intent_route_ms = int((time.monotonic() - intent_start) * 1000)
        graph_summary = None

        async with get_session(self._db_url) as session:
            search_start = time.monotonic()
            repo = ExperienceRepository(session)

            if self._search_pipeline is not None:
                from team_memory.services.search.search_pipeline import SearchRequest

                request = SearchRequest(
                    query=query,
                    max_results=max_results,
                    min_similarity=min_similarity,
                    tags=tags,
                    user_name=user_name,
                    current_user=user_name,
                    source=source,
                    grouped=grouped,
                    top_k_children=top_k_children,
                    project=project,
                    include_archives=include_archives,
                    include_promoted=include_promoted,
                    include_superseded=include_superseded,
                    include_drafts=include_drafts,
                    intent_type=intent.intent_type,
                    fallback_projects=resolve_fallback_projects(
                        project,
                        source=source,
                        search_config=getattr(self._search_pipeline, "_search_config", None),
                    ),
                )
                pipeline_result = await self._search_pipeline.search(session, request)
                duration_ms = int((time.monotonic() - search_start) * 1000)
                io_logger.log_internal(
                    "search",
                    {
                        "query": (query or "")[:50],
                        "result_count": len(pipeline_result.results),
                        "search_type": pipeline_result.search_type,
                    },
                    duration_ms=duration_ms,
                )

                # Apply status-based post-processing: exclude promoted & draft unless explicitly requested
                processed_results = self._apply_status_filter(
                    pipeline_result.results,
                    include_promoted=include_promoted,
                    include_drafts=include_drafts,
                )

                # Implicit feedback: batch-increment recall_count only for post-filtered visible results
                result_ids: list[uuid.UUID] = []
                seen_ids: set[uuid.UUID] = set()
                for r in processed_results:
                    eid = r.get("group_id") or r.get("id")
                    if eid:
                        try:
                            uid = uuid.UUID(str(eid))
                        except (ValueError, TypeError):
                            continue
                        if uid not in seen_ids:
                            seen_ids.add(uid)
                            result_ids.append(uid)
                if result_ids:
                    try:
                        batch_inc = getattr(repo, "increment_recall_counts", None)
                        if inspect.iscoroutinefunction(batch_inc):
                            await batch_inc(result_ids)
                        else:
                            for rid in result_ids:
                                await repo.increment_recall_count(rid)
                    except Exception:
                        pass

                # If we got a graph summary, inject it as a synthetic top result
                if graph_summary:
                    processed_results.insert(
                        0,
                        {
                            "id": "graph-summary",
                            "title": "Graph Knowledge Summary",
                            "problem": "Logical chain and dependency analysis",
                            "solution": graph_summary,
                            "score": 1.0,
                            "status": "published",
                            "tags": ["graph_summary"],
                        },
                    )

                raw_sm = getattr(pipeline_result, "stage_metrics", None)
                merged_sm = dict(raw_sm) if isinstance(raw_sm, dict) else {}
                merged_sm["intent_route_ms"] = intent_route_ms

                return OrchestratedSearchResult(
                    results=processed_results,
                    reranked=pipeline_result.reranked,
                    cached=pipeline_result.cached,
                    intent_type=intent.intent_type,
                    stage_metrics=merged_sm,
                    stage_counts=getattr(pipeline_result, "stage_counts", None),
                    degraded=bool(getattr(pipeline_result, "degraded", False)),
                    degraded_reason=getattr(pipeline_result, "degraded_reason", None),
                    low_confidence=bool(getattr(pipeline_result, "low_confidence", False)),
                )

            # Legacy fallback: direct vector/FTS search
            results = await self._legacy_search(
                session,
                query=query,
                tags=tags,
                max_results=max_results,
                min_similarity=min_similarity,
                user_name=user_name,
                source=source,
                grouped=grouped,
                top_k_children=top_k_children,
                project=project,
                include_drafts=include_drafts,
            )
            duration_ms = int((time.monotonic() - search_start) * 1000)
            io_logger.log_internal(
                "search",
                {
                    "query": (query or "")[:50],
                    "result_count": len(results),
                    "search_type": "legacy",
                },
                duration_ms=duration_ms,
            )
            # Apply status-based post-processing to legacy results
            processed_legacy = self._apply_status_filter(
                results,
                include_promoted=include_promoted,
                include_drafts=include_drafts,
            )

            # If we got a graph summary, inject it as a synthetic top result
            if graph_summary:
                processed_legacy.insert(
                    0,
                    {
                        "id": "graph-summary",
                        "title": "Graph Knowledge Summary",
                        "problem": "Logical chain and dependency analysis",
                        "solution": graph_summary,
                        "score": 1.0,
                        "status": "published",
                        "tags": ["graph_summary"],
                    },
                )

            return OrchestratedSearchResult(
                results=processed_legacy,
                reranked=False,
                cached=False,
                intent_type=intent.intent_type,
            )

    _DRAFT_SCORE_MULTIPLIER = 0.7

    def _apply_status_filter(
        self,
        results: list[dict],
        include_promoted: bool = False,
        include_drafts: bool = False,
    ) -> list[dict]:
        """Post-process search results based on exp_status.

        - Promoted experiences are excluded unless include_promoted=True.
        - Draft experiences are excluded unless include_drafts=True (when included,
          their score is multiplied by _DRAFT_SCORE_MULTIPLIER).
        """
        from team_memory.services.search.search_pipeline import _apply_bi_temporal_annotations

        filtered: list[dict] = []
        for r in results:
            status = r.get("status") or r.get("exp_status", "published")
            # Exclude promoted unless explicitly requested
            if status == "promoted" and not include_promoted:
                continue
            # Exclude draft by default; penalize score only when explicitly requested
            if status == "draft":
                if not include_drafts:
                    continue
                if "score" in r:
                    r = {**r, "score": round(r["score"] * self._DRAFT_SCORE_MULTIPLIER, 4)}
            filtered.append(dict(r))
        return _apply_bi_temporal_annotations(filtered)

    async def _legacy_search(
        self,
        session: object,
        query: str,
        tags: list[str] | None = None,
        max_results: int = 5,
        min_similarity: float = 0.6,
        user_name: str = "",
        source: str = "mcp",
        grouped: bool = False,
        top_k_children: int = 3,
        project: str | None = None,
        include_drafts: bool = False,
    ) -> list[dict]:
        """Legacy search (vector with FTS fallback, no pipeline)."""
        repo = ExperienceRepository(session)
        extra_kw: dict = {"include_drafts": True} if include_drafts else {}

        try:
            query_embedding = await self._embedding.encode_single(query)
            results = await repo.search_by_vector(
                query_embedding=query_embedding,
                max_results=max_results,
                min_similarity=min_similarity,
                tags=tags,
                project=project,
                current_user=user_name,
                **extra_kw,
            )
        except Exception as e:
            logger.warning("Vector search failed, falling back to FTS: %s", str(e))
            results = await repo.search_by_fts(
                query_text=query,
                max_results=max_results,
                tags=tags,
                project=project,
                current_user=user_name,
                **extra_kw,
            )

        return results

    async def invalidate_cache(self) -> None:
        """Invalidate search cache after data mutations."""
        if self._search_pipeline is not None:
            await self._search_pipeline.invalidate_cache()
