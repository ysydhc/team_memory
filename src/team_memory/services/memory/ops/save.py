from __future__ import annotations

import asyncio
import logging
import os
import sys

from team_memory.storage.database import get_session
from team_memory.utils.project import resolve_project as _resolve_project

logger = logging.getLogger("team_memory")

_bg_tasks: set[asyncio.Task] = set()


async def _try_extract_and_save_personal_memory(
    conversation: str,
    user: str | None,
    settings: object,
    *,
    embedding_provider: object,
    db_url: str,
) -> None:
    """Extract personal preferences from conversation and write to personal memory.

    Only runs for logged-in non-anonymous user. Failure is logged and
    does not block the caller.
    """
    if not user or str(user).strip().lower() == "anonymous":
        logger.info("personal_memory: skipped — user is anonymous or empty")
        return
    try:
        from team_memory.services.llm.llm_parser import parse_personal_memory
        from team_memory.services.memory.personal_memory import PersonalMemoryService

        logger.debug(
            "personal_memory: parsing preferences (conversation_chars=%s user=%s)",
            len(conversation or ""),
            user,
        )
        items = await parse_personal_memory(
            conversation, llm_config=settings.llm, timeout=25.0
        )
        if not items:
            logger.info(
                "personal_memory: no rows to save — LLM returned no preference items"
            )
            return
        pm_svc = PersonalMemoryService(
            embedding_provider=embedding_provider, db_url=db_url
        )
        n_static = 0
        n_dynamic = 0
        for item in items:
            pk = item.get("profile_kind")
            if pk not in ("static", "dynamic", "counterbalance"):
                pk = "dynamic" if item.get("scope") == "context" else "static"
            if pk == "dynamic":
                n_dynamic += 1
            else:
                n_static += 1
            try:
                await pm_svc.write(
                    user_id=user,
                    content=item["content"],
                    scope=item.get("scope") or "generic",
                    context_hint=item.get("context_hint"),
                    profile_kind=pk,
                    auto_extract=True,
                )
            except TypeError:
                await pm_svc.write(
                    user_id=user,
                    content=item["content"],
                    scope=item.get("scope") or "generic",
                    context_hint=item.get("context_hint"),
                    profile_kind=pk,
                )
        logger.info(
            "personal_memory: saved %d item(s) for user=%s (static=%d dynamic=%d)",
            len(items),
            user,
            n_static,
            n_dynamic,
        )
    except Exception as e:
        logger.warning(
            "personal_memory: extract/save failed: %s",
            e,
            exc_info=os.environ.get("TEAM_MEMORY_DEBUG", "0") == "1",
        )


_ORIG_TRY_EXTRACT = _try_extract_and_save_personal_memory


def _derive_fallback_title(content: str, max_len: int = 60) -> str:
    """Derive a concise title from the first non-empty line of content."""
    for line in content.splitlines():
        cleaned = line.lstrip("#*- \t").strip()
        if cleaned:
            return cleaned[:max_len]
    return "Untitled"


async def _save_from_content(
    *,
    content: str,
    tags: list[str] | None,
    user: str,
    project: str,
    settings: object,
    service: object,
    db_url: str,
    embedding_provider: object,
    group_key: str | None = None,
    scope: str = "project",
    experience_type: str | None = None,
    epistemic_tier: str | None = None,
    evidence: str | None = None,
) -> dict:
    """LLM parse + save helper (tm_learn logic), with direct-save fallback on LLM parse failure."""
    from team_memory.services.llm.llm_parser import (
        LLMParseError,
        parse_content,
    )
    from team_memory.utils.secret_redactor import redact_fields

    cleaned_content, _ = redact_fields(
        {"content": content},
        context="experience.save_from_content",
        actor=user,
    )
    content = cleaned_content["content"] or ""

    ext = getattr(settings, "extraction", None)
    quality_min = ext.quality_gate if ext is not None else 2
    retry_once = (ext.max_retries > 0) if ext is not None else True

    fallback_used = False
    try:
        parsed = await parse_content(
            content=content,
            llm_config=settings.llm,
            as_group=False,
            quality_min_score=quality_min,
            quality_retry_once=retry_once,
        )
    except LLMParseError as e:
        logger.warning(
            "op_save: LLM parse failed (%s); falling back to direct save mode",
            e,
        )
        fallback_used = True
        parsed = {
            "title": _derive_fallback_title(content),
            "problem": content,
            "solution": content,
            "tags": [],
            "experience_type": experience_type or "general",
        }

    extracted_tags = parsed.get("tags", [])
    if tags:
        extracted_tags = list(set(extracted_tags + [t.lower() for t in tags]))

    async with get_session(db_url) as session:
        save_kwargs: dict = {
            "session": session,
            "title": parsed.get("title", "Untitled"),
            "problem": parsed.get("problem", ""),
            "solution": parsed.get("solution"),
            "created_by": user,
            "tags": extracted_tags,
            "source": "pipeline",
            "exp_status": "draft",
            "visibility": "project" if scope == "project" else "private",
            "experience_type": parsed.get("experience_type") or experience_type or "general",
            "project": project,
        }
        if group_key:
            save_kwargs["group_key"] = group_key
        if epistemic_tier is not None:
            save_kwargs["epistemic_tier"] = epistemic_tier
        if evidence is not None:
            save_kwargs["evidence"] = evidence
        result = await service.save(**save_kwargs)

    if result.get("error"):
        return {
            "error": True,
            "message": result.get("message", "Save failed."),
            "code": "internal_error",
        }

    if result.get("status") == "duplicate_detected":
        return {
            "message": (
                f"Found {len(result['candidates'])} similar experiences. The knowledge may already exist."
            ),
            "duplicate_detected": True,
            "data": {"candidates": result["candidates"]},
        }

    _ops_mod = sys.modules.get("team_memory.services.memory.memory_operations")
    _facade_fn = getattr(_ops_mod, "_try_extract_and_save_personal_memory", None)
    extract_fn = (
        _facade_fn
        if _facade_fn is not None and _facade_fn is not _ORIG_TRY_EXTRACT
        else _try_extract_and_save_personal_memory
    )
    task = asyncio.create_task(
        extract_fn(
            content,
            user,
            settings,
            embedding_provider=embedding_provider,
            db_url=db_url,
        )
    )
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)
    await asyncio.sleep(0)
    data_payload: dict = {
        "id": result.get("id"),
        "title": result.get("title"),
        "tags": result.get("tags", []),
        "status": result.get("exp_status"),
        "mutation_action": result.get("mutation_action", "ADD"),
    }
    if fallback_used:
        data_payload["fallback"] = True
        msg = (
            f"Knowledge saved via fallback direct mode (LLM parse failed; "
            f"tip: pass title + problem + solution directly for fast save): "
            f"{parsed.get('title', 'Untitled')}"
        )
    else:
        msg = f"Knowledge extracted and saved: {parsed.get('title', 'Untitled')}"
    return {
        "message": msg,
        "data": data_payload,
    }


async def _process_piggybacked_feedback(
    *,
    service: object,
    user: str,
    helpful_ids: list[str] | None,
    outdated_ids: list[str] | None,
) -> dict[str, int]:
    """Record explicit agent feedback piggybacked on a memory_save call."""
    counts = {"helpful": 0, "outdated": 0}
    if helpful_ids:
        for hid in helpful_ids:
            clean = str(hid).strip()
            if not clean:
                continue
            try:
                await service.feedback(
                    experience_id=clean,
                    rating=5,
                    feedback_by=user,
                    comment="piggybacked helpful feedback via memory_save",
                    source="explicit_agent",
                )
                counts["helpful"] += 1
            except Exception as e:
                logger.warning(
                    "op_save: failed to record piggybacked helpful feedback for %s: %s",
                    clean,
                    e,
                )
    if outdated_ids:
        for oid in outdated_ids:
            clean = str(oid).strip()
            if not clean:
                continue
            try:
                await service.feedback(
                    experience_id=clean,
                    rating=1,
                    feedback_by=user,
                    comment="piggybacked outdated feedback via memory_save",
                    source="explicit_agent",
                )
                counts["outdated"] += 1
            except Exception as e:
                logger.warning(
                    "op_save: failed to record piggybacked outdated feedback for %s: %s",
                    clean,
                    e,
                )
    return counts


async def op_save(
    user: str,
    *,
    service: object,
    settings: object,
    db_url: str,
    embedding_provider: object,
    title: str | None = None,
    problem: str | None = None,
    solution: str | None = None,
    content: str | None = None,
    tags: list[str] | None = None,
    scope: str = "project",
    experience_type: str | None = None,
    project: str | None = None,
    group_key: str | None = None,
    resolve_mutations: bool = False,
    epistemic_tier: str | None = None,
    evidence: str | None = None,
    helpful_experience_ids: list[str] | None = None,
    outdated_experience_ids: list[str] | None = None,
) -> dict:
    """Unified write: route to direct save or LLM parse based on input."""
    resolved_project = _resolve_project(project)

    if content and len(content) > settings.mcp.max_content_chars:
        return {
            "error": True,
            "message": f"Content too long. Max {settings.mcp.max_content_chars} characters.",
            "code": "content_too_long",
        }

    if tags:
        if len(tags) > settings.mcp.max_tags:
            return {
                "error": True,
                "message": f"Too many tags. Maximum {settings.mcp.max_tags} allowed.",
                "code": "validation_error",
            }
        for tag in tags:
            if len(tag) > settings.mcp.max_tag_length:
                return {
                    "error": True,
                    "message": (
                        f"Tag too long (max {settings.mcp.max_tag_length} chars): {tag[:20]}..."
                    ),
                    "code": "validation_error",
                }

    if scope == "archive":
        return {
            "error": True,
            "message": (
                "scope='archive' is no longer supported. Use the /archive skill or POST /api/v1/archives instead."
            ),
            "code": "scope_removed",
        }

    has_direct = bool(
        title
        and title.strip()
        and ((problem and problem.strip()) or (solution and solution.strip()))
    )

    if not has_direct and content and content.strip():
        content_res = await _save_from_content(
            content=content,
            tags=tags,
            user=user,
            project=resolved_project,
            settings=settings,
            service=service,
            db_url=db_url,
            embedding_provider=embedding_provider,
            group_key=group_key,
            scope=scope,
            experience_type=experience_type,
            epistemic_tier=epistemic_tier,
            evidence=evidence,
        )
        if not content_res.get("error") and (helpful_experience_ids or outdated_experience_ids):
            fb_counts = await _process_piggybacked_feedback(
                service=service,
                user=user,
                helpful_ids=helpful_experience_ids,
                outdated_ids=outdated_experience_ids,
            )
            if fb_counts["helpful"] > 0 or fb_counts["outdated"] > 0:
                if isinstance(content_res.get("data"), dict):
                    content_res["data"]["piggybacked_feedback"] = fb_counts
        return content_res

    if not has_direct:
        return {
            "error": True,
            "message": (
                "Provide either: (1) title + problem for direct save, or (2) content for LLM extraction."
            ),
            "code": "validation_error",
        }

    if content and content.strip():
        if not solution or not solution.strip():
            solution = content
        elif content.strip() not in solution:
            solution = f"{solution}\n\n{content}"
    if not problem or not problem.strip():
        problem = content or solution or title

    async with get_session(db_url) as session:
        save_kwargs: dict = {
            "session": session,
            "title": title,
            "problem": problem,
            "solution": solution,
            "created_by": user,
            "tags": tags,
            "source": "auto_extract",
            "exp_status": "published",
            "visibility": "project" if scope == "project" else "private",
            "experience_type": experience_type or "general",
            "project": resolved_project,
            "group_key": group_key,
        }
        if resolve_mutations:
            save_kwargs["resolve_mutations"] = True
        if epistemic_tier is not None:
            save_kwargs["epistemic_tier"] = epistemic_tier
        if evidence is not None:
            save_kwargs["evidence"] = evidence
        result = await service.save(**save_kwargs)

    if result.get("error"):
        return {
            "error": True,
            "message": result.get("message", "Save failed."),
            "code": "internal_error",
        }

    if result.get("status") == "duplicate_detected":
        return {
            "message": (
                f"Found {len(result['candidates'])} similar experiences. The knowledge may already exist."
            ),
            "duplicate_detected": True,
            "data": {"candidates": result["candidates"]},
        }

    data_out: dict = {
        "id": result.get("id"),
        "title": result.get("title"),
        "status": result.get("exp_status") or result.get("status"),
        "mutation_action": result.get("mutation_action", "ADD"),
    }
    if result.get("epistemic_tier"):
        data_out["epistemic_tier"] = result["epistemic_tier"]
    if result.get("evidence_anchors"):
        data_out["evidence_anchors"] = result["evidence_anchors"]
    if result.get("superseded_id"):
        data_out["superseded_id"] = result["superseded_id"]
    if result.get("target_id"):
        data_out["target_id"] = result["target_id"]

    if helpful_experience_ids or outdated_experience_ids:
        fb_counts = await _process_piggybacked_feedback(
            service=service,
            user=user,
            helpful_ids=helpful_experience_ids,
            outdated_ids=outdated_experience_ids,
        )
        if fb_counts["helpful"] > 0 or fb_counts["outdated"] > 0:
            data_out["piggybacked_feedback"] = fb_counts

    return {
        "message": "Knowledge saved successfully.",
        "data": data_out,
    }


_DRAFT_PLACEHOLDER_RE_PATTERN = r"^(Draft [0-9a-fA-F]{6,}|Session [0-9a-zA-Z_-]+ draft)$"


def _validate_draft_payload(title: str, body: str, *, require_body: bool = True) -> str | None:
    """Return validation error message if draft title/body is empty or placeholder."""
    import re as _re

    from team_memory.utils.query_noise import is_automated_observer_prompt

    t = str(title or "").strip()
    b = str(body or "").strip()
    if not t or _re.match(_DRAFT_PLACEHOLDER_RE_PATTERN, t):
        return f"empty or placeholder title: {t!r}"
    if is_automated_observer_prompt(t) or is_automated_observer_prompt(b):
        return f"automated observer/system prompt draft: {t[:60]!r}"
    if require_body and not b:
        return "empty content"
    return None


async def op_draft_save(
    user: str,
    *,
    service: object,
    db_url: str,
    title: str,
    content: str,
    tags: list[str] | None = None,
    project: str | None = None,
    group_key: str | None = None,
    conversation_id: str | None = None,
    skip_dedup: bool = False,
) -> dict:
    """Pipeline write: save draft. Forces source='pipeline', exp_status='draft'."""
    err = _validate_draft_payload(title, content, require_body=True)
    if err:
        return {
            "error": True,
            "message": f"Refusing to save hollow draft ({err})",
            "code": "validation_error",
        }
    resolved_project = _resolve_project(project)

    async with get_session(db_url) as session:
        result = await service.save(
            session=session,
            title=title,
            problem=content,
            tags=tags,
            project=resolved_project,
            source="pipeline",
            exp_status="draft",
            visibility="project",
            experience_type="general",
            group_key=group_key,
            created_by=user,
            skip_dedup=skip_dedup,
        )

    if result.get("error"):
        return {
            "error": True,
            "message": result.get("message", "Save failed."),
            "code": "internal_error",
            "id": result.get("id"),
        }

    if result.get("status") == "duplicate_detected":
        return {
            "error": True,
            "message": result.get("message", "Duplicate detected"),
            "code": "duplicate_detected",
            "candidates": result.get("candidates"),
        }

    return {
        "id": result.get("id"),
        "status": "draft",
    }


async def op_draft_publish(
    user: str,
    *,
    service: object,
    draft_id: str,
    refined_content: str | None = None,
) -> dict:
    """Pipeline write: promote draft to published. Only works on pipeline drafts."""

    exp = await service.get_by_id(draft_id)
    if not exp:
        return {
            "error": True,
            "message": f"Experience {draft_id} not found",
            "code": "not_found",
        }
    if exp.get("source") not in ("pipeline", "obsidian"):
        return {
            "error": True,
            "message": f"Can only publish pipeline/obsidian drafts, got source='{exp.get('source')}'",
            "code": "validation_error",
        }
    if exp.get("status") != "draft":
        return {
            "error": True,
            "message": f"Can only publish drafts, got status='{exp.get('status')}'",
            "code": "validation_error",
        }

    # Guard against publishing empty or placeholder ghost cards
    import re as _re

    exp_title = str(exp.get("title") or "").strip()
    exp_problem = str(refined_content or exp.get("problem") or exp.get("description") or "").strip()
    exp_solution = str(exp.get("solution") or "").strip()
    effective_body = exp_solution or exp_problem
    is_placeholder_title = bool(_re.match(r"^(Draft [0-9a-fA-F]{6,}|Session [0-9a-zA-Z_-]+ draft)$", exp_title))
    if not exp_title or is_placeholder_title:
        return {
            "error": True,
            "message": f"Cannot publish draft {draft_id} with empty or placeholder title: {exp_title!r}",
            "code": "validation_error",
        }
    has_content_fields = any(k in exp for k in ("problem", "description", "solution"))
    if has_content_fields and not effective_body:
        return {
            "error": True,
            "message": f"Cannot publish draft {draft_id} with empty content",
            "code": "validation_error",
        }

    if refined_content:
        from team_memory.utils.secret_redactor import redact_fields

        cleaned_refined, _ = redact_fields(
            {"refined_content": refined_content},
            context="experience.draft_publish",
            actor=user,
        )
        refined_content = cleaned_refined["refined_content"]

    if hasattr(service, "publish_draft") and not hasattr(service.publish_draft, "_mock_name"):
        result = await service.publish_draft(
            draft_id,
            user=user,
            refined_content=refined_content,
        )
    else:
        update_kwargs = {"experience_id": draft_id, "exp_status": "published", "user": user}
        if refined_content:
            update_kwargs["description"] = refined_content
        result = await service.update(**update_kwargs)

    if result is None:
        return {
            "error": True,
            "message": f"Failed to update experience {draft_id}",
            "code": "internal_error",
        }

    out = {
        "id": result.get("id"),
        "status": "published",
    }
    if result.get("mutation_action"):
        out["mutation_action"] = result["mutation_action"]
    if result.get("superseded_id"):
        out["superseded_id"] = result["superseded_id"]
    if result.get("retired_draft_id"):
        out["retired_draft_id"] = result["retired_draft_id"]
    return out


async def op_experience_update(
    user: str,
    *,
    service: object,
    experience_id: str,
    title: str | None = None,
    problem: str | None = None,
    solution: str | None = None,
    tags: list[str] | None = None,
    experience_type: str | None = None,
    exp_status: str | None = None,
) -> dict:
    """Update an existing experience in-place. Only provided fields are modified.

    Args:
        user: The user performing the update.
        experience_id: UUID of the experience to update.
        title: New title (optional).
        problem: New problem/description (optional).
        solution: New solution (optional).
        tags: New tags list (optional).
        experience_type: New type (optional).
        exp_status: New status (optional).

    Returns:
        Dict with updated experience data or error info.
    """

    kwargs: dict = {"experience_id": experience_id, "user": user}
    if title is not None:
        kwargs["title"] = title
    if problem is not None:
        kwargs["description"] = problem
    if solution is not None:
        kwargs["solution"] = solution
    if tags is not None:
        kwargs["tags"] = tags
    if experience_type is not None:
        kwargs["experience_type"] = experience_type
    if exp_status is not None:
        kwargs["exp_status"] = exp_status

    result = await service.update(**kwargs)

    if result is None:
        return {
            "error": True,
            "message": f"Experience {experience_id} not found",
            "code": "not_found",
        }

    return {
        "id": result.get("id"),
        "title": result.get("title"),
        "status": result.get("exp_status"),
        "message": "Experience updated successfully.",
    }
