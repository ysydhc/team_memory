"""Hook callback endpoints for the TM Daemon.

POST /hooks/after_response
POST /hooks/session_start
POST /hooks/before_prompt
POST /hooks/session_end
POST /hooks/archive
POST /hooks/mcp_callback
POST /hooks/session_timeout_check
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Request

from team_memory.daemon.refinement.pipeline import (
    _resolve_project,
    process_after_response,
    process_before_prompt,
    process_session_end,
    process_session_start,
    process_tool_observation,
)
from team_memory.daemon.runtime.app import _detect_source, send_daemon_alert
from team_memory.daemon.runtime.models import ArchiveHookPayload, HookPayload, MCPCallbackPayload
from team_memory.services.search.search_log_writer import (
    SearchLogWriter,
    evaluate_rule_based_adoption,
)

logger = logging.getLogger("daemon.app")

router = APIRouter()

# ---------------------------------------------------------------------------
# Payload health probe — detect broken hook pipelines early
# ---------------------------------------------------------------------------
_EMPTY_RESPONSE_COUNTS: dict[str, int] = {}  # key: model or source
_EMPTY_RESPONSE_ALERT_THRESHOLD = 5


async def _check_payload_health(raw: dict) -> None:
    """Alert if a source keeps sending empty response_text (broken pipeline)."""
    response_text = raw.get("response_text", "") or raw.get("agent_response", "") or raw.get("content", "") or ""
    source_key = raw.get("model", "") or _detect_source(raw) or "unknown"

    if response_text.strip():
        _EMPTY_RESPONSE_COUNTS[source_key] = 0
        return

    _EMPTY_RESPONSE_COUNTS[source_key] = _EMPTY_RESPONSE_COUNTS.get(source_key, 0) + 1
    count = _EMPTY_RESPONSE_COUNTS[source_key]

    if count == _EMPTY_RESPONSE_ALERT_THRESHOLD:
        logger.error(
            "[ALERT] after_response received %d consecutive empty response_text from source=%s",
            count,
            source_key,
        )
        await send_daemon_alert(
            title="Hook 链路断裂",
            body=(
                f"after_response 连续 {count} 次收到空 response_text。\n"
                f"来源: {source_key}\n"
                f"可能原因: hook 客户端 payload 格式变更，response_text 未正确传递。"
            ),
            severity="critical",
        )


_SHORT_CONFIRMATIONS = frozenset({
    "好的", "收到", "明白", "已处理", "已完成", "没问题", "继续下一步", "继续", "继续吧",
    "ok", "okay", "done", "gotit", "proceeding", "ack",
})


def _should_prune_from_response_buffer(response_text: str, tool_obs: list[dict] | None = None) -> bool:
    """Check if response is too brief, trivial or confirmation to justify an LLM attribution call."""
    if tool_obs:
        return False
    cleaned = (response_text or "").strip()
    if len(cleaned) < 20:
        return True
    norm = re.sub(r"[\s\.,!?;:，。！？；：、~_`\-\(\)\[\]]+", "", cleaned).lower()
    if norm in _SHORT_CONFIRMATIONS:
        return True
    return False


_MAX_BUFFERED_SESSIONS = 500


def _result_ids_signature(result_ids: list[Any] | None) -> str:
    """Compute a stable signature for a list of recalled experience IDs/dicts."""
    if not result_ids:
        return ""
    ids: list[str] = []
    for item in result_ids:
        if isinstance(item, dict):
            eid = str(item.get("id") or "").strip()
        else:
            eid = str(item or "").strip()
        if eid:
            ids.append(eid)
    if not ids:
        return ""
    return ",".join(sorted(set(ids)))


def _should_buffer_for_attribution(
    app: Any,
    conversation_id: str | None,
    query: str | None,
    result_ids: list[Any] | None,
) -> tuple[bool, str]:
    """Zero-loss gate before enqueueing into response_buffer.

    Skips:
      1. Empty result_ids (nothing to attribute).
      2. High-confidence noise queries (never burn LLM tokens on noise).
      3. Duplicate (conversation_id, result_id_set) already buffered in this session
         (avoids re-judging identical recalled cards across multi-turn conversations).
    """
    sig = _result_ids_signature(result_ids)
    if not sig:
        return False, "empty_results"

    from team_memory.daemon.refinement.query_noise import classify_noise_rule

    if query and query != "(mcp recall)" and classify_noise_rule(query) is not None:
        return False, "noise_query"

    if conversation_id:
        state = getattr(app, "state", None)
        if state is not None:
            cache: dict[str, set[str]] | None = getattr(state, "buffered_session_signatures", None)
            if cache is None:
                cache = {}
                state.buffered_session_signatures = cache
            seen = cache.get(conversation_id)
            if seen is not None and sig in seen:
                return False, "session_dedup"
            if len(cache) >= _MAX_BUFFERED_SESSIONS and conversation_id not in cache:
                # Evict oldest entry to keep memory bounded
                oldest_key = next(iter(cache))
                cache.pop(oldest_key, None)
            cache.setdefault(conversation_id, set()).add(sig)

    return True, "ok"


_MAX_IMPLICIT_RULE_PER_SEARCH = 2


async def _record_direct_rule_feedback(
    app: Any,
    search_log_id: str,
    result_ids: list[dict[str, Any]],
    matched_exp_ids: list[str],
    faithfulness_score: float = 1.0,
) -> None:
    """Record direct implicit positive feedback when a strong rule match is detected."""
    if not matched_exp_ids:
        return
    matched_exp_ids = matched_exp_ids[:_MAX_IMPLICIT_RULE_PER_SEARCH]
    try:
        from team_memory.config import load_settings
        from team_memory.services.analysis.implicit_feedback import record_implicit_positive_feedback

        cfg = getattr(app.state, "config", None)
        raw_dsn = getattr(app.state.search_log, "_dsn", None)
        if not raw_dsn and cfg:
            raw_dsn = str(getattr(cfg.database, "url", ""))
        if not raw_dsn:
            raw_dsn = str(load_settings().database.url)
        async_dsn = (
            raw_dsn.replace("postgresql://", "postgresql+asyncpg://", 1)
            if "+asyncpg" not in raw_dsn
            else raw_dsn
        )
        await record_implicit_positive_feedback(
            db_url=async_dsn,
            result_ids=result_ids,
            faithfulness_score=faithfulness_score,
            was_used=True,
            adopted_ids=matched_exp_ids,
            relevance_score=faithfulness_score,
            search_log_id=str(search_log_id),
            source="implicit_rule",
            weight=0.5,
        )
        logger.info(
            "[P0-1] Strong rule direct positive feedback recorded for search_log %s (eids=%s)",
            str(search_log_id)[:8],
            matched_exp_ids,
        )
    except Exception as err:
        logger.warning("[P0-1] Failed to record direct rule feedback: %s", err)


async def run_session_aggregate_attribution(app: Any, conversation_id: str) -> dict[str, Any]:
    """Perform session-level aggregate attribution across accumulated turns.

    When a session converges, ends, or times out, this aggregates all assistant
    messages and tool observations across the entire session to evaluate
    adoption of any unresolved recalls (both daemon and MCP). Strong matches
    immediately receive direct positive feedback and skip single-turn LLM judge.
    """
    if not conversation_id:
        return {"attributed": 0, "strong_rule": 0}

    session_recalls: dict[str, list[dict]] = getattr(app.state, "session_recalls", None)
    if session_recalls is None:
        session_recalls = {}
        app.state.session_recalls = session_recalls

    recalls = session_recalls.pop(conversation_id, [])
    if not recalls:
        return {"attributed": 0, "strong_rule": 0}

    buf = getattr(app.state, "buf", None)
    search_log: SearchLogWriter = getattr(app.state, "search_log", None)
    if not search_log or not buf:
        return {"attributed": 0, "strong_rule": 0}

    # Gather full session trajectory
    assistant_msgs: list[str] = []
    try:
        asst_objs = await buf.get_assistant_messages(conversation_id)
        if isinstance(asst_objs, list):
            for m in asst_objs:
                content = m.get("content") if isinstance(m, dict) else str(m)
                if content:
                    assistant_msgs.append(content)
    except Exception:
        logger.debug("Failed to get assistant messages for session aggregate attribution", exc_info=True)

    tool_obs: list[dict[str, Any]] = []
    if hasattr(buf, "get_tool_observations"):
        try:
            fetched_obs = await buf.get_tool_observations(conversation_id)
            if isinstance(fetched_obs, list):
                tool_obs.extend(fetched_obs)
        except Exception:
            logger.debug("Failed to load tool_obs for session aggregate attribution", exc_info=True)

    full_text = "\n\n".join(assistant_msgs)
    if not full_text.strip() and not tool_obs:
        return {"attributed": 0, "strong_rule": 0}

    attributed_count = 0
    strong_count = 0
    processed_logs: set[str] = set()

    for entry in recalls:
        s_log_id = str(entry.get("search_log_id") or "")
        r_ids = entry.get("result_ids") or []
        if not s_log_id or not r_ids or s_log_id in processed_logs:
            continue
        processed_logs.add(s_log_id)

        adoption_res = evaluate_rule_based_adoption(r_ids, full_text, tool_obs)
        was_adopted, matched_exp_ids = adoption_res
        is_strong = getattr(adoption_res, "is_strong", False)

        if was_adopted and hasattr(search_log, "record_rule_adoption"):
            await search_log.record_rule_adoption(s_log_id, matched_exp_ids)
            attributed_count += 1
            if is_strong:
                strong_count += 1
                strong_ids = getattr(adoption_res, "strong_matched_ids", None) or matched_exp_ids
                strong_score = getattr(adoption_res, "strong_score", 1.0)
                await _record_direct_rule_feedback(
                    app,
                    s_log_id,
                    r_ids,
                    strong_ids,
                    faithfulness_score=strong_score,
                )
                logger.info(
                    "[P1-1] Session aggregate attribution: strong rule match for log %s (exp=%s)",
                    s_log_id[:8],
                    strong_ids,
                )
            else:
                logger.info(
                    "[P1-1] Session aggregate attribution: rule match for log %s (exp=%s)",
                    s_log_id[:8],
                    matched_exp_ids,
                )

    return {"attributed": attributed_count, "strong_rule": strong_count}


@router.post("/hooks/after_response")
async def hook_after_response(request: Request) -> dict[str, Any]:
    """Process agent response (draft pipeline)."""
    app = request.app
    raw = await request.json()
    await _check_payload_health(raw)
    capture = getattr(app.state, "payload_capture", None)
    if capture:
        await capture.capture("/hooks/after_response", raw, source=_detect_source(raw))
    payload = HookPayload.model_validate(raw)
    result = await process_after_response(
        input_data=payload.model_dump(),
        config=app.state.config,
        sink=app.state.sink,
        buf=app.state.buf,
        detector=app.state.detector,
        refiner=app.state.refiner,
        metrics=getattr(app.state, "metrics", None),
    )
    # Resolve project from pipeline result (includes sticky session / prompt match) or workspace_roots
    resolved_project = (
        result.get("project")
        or _resolve_project(payload.workspace_roots, app.state.config)
        or ""
    )
    action = result.get("action", "")
    convergence = result.get("convergence", False)
    result["project"] = resolved_project
    logger.info(
        "[WRITE] after_response → project=%s action=%s convergence=%s",
        resolved_project,
        action,
        convergence,
    )
    # Evaluate usage: rule-based fast adoption + buffer response for faithfulness judgment.
    response_text = payload.response_text or payload.prompt
    if response_text:
        search_log: SearchLogWriter = app.state.search_log
        tool_obs = (
            result.get("tool_observations")
            or getattr(payload, "recent_tools", None)
            or raw.get("recent_tools")
            or []
        )

        # Look up cached search from before_prompt
        recent_searches: dict = app.state.recent_searches
        key = payload.conversation_id or resolved_project or "default"
        cached_search = recent_searches.pop(key, None)

        # Auto-buffer response for faithfulness evaluation + rule-based adoption
        try:
            response_buffer = getattr(app.state, "response_buffer", None)
            if cached_search and cached_search.get("log_id"):
                recent_log = {
                    "id": cached_search["log_id"],
                    "query": cached_search["query"],
                    "result_ids": cached_search["result_ids"],
                }
            elif not (cached_search and cached_search.get("mcp_calls")) and hasattr(
                search_log, "get_recent_with_results"
            ):
                # No cached daemon recall or explicit mcp_callback — last resort: most recent log with results.
                recent_log = await search_log.get_recent_with_results(
                    project=resolved_project or None,
                    hours_window=1,
                )
            else:
                recent_log = None

            recent_is_strong = False
            if recent_log and recent_log.get("id"):
                adoption_res = evaluate_rule_based_adoption(
                    recent_log.get("result_ids") or [],
                    response_text,
                    tool_obs,
                )
                was_adopted, matched_exp_ids = adoption_res
                recent_is_strong = getattr(adoption_res, "is_strong", False)
                if was_adopted and hasattr(search_log, "record_rule_adoption"):
                    await search_log.record_rule_adoption(
                        str(recent_log["id"]),
                        matched_exp_ids,
                    )
                    result["rule_adopted"] = True
                    result["adopted_experience_ids"] = matched_exp_ids
                    if recent_is_strong:
                        await _record_direct_rule_feedback(
                            app,
                            str(recent_log["id"]),
                            recent_log.get("result_ids") or [],
                            getattr(adoption_res, "strong_matched_ids", None) or matched_exp_ids,
                            faithfulness_score=getattr(adoption_res, "strong_score", 1.0),
                        )

            should_prune = _should_prune_from_response_buffer(response_text, tool_obs)
            if response_buffer is not None:
                if recent_log and recent_log.get("id"):
                    if recent_is_strong:
                        logger.info(
                            "[P0-1] Skipped response_buffer for search_log %s (strong rule attribution complete)",
                            str(recent_log["id"])[:8],
                        )
                    elif should_prune:
                        logger.info(
                            "[P0-1] Pruned trivial/intermediate response for search_log %s from response_buffer",
                            str(recent_log["id"])[:8],
                        )
                    else:
                        allow_buf, skip_reason = _should_buffer_for_attribution(
                            app,
                            payload.conversation_id,
                            recent_log.get("query"),
                            recent_log.get("result_ids"),
                        )
                        if allow_buf:
                            await response_buffer.add(
                                query=recent_log["query"],
                                agent_response=response_text[:10000],
                                result_ids=recent_log["result_ids"],
                                search_log_id=recent_log["id"],
                            )
                        else:
                            logger.info(
                                "[P0-1] Skipped response_buffer for search_log %s (%s)",
                                str(recent_log["id"])[:8],
                                skip_reason,
                            )

                # --- Always scan for unjudged MCP recall logs in this turn's window ---
                # MCP recalls (agent-invoked memory_recall) are logged by the server
                # with source='mcp'. They used to be captured only via the fragile
                # mcp_callback PostToolUse hook, so ~85% were missed. Scanning the
                # [last_user_message, now] window here captures them independent of
                # that hook; has_search_log() dedups against the paths above/below.
                t_end = datetime.now(timezone.utc)
                t_start = None
                conv_buf = getattr(app.state, "buf", None) or getattr(app.state, "conversation_buffer", None)
                if conv_buf and payload.conversation_id:
                    try:
                        t_start = await conv_buf.get_last_user_message_time(payload.conversation_id)
                    except Exception:
                        pass
                if not t_start:
                    from datetime import timedelta

                    t_start = t_end - timedelta(minutes=5)

                mcp_fallback = await search_log.find_unjudged_in_window(
                    t_start=t_start,
                    t_end=t_end,
                    project=resolved_project or None,
                    source="mcp",
                )
                if not mcp_fallback and resolved_project:
                    mcp_fallback = await search_log.find_unjudged_in_window(
                        t_start=t_start,
                        t_end=t_end,
                        project=None,
                        source="mcp",
                    )
                for mcp_log in mcp_fallback:
                    mcp_adoption_res = evaluate_rule_based_adoption(
                        mcp_log.get("result_ids") or [],
                        response_text,
                        tool_obs,
                    )
                    mcp_adopted, mcp_matched_ids = mcp_adoption_res
                    mcp_is_strong = getattr(mcp_adoption_res, "is_strong", False)
                    if mcp_adopted and hasattr(search_log, "record_rule_adoption"):
                        await search_log.record_rule_adoption(
                            str(mcp_log["id"]),
                            mcp_matched_ids,
                        )
                        result["rule_adopted"] = True
                        if mcp_is_strong:
                            await _record_direct_rule_feedback(
                                app,
                                str(mcp_log["id"]),
                                mcp_log.get("result_ids") or [],
                                getattr(mcp_adoption_res, "strong_matched_ids", None) or mcp_matched_ids,
                                faithfulness_score=getattr(mcp_adoption_res, "strong_score", 1.0),
                            )
                    if mcp_is_strong:
                        logger.info(
                            "[P0-1] Skipped response_buffer for MCP search_log %s (strong rule attribution complete)",
                            str(mcp_log["id"])[:8],
                        )
                    elif should_prune:
                        logger.info(
                            "[P0-1] Pruned trivial/intermediate turn for MCP search_log %s from response_buffer",
                            str(mcp_log["id"])[:8],
                        )
                    elif not await response_buffer.has_search_log(mcp_log["id"]):
                        allow_buf, skip_reason = _should_buffer_for_attribution(
                            app,
                            payload.conversation_id,
                            mcp_log.get("query"),
                            mcp_log.get("result_ids"),
                        )
                        if allow_buf:
                            await response_buffer.add(
                                query=mcp_log["query"] or "(mcp recall)",
                                agent_response=response_text[:10000],
                                result_ids=mcp_log["result_ids"],
                                search_log_id=mcp_log["id"],
                            )
                            logger.info(
                                "[EVAL]  buffered MCP search_log %s (window %s~%s)",
                                mcp_log["id"][:8],
                                t_start.strftime("%H:%M:%S"),
                                t_end.strftime("%H:%M:%S"),
                            )
                        else:
                            logger.info(
                                "[P0-1] Skipped response_buffer for MCP search_log %s (%s)",
                                str(mcp_log["id"])[:8],
                                skip_reason,
                            )

                # Process MCP recall calls registered by PostToolUse hooks
                mcp_calls = (cached_search or {}).get("mcp_calls", [])
                for mcp in mcp_calls:
                    if not mcp.get("search_log_id"):
                        continue
                    post_adoption_res = evaluate_rule_based_adoption(
                        mcp.get("result_ids", []) or [],
                        response_text,
                        tool_obs,
                    )
                    post_adopted, post_matched_ids = post_adoption_res
                    post_is_strong = getattr(post_adoption_res, "is_strong", False)
                    if post_adopted and hasattr(search_log, "record_rule_adoption"):
                        await search_log.record_rule_adoption(
                            str(mcp["search_log_id"]),
                            post_matched_ids,
                        )
                        result["rule_adopted"] = True
                        if post_is_strong:
                            await _record_direct_rule_feedback(
                                app,
                                str(mcp["search_log_id"]),
                                mcp.get("result_ids", []) or [],
                                getattr(post_adoption_res, "strong_matched_ids", None) or post_matched_ids,
                                faithfulness_score=getattr(post_adoption_res, "strong_score", 1.0),
                            )
                    if post_is_strong:
                        logger.info(
                            "[P0-1] Skipped response_buffer for cached MCP log %s (strong rule done)",
                            str(mcp["search_log_id"])[:8],
                        )
                    elif should_prune:
                        logger.info(
                            "[P0-1] Pruned trivial/intermediate turn for cached MCP search_log %s from response_buffer",
                            str(mcp["search_log_id"])[:8],
                        )
                    elif not await response_buffer.has_search_log(mcp["search_log_id"]):
                        allow_buf, skip_reason = _should_buffer_for_attribution(
                            app,
                            payload.conversation_id,
                            mcp.get("query") or mcp.get("tool_name"),
                            mcp.get("result_ids", []),
                        )
                        if allow_buf:
                            await response_buffer.add(
                                query=mcp.get("tool_name", "memory_recall"),
                                agent_response=response_text[:10000],
                                result_ids=mcp.get("result_ids", []),
                                search_log_id=mcp["search_log_id"],
                            )
                            logger.info(
                                "[EVAL]  buffered cached MCP search_log %s",
                                str(mcp["search_log_id"])[:8],
                            )
                        else:
                            logger.info(
                                "[P0-1] Skipped response_buffer for cached MCP search_log %s (%s)",
                                str(mcp["search_log_id"])[:8],
                                skip_reason,
                            )

                # Check if batch threshold reached — wake persistent async worker
                if await response_buffer.should_batch():
                    eval_worker = getattr(app.state, "evaluation_worker", None)
                    if eval_worker is not None:
                        logger.info("[EVAL]  attribution batch threshold reached, waking async eval worker")
                        eval_worker.trigger()
                    else:
                        logger.warning(
                            "[EVAL]  attribution batch threshold reached, but evaluation_worker is not initialized"
                        )
        except Exception as e:
            logger.info("Faithfulness buffer capture failed: %s", e, exc_info=True)
            await send_daemon_alert(
                title="Faithfulness Buffer Error",
                body=f"Faithfulness buffer capture failed: {e}",
                severity="warning",
            )
    if (convergence or action == "needs_refinement") and payload.conversation_id:
        try:
            agg_res = await run_session_aggregate_attribution(app, payload.conversation_id)
            if agg_res.get("attributed", 0) > 0:
                result["session_aggregate_attribution"] = agg_res
        except Exception as agg_err:
            logger.warning("[P1-1] session aggregate attribution on after_response error: %s", agg_err)
    return result


@router.post("/hooks/session_start")
async def hook_session_start(request: Request) -> dict[str, Any]:
    """Inject project context at session start."""
    app = request.app
    raw = await request.json()
    capture = getattr(app.state, "payload_capture", None)
    if capture:
        await capture.capture("/hooks/session_start", raw, source=_detect_source(raw))
    payload = HookPayload.model_validate(raw)
    result = await process_session_start(
        input_data=payload.model_dump(),
        config=app.state.config,
        sink=app.state.sink,
        buf=app.state.buf,
    )
    project = result.get("project", "")
    has_ctx = bool(result.get("additional_context", ""))
    logger.info(
        "[READ]  session_start → project=%s context=%s",
        project,
        "yes" if has_ctx else "none",
    )
    return result


@router.post("/hooks/before_prompt")
async def hook_before_prompt(request: Request) -> dict[str, Any]:
    """Retrieve relevant memories before prompt."""
    app = request.app
    raw = await request.json()
    capture = getattr(app.state, "payload_capture", None)
    if capture:
        await capture.capture("/hooks/before_prompt", raw, source=_detect_source(raw))
    payload = HookPayload.model_validate(raw)
    result = await process_before_prompt(
        input_data=payload.model_dump(),
        config=app.state.config,
        sink=app.state.sink,
        buf=app.state.buf,
        metrics=getattr(app.state, "metrics", None),
        intent_gate=getattr(app.state, "intent_gate", None),
    )
    project = result.get("project", "")
    all_results = result.get("results", [])
    n_results = len(all_results)
    query_preview = payload.prompt[:60] if payload.prompt else ""
    # Log result titles and ids for debugging
    result_lines = []
    for i, r in enumerate(all_results[:5]):
        tid = r.get("id", "?")
        title = r.get("title", "?")[:50]
        result_lines.append(f'  #{i + 1} "{title}" [{tid[:8]}]')
    extra = "\n" + "\n".join(result_lines) if result_lines else ""
    logger.info(
        '[READ]  before_prompt → project=%s query="%s" results=%d%s',
        project,
        query_preview,
        n_results,
        extra,
    )
    # Write search log for evaluation (skip trivially short queries)
    min_query_len = 5
    if query_preview and len(query_preview.strip()) >= min_query_len:
        recent_searches: dict = app.state.recent_searches
        key = payload.conversation_id or project or "default"
        existing = recent_searches.get(key)
        now_mono = time.monotonic()
        # Dedup repeated before_prompt calls with the exact same query in the active turn
        if (
            existing
            and existing.get("log_id")
            and existing.get("query") == query_preview
            and (now_mono - float(existing.get("T1") or 0.0)) < 300.0
        ):
            logger.debug(
                "[READ]  before_prompt duplicate query suppressed for key=%s log_id=%s",
                key[:8],
                str(existing["log_id"])[:8],
            )
            return result

        search_log: SearchLogWriter = app.state.search_log
        log_result_ids = [
            {
                "id": r.get("id", ""),
                "score": r.get("score", 0),
                "source": str(r.get("_source", "mem")),
                "title": str(r.get("title") or "")[:120],
            }
            for r in all_results[:5]
        ]
        # Noise flags from the entry gate — written but excluded from stats.
        is_noise = result.get("is_noise")
        noise_reason = result.get("noise_reason")
        log_id = await search_log.log_search(
            query=query_preview,
            project=project or "default",
            source="daemon",
            intent_type=str(result.get("intent") or "general"),
            result_ids=log_result_ids if log_result_ids else None,
            is_noise=True if is_noise else None,
            noise_reason=noise_reason,
        )
        # Cache for after_response correlation
        if log_id:
            conv_id = payload.conversation_id
            if conv_id:
                s_recalls = getattr(app.state, "session_recalls", None)
                if s_recalls is None:
                    s_recalls = {}
                    app.state.session_recalls = s_recalls
                s_recalls.setdefault(conv_id, []).append({
                    "search_log_id": log_id,
                    "result_ids": log_result_ids,
                    "query": query_preview,
                    "created_at": time.time(),
                })
            prev_mcp_calls = list((existing or {}).get("mcp_calls") or [])
            recent_searches[key] = {
                "log_id": log_id,
                "query": query_preview,
                "result_ids": log_result_ids,
                "project": project,
                "T1": now_mono,  # monotonic timestamp for window matching
                "T1_iso": datetime.now(timezone.utc).isoformat(),
                "mcp_calls": prev_mcp_calls,  # populated by /hooks/mcp_callback
            }
    return result


@router.post("/hooks/session_end")
async def hook_session_end(request: Request) -> dict[str, Any]:
    """Flush remaining drafts at session end."""
    app = request.app
    raw = await request.json()
    capture = getattr(app.state, "payload_capture", None)
    if capture:
        await capture.capture("/hooks/session_end", raw, source=_detect_source(raw))
    payload = HookPayload.model_validate(raw)
    result = await process_session_end(
        input_data=payload.model_dump(),
        config=app.state.config,
        sink=app.state.sink,
        buf=app.state.buf,
        refiner=app.state.refiner,
    )
    flushed = result.get("flushed", False)
    if payload.conversation_id:
        try:
            agg_res = await run_session_aggregate_attribution(app, payload.conversation_id)
            if agg_res.get("attributed", 0) > 0:
                result["session_aggregate_attribution"] = agg_res
        except Exception as agg_err:
            logger.warning("[P1-1] session aggregate attribution on session_end error: %s", agg_err)
    logger.info(
        "[WRITE] session_end → conversation=%s flushed=%s",
        payload.conversation_id[:8] if payload.conversation_id else "?",
        flushed,
    )
    return result


@router.post("/hooks/archive")
async def hook_archive(request: Request) -> dict[str, Any]:
    """Unified archive hook endpoint: experience refinement + L0/L1/L2 session archive."""
    from team_memory.daemon.refinement.session_archiver import process_session_archive
    from team_memory.utils.query_noise import is_automated_observer_prompt, is_system_helper_session

    app = request.app
    raw = await request.json()
    capture = getattr(app.state, "payload_capture", None)
    if capture:
        await capture.capture("/hooks/archive", raw, source=_detect_source(raw))
    payload = ArchiveHookPayload.model_validate(raw)

    # Shield automated observer / PASEO-HUB / scheduled inspection sessions before queueing or dedup
    observer_hit = is_system_helper_session(payload.title, project=payload.project)
    if not observer_hit and payload.messages:
        for msg in payload.messages:
            if isinstance(msg, dict) and str(msg.get("role") or "user").strip().lower() == "user":
                msg_text = str(msg.get("content") or msg.get("text") or "")
                if is_automated_observer_prompt(msg_text):
                    observer_hit = True
                    break
    if not observer_hit and not payload.messages and payload.conversation_id:
        buf = getattr(app.state, "buf", None)
        if buf is not None and hasattr(buf, "get_user_messages"):
            src_prefix = (payload.source or "paseo").strip().lower() or "paseo"
            cand_ids = [payload.conversation_id]
            if not payload.conversation_id.startswith(f"{src_prefix}-"):
                cand_ids.append(f"{src_prefix}-{payload.conversation_id}")
            for cid in cand_ids:
                try:
                    buffered_users = await buf.get_user_messages(cid)
                    if isinstance(buffered_users, list) and any(
                        is_automated_observer_prompt(str(u)) for u in buffered_users
                    ):
                        observer_hit = True
                        break
                except Exception:
                    continue

    if observer_hit:
        logger.info(
            "[ARCHIVE] hook_archive → conversation=%s status=ignored_observer exp_queued=False arch_queued=False",
            payload.conversation_id[:8] if payload.conversation_id else "?",
        )
        return {
            "status": "ignored_observer",
            "reason": "automated_observer_session",
            "conversation_id": payload.conversation_id,
            "experience_queued": False,
            "archive_queued": False,
        }

    bg_tasks: set[Any] | None = getattr(app.state, "archive_tasks", None)
    if bg_tasks is None:
        bg_tasks = set()
        app.state.archive_tasks = bg_tasks

    result = await process_session_archive(
        input_data=payload.model_dump(),
        config=app.state.config,
        sink=app.state.sink,
        buf=app.state.buf,
        background_tasks=bg_tasks,
    )

    if payload.conversation_id:
        try:
            agg_res = await run_session_aggregate_attribution(app, payload.conversation_id)
            if agg_res.get("attributed", 0) > 0:
                result["session_aggregate_attribution"] = agg_res
        except Exception as agg_err:
            logger.debug("[ARCHIVE] session aggregate attribution skipped: %s", agg_err)

    metrics = getattr(app.state, "metrics", None)
    if metrics:
        await asyncio.to_thread(
            metrics.record,
            "hook_calls_total",
            1,
            {
                "source": payload.source or "paseo",
                "event": "archive",
                "project": str(result.get("project") or "unknown"),
            },
        )
    logger.info(
        "[ARCHIVE] hook_archive → conversation=%s status=%s exp_queued=%s arch_queued=%s",
        payload.conversation_id[:8] if payload.conversation_id else "?",
        result.get("status"),
        result.get("experience_queued", False),
        result.get("archive_queued", False),
    )
    return result


@router.post("/hooks/mcp_callback")
async def hook_mcp_callback(request: Request) -> dict[str, Any]:
    """Register an MCP recall result from a PostToolUse hook.

    PostToolUse / afterMCPExecution / post_tool_call hooks call this
    after the AI successfully invokes a TM recall tool.  The daemon
    stores the search_log_id in ``recent_searches[session_id].mcp_calls``
    so that ``after_response`` can correlate it with the AI's answer.
    """
    app = request.app
    raw = await request.json()
    capture = getattr(app.state, "payload_capture", None)
    if capture:
        await capture.capture("/hooks/mcp_callback", raw, source=_detect_source(raw))
    payload = MCPCallbackPayload.model_validate(raw)
    recent_searches: dict = app.state.recent_searches
    key = payload.session_id

    if payload.session_id and payload.search_log_id:
        s_recalls = getattr(app.state, "session_recalls", None)
        if s_recalls is None:
            s_recalls = {}
            app.state.session_recalls = s_recalls
        s_recalls.setdefault(payload.session_id, []).append({
            "search_log_id": str(payload.search_log_id),
            "result_ids": payload.result_ids or [],
            "query": payload.tool_name or "mcp_recall",
            "created_at": time.time(),
        })

    if key in recent_searches:
        # Session already has a before_prompt entry — append MCP call
        recent_searches[key]["mcp_calls"].append(
            {
                "tool_use_id": payload.tool_use_id,
                "search_log_id": payload.search_log_id,
                "result_ids": payload.result_ids,
                "tool_name": payload.tool_name,
            }
        )
        logger.info(
            "[MCP]   mcp_callback → session=%s tool=%s log_id=%s..%s",
            key[:8],
            payload.tool_name,
            payload.search_log_id[:8] if payload.search_log_id else "?",
            payload.tool_use_id[:8] if payload.tool_use_id else "?",
        )
    else:
        # No before_prompt entry yet — create a stub entry
        recent_searches[key] = {
            "log_id": None,
            "query": "",
            "result_ids": [],
            "project": "",
            "T1": time.monotonic(),
            "T1_iso": datetime.now(timezone.utc).isoformat(),
            "mcp_calls": [
                {
                    "tool_use_id": payload.tool_use_id,
                    "search_log_id": payload.search_log_id,
                    "result_ids": payload.result_ids,
                    "tool_name": payload.tool_name,
                }
            ],
        }
        logger.info(
            "[MCP]   mcp_callback → session=%s (no before_prompt) tool=%s",
            key[:8],
            payload.tool_name,
        )

    return {"status": "ok", "mcp_calls": len(recent_searches[key]["mcp_calls"])}


@router.post("/hooks/session_timeout_check")
async def hook_session_timeout_check(request: Request) -> dict[str, Any]:
    """Return active sessions that have been idle for >= 30 minutes."""
    from datetime import timedelta

    app = request.app
    buf_obj = app.state.buf
    sessions = await buf_obj.get_active_sessions()
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=30)
    timed_out = []
    for s in sessions:
        updated_at = s.get("updated_at")
        if not updated_at:
            continue
        try:
            dt = datetime.fromisoformat(str(updated_at))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if dt <= cutoff:
                s_id = s["id"]
                timed_out.append(s_id)
                try:
                    await run_session_aggregate_attribution(app, s_id)
                except Exception as agg_err:
                    logger.warning(
                        "[P1-1] session aggregate attribution timeout error for %s: %s",
                        s_id[:8],
                        agg_err,
                    )
        except (ValueError, TypeError):
            continue
    return {"timed_out_sessions": timed_out}


@router.post("/hooks/tool_observation")
async def hook_tool_observation(request: Request) -> dict[str, Any]:
    """Record a coding/terminal tool execution observation from PostToolUse."""
    app = request.app
    raw = await request.json()
    capture = getattr(app.state, "payload_capture", None)
    if capture:
        await capture.capture("/hooks/tool_observation", raw, source=_detect_source(raw))
    result = await process_tool_observation(
        input_data=raw,
        config=app.state.config,
        buf=app.state.buf,
    )
    logger.debug(
        "[OBS]   tool_observation → session=%s tool=%s action=%s",
        str(raw.get("conversation_id", ""))[:8],
        raw.get("tool_name", "?"),
        result.get("action", ""),
    )
    return result


@router.post("/ingest/session")
async def ingest_session(request: Request) -> dict[str, Any]:
    """Ingest a single conversation session (e.g. from ChatGPT Userscript or AGY)."""
    from team_memory.daemon.refinement.chatgpt_importer import import_chatgpt_sessions

    app = request.app
    raw = await request.json()
    project = str(raw.get("project") or "")
    dry_run = bool(raw.get("dry_run", False))
    conversations = raw.get("conversations") if isinstance(raw.get("conversations"), list) else [raw]
    result = await import_chatgpt_sessions(
        buf=app.state.buf,
        raw_conversations=conversations,
        project=project,
        dry_run=dry_run,
    )
    return result


@router.post("/ingest/batch")
async def ingest_batch(request: Request) -> dict[str, Any]:
    """Ingest a batch of sessions from ChatGPT export or Antigravity brain directory."""
    from datetime import datetime

    from team_memory.daemon.observe.agy_transcript_watcher import import_agy_sessions
    from team_memory.daemon.refinement.chatgpt_importer import import_chatgpt_sessions

    app = request.app
    raw = await request.json()
    source = str(raw.get("source") or "chatgpt").lower()
    project = str(raw.get("project") or "")
    dry_run = bool(raw.get("dry_run", False))

    since_val = raw.get("since_ts") if raw.get("since_ts") is not None else raw.get("since")
    since_ts: float | None = None
    if isinstance(since_val, (int, float)):
        since_ts = float(since_val)
    elif isinstance(since_val, str) and since_val.strip():
        try:
            since_ts = float(since_val)
        except ValueError:
            try:
                since_ts = datetime.fromisoformat(since_val).timestamp()
            except ValueError:
                since_ts = None

    if source in ("antigravity", "agy"):
        return await import_agy_sessions(
            buf=app.state.buf,
            brain_dir=raw.get("brain_dir"),
            file_path=raw.get("file_path"),
            project=project,
            since_ts=since_ts,
            dry_run=dry_run,
        )

    conversations = raw.get("conversations") if isinstance(raw.get("conversations"), list) else None
    return await import_chatgpt_sessions(
        buf=app.state.buf,
        file_path=raw.get("file_path"),
        raw_conversations=conversations,
        project=project,
        since_ts=since_ts,
        dry_run=dry_run,
    )
