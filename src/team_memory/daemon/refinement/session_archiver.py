"""Unified session archive & experience extraction pipeline for TM Daemon.

Triggered by ``POST /hooks/archive`` (e.g. Paseo ``agent.archive.after`` /
``workspace.archive.after`` hooks or CLI session close hooks).

Responsibilities:
1. Idempotency via ``ConversationBuffer`` ``session_archive_records`` keyed by
   ``scope_ref`` + ``content_hash`` (skips unchanged re-archives in 0ms; updates
   in-place when an unarchived session gains new turns and is archived again).
2. Stage-1 0ms value gate to filter empty/trivial chitchat before any LLM call.
3. Experience extraction: hydrates ``ConversationBuffer`` (with topic segmentation
   for long sessions + tool trajectory observations), flushes personal memory, and
   marks ``needs_refinement`` for ``RefinementWorker``.
4. Session Archive (L0/L1/L2): synthesizes a structured ``session_archive`` via LLM
   and upserts through ``TMSink.archive_upsert`` with linked experiences.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from team_memory.daemon.buffers.conversation_buffer import ConversationBuffer
from team_memory.daemon.integration.tm_sink import TMSink
from team_memory.daemon.refinement.chatgpt_importer import (
    evaluate_chatgpt_session_value,
    infer_project_from_chatgpt_session,
    split_into_topic_segments,
)
from team_memory.daemon.refinement.pipeline import (
    _resolve_project_with_meta,
    _try_extract_personal_memory,
)
from team_memory.daemon.refinement.refinement_worker import _llm_api_reachable
from team_memory.daemon.runtime.config import DaemonConfig
from team_memory.project_resolver import canonicalize_project_name
from team_memory.services.llm.llm_parser import LLMParseError, _extract_json, call_llm_openai

logger = logging.getLogger("daemon.session_archiver")

_WORKTREE_REPO_RE = re.compile(r"/(?:\.paseo/worktrees|\.worktrees|worktrees)/([^/]+)/")

_SESSION_ARCHIVE_PROMPT = """\
你是一个技术研发会话归档助手。请根据项目「{project}」的完整对话摘要与工具执行轨迹，\
判断是否值得沉淀为团队档案馆（Session Archive）记录，并在值得沉淀时生成结构化 L0/L1/L2 归档内容。

**判定准则（should_archive）**:
- 设为 `false` 的情况：纯寒暄/闲聊、简单常识问答、没有任何结论或实质产出的中途放弃对话、纯机械重复口令。
- 设为 `true` 的情况：包含具体的需求设计与实现、架构决策、疑难排障与根因定位、\
配置/脚本改造、性能优化或完整的技术调研结论。

**输出字段要求（should_archive=true 时必填）**:
- `title`: 格式建议为「会话归档 {date_str} — <具体技术主题与核心产出>」，\
长度 10~120 字，具体可检索，禁止泛泛写「日常开发」「问题修复」。
- `value_summary`: 1~2 句话概括本次会话的核心工程价值与结论（不超过 300 字）。
- `overview`: L1 结构化概览（Markdown 列表，300~1500 字），覆盖：背景与目标、关键决策/根因、落地结果。
- `solution_doc`: L2 完整技术归档正文（Markdown，不少于 200 字），\
严格保留对话与工具轨迹中的真实文件路径、类名/函数名、配置项、关键命令与验证结果，推荐章节：
  1. `## 背景与问题`
  2. `## 关键决策与根因分析`
  3. `## 核心实现与变更清单`
  4. `## 验证结果与后续注意`
- `conversation_summary`: 按时间顺序列出本次交互推进脉络（不超过 800 字）。
- `tags`: 3~8 个小写英文技术标签（如 `["paseo", "team-memory", "session-archive"]`）。

严格仅返回以下 JSON 对象（禁止使用 markdown 代码块包裹）：
{{
  "should_archive": true,
  "reason": "简要说明归档或跳过原因",
  "title": "会话归档 {date_str} — ...",
  "value_summary": "...",
  "overview": "...",
  "solution_doc": "## 背景与问题\\n...",
  "conversation_summary": "...",
  "tags": ["tag1", "tag2", "session-archive"]
}}

会话标题: {session_title}
对话与工具轨迹:
{digest}
"""


def normalize_archive_messages(raw_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize raw timeline messages into alternating user/assistant turns."""
    merged: list[dict[str, Any]] = []
    for raw in raw_messages or []:
        if not isinstance(raw, dict):
            continue
        raw_role = str(raw.get("role") or "").strip().lower()
        role = "assistant" if raw_role in ("assistant", "tool", "model") else "user"
        content = str(raw.get("content") or raw.get("text") or "").strip()
        if not content:
            continue
        if merged and merged[-1]["role"] == role:
            merged[-1]["content"] = f"{merged[-1]['content']}\n\n{content}"
        else:
            merged.append({"role": role, "content": content})
    return merged


def normalize_tool_observations(raw_tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize tool call items from Paseo/IDE timelines."""
    normalized: list[dict[str, Any]] = []
    for item in raw_tools or []:
        if not isinstance(item, dict):
            continue
        tool_name = str(item.get("tool_name") or item.get("name") or "").strip()
        if not tool_name:
            continue
        raw_files = item.get("target_files")
        target_files: list[str] = []
        if isinstance(raw_files, list):
            target_files = [str(f).strip() for f in raw_files if str(f).strip()]
        elif item.get("target_file"):
            target_files = [str(item["target_file"]).strip()]
        exit_code_raw = item.get("exit_code")
        exit_code = int(exit_code_raw) if isinstance(exit_code_raw, int) else None
        normalized.append(
            {
                "tool_name": tool_name[:100],
                "command_summary": str(item.get("command_summary") or item.get("command") or "")[:300],
                "target_files": target_files[:10],
                "exit_code": exit_code,
                "error_excerpt": str(item.get("error_excerpt") or "")[:500],
                "succeeded": bool(item.get("succeeded", True)),
            }
        )
    return normalized


def compute_session_content_hash(
    messages: list[dict[str, Any]],
    tool_observations: list[dict[str, Any]],
) -> str:
    """Compute a stable SHA-256 hash over normalized messages and tool count."""
    hasher = hashlib.sha256()
    hasher.update(f"msgs:{len(messages)}|tools:{len(tool_observations)}\n".encode("utf-8"))
    for msg in messages:
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        hasher.update(f"{role}:{len(content)}:{content[:200]}:{content[-200:]}\n".encode("utf-8"))
    return hasher.hexdigest()[:32]


def evaluate_archive_worthiness(
    messages: list[dict[str, Any]],
    tool_observations: list[dict[str, Any]],
    title: str = "",
) -> tuple[bool, bool, float, str]:
    """Stage-1 0ms value gate returning (experience_worthy, archive_worthy, score, reason)."""
    user_msgs = [m for m in messages if m.get("role") == "user"]
    asst_msgs = [m for m in messages if m.get("role") == "assistant"]
    if not user_msgs or not asst_msgs:
        return False, False, 0.0, "incomplete_dialogue"

    base_valuable, base_score, base_reason = evaluate_chatgpt_session_value(messages, title=title)
    full_text = f"{title}\n" + "\n".join(str(m.get("content") or "") for m in messages)
    total_chars = len(full_text)

    substantive_tools = sum(
        1
        for t in tool_observations
        if t.get("target_files") or t.get("command_summary") or not t.get("succeeded", True)
    )
    tool_bonus = min(substantive_tools * 0.1, 0.35)
    final_score = round(min(base_score + tool_bonus, 1.0), 2)

    if total_chars < 280:
        return False, False, final_score, "too_short"

    experience_worthy = base_valuable or (final_score >= 0.25 and total_chars >= 300)
    if not experience_worthy:
        return False, False, final_score, base_reason

    archive_worthy = total_chars >= 380 and (
        final_score >= 0.35 or substantive_tools >= 2 or len(user_msgs) >= 2
    )
    reason = "valuable_engineering_session" if archive_worthy else "experience_only_short_session"
    return True, archive_worthy, final_score, reason


def resolve_archive_project(
    *,
    explicit_project: str,
    repo_root: str,
    cwd: str,
    workspace_roots: list[str],
    messages: list[dict[str, Any]],
    tool_observations: list[dict[str, Any]],
    title: str,
    sticky_project: str,
    config: DaemonConfig,
) -> str:
    """Resolve canonical TM project name even when a worktree directory was deleted."""
    if explicit_project and explicit_project.strip() and explicit_project.strip() != "default":
        canon_explicit = canonicalize_project_name(explicit_project.strip())
        if canon_explicit and canon_explicit not in ("*", "all"):
            return canon_explicit

    candidate_roots: list[str] = []
    worktree_fallbacks: list[str] = []
    for r in [repo_root, cwd, *(workspace_roots or [])]:
        raw_r = str(r or "").strip()
        if not raw_r:
            continue
        wt_match = _WORKTREE_REPO_RE.search(raw_r.replace("\\", "/") + "/")
        if wt_match:
            wt_repo = canonicalize_project_name(wt_match.group(1))
            if wt_repo and wt_repo not in worktree_fallbacks:
                worktree_fallbacks.append(wt_repo)
            # Only pass worktree path to filesystem resolver if directory still exists on disk;
            # otherwise infer_project_name would fall back to the branch slug basename!
            if not Path(raw_r).exists():
                continue
        if raw_r not in candidate_roots:
            candidate_roots.append(raw_r)

    target_files: list[str] = []
    for obs in tool_observations:
        for tf in obs.get("target_files") or []:
            if tf and tf not in target_files:
                target_files.append(tf)

    first_prompt = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
    resolved, _ = _resolve_project_with_meta(
        candidate_roots,
        config,
        prompt=f"{title}\n{first_prompt[:1000]}",
        target_files=target_files,
        sticky_project=sticky_project,
    )
    if resolved and resolved != "default":
        return resolved

    if worktree_fallbacks:
        return worktree_fallbacks[0]

    for path_str in candidate_roots:
        name = Path(path_str.rstrip("/")).name
        if name and name not in ("/", ".", "worktrees", "workspace"):
            canon = canonicalize_project_name(name)
            if canon:
                return canon

    known_projects = [pm.name for pm in (getattr(config, "projects", None) or []) if pm.name]
    inferred = infer_project_from_chatgpt_session(
        messages,
        title=title,
        known_projects=known_projects,
        default_project=sticky_project if sticky_project != "default" else "",
    )
    if inferred and inferred not in ("chatgpt", "default"):
        return canonicalize_project_name(inferred) or inferred
    return "default"


def build_archive_digest_input(
    messages: list[dict[str, Any]],
    tool_observations: list[dict[str, Any]],
    *,
    max_chars: int = 16000,
) -> tuple[str, str]:
    """Build (llm_digest, raw_conversation) preserving both initial context and final resolution."""
    dialogue_blocks: list[str] = []
    for idx, msg in enumerate(messages, start=1):
        role_label = "User" if msg.get("role") == "user" else "Assistant"
        dialogue_blocks.append(f"[{idx}] {role_label}:\n{msg.get('content', '')}")

    traj_lines: list[str] = []
    if tool_observations:
        traj_lines.append("[Tool Execution Trajectory]:")
        for obs in tool_observations[:40]:
            tname = obs.get("tool_name", "tool")
            status = "OK" if obs.get("succeeded", True) else f"FAIL(exit={obs.get('exit_code')})"
            files_str = ", ".join(obs.get("target_files") or [])
            cmd_str = obs.get("command_summary") or ""
            detail = " | ".join(p for p in (cmd_str, files_str) if p)
            line = f"- {tname} [{status}]: {detail}" if detail else f"- {tname} [{status}]"
            if obs.get("error_excerpt"):
                line += f" (error: {str(obs['error_excerpt'])[:160]})"
            traj_lines.append(line)

    traj_block = "\n".join(traj_lines)
    full_dialogue = "\n\n".join(dialogue_blocks)
    raw_conversation = (f"{full_dialogue}\n\n{traj_block}".strip() if traj_block else full_dialogue)[:600_000]

    traj_budget = min(len(traj_block), 2500)
    dialogue_budget = max(2000, max_chars - traj_budget - 120)

    if len(full_dialogue) <= dialogue_budget:
        trimmed_dialogue = full_dialogue
    else:
        head_budget = int(dialogue_budget * 0.35)
        tail_budget = dialogue_budget - head_budget - 60
        trimmed_dialogue = (
            f"{full_dialogue[:head_budget].rstrip()}\n\n"
            "... [中间探索过程已省略，保留首尾核心上下文与最终方案] ...\n\n"
            f"{full_dialogue[-tail_budget:].lstrip()}"
        )

    digest = f"{trimmed_dialogue}\n\n{traj_block}".strip() if traj_block else trimmed_dialogue
    return digest, raw_conversation


def _sanitize_tags(raw_tags: Any) -> list[str]:
    tags: list[str] = []
    if isinstance(raw_tags, list):
        for item in raw_tags:
            cleaned = re.sub(r"[^a-z0-9._-]+", "-", str(item or "").strip().lower()).strip("-")
            if cleaned and len(cleaned) <= 50 and cleaned not in tags:
                tags.append(cleaned)
    for builtin in ("session-archive", "auto-archive"):
        if builtin not in tags:
            tags.append(builtin)
    return tags[:20]


async def _call_archive_llm(
    *,
    project: str,
    session_title: str,
    digest: str,
    config: DaemonConfig,
) -> dict[str, Any]:
    """Call configured LLM (with fallback model) to synthesize structured archive fields."""
    ref_cfg = config.refinement
    if not ref_cfg.base_url or not await _llm_api_reachable(ref_cfg.base_url, timeout=3.0):
        raise RuntimeError(f"LLM API unreachable ({ref_cfg.base_url})")

    date_str = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")
    prompt_text = _SESSION_ARCHIVE_PROMPT.format(
        project=project,
        date_str=date_str,
        session_title=session_title or "(无标题会话)",
        digest=digest,
    )
    llm_messages = [
        {
            "role": "system",
            "content": "You are a senior engineering session archivist. Output valid JSON only.",
        },
        {"role": "user", "content": prompt_text},
    ]

    models_to_try = [ref_cfg.model]
    if ref_cfg.fallback_model and ref_cfg.fallback_model != ref_cfg.model:
        models_to_try.append(ref_cfg.fallback_model)

    api_key = os.environ.get(ref_cfg.api_key_env, "") or None
    last_err: Exception | None = None
    for model in models_to_try:
        for attempt in range(max(0, ref_cfg.max_retries) + 1):
            try:
                raw_text = await call_llm_openai(
                    llm_messages,
                    model=model,
                    base_url=ref_cfg.base_url,
                    api_key=api_key,
                    timeout=max(float(ref_cfg.timeout), 45.0),
                    temperature=0.2,
                    caller="session_archive",
                )
                parsed = _extract_json(raw_text)
                if isinstance(parsed, dict):
                    return parsed
            except (LLMParseError, Exception) as err:
                last_err = err
                logger.warning(
                    "[ARCHIVE] LLM synthesis attempt %d failed (model=%s): %s",
                    attempt + 1,
                    model,
                    err,
                )
                if attempt < ref_cfg.max_retries:
                    await asyncio.sleep(1.0)

    raise last_err or RuntimeError("Archive LLM synthesis failed")


async def synthesize_and_upsert_archive(
    *,
    scope_ref: str,
    session_id: str,
    project: str,
    session_title: str,
    messages: list[dict[str, Any]],
    tool_observations: list[dict[str, Any]],
    content_hash: str,
    existing_archive_title: str,
    config: DaemonConfig,
    sink: TMSink,
    buf: ConversationBuffer,
) -> dict[str, Any]:
    """Synthesize L0/L1/L2 session archive and persist via ``sink.archive_upsert``."""
    digest, raw_conversation = build_archive_digest_input(
        messages,
        tool_observations,
        max_chars=max(int(getattr(config.refinement, "max_input_chars", 6000)) * 2, 14000),
    )

    try:
        synthesized = await _call_archive_llm(
            project=project,
            session_title=session_title,
            digest=digest,
            config=config,
        )
    except Exception as err:
        logger.warning("[ARCHIVE] Synthesis deferred for %s: %s", scope_ref, err)
        await buf.upsert_archive_record(
            scope_ref=scope_ref,
            session_id=session_id,
            project=project,
            content_hash="",
            status="retry_needed",
        )
        return {"status": "retry_needed", "error": str(err)}

    should_archive = bool(synthesized.get("should_archive", True))
    if not should_archive:
        skip_reason = str(synthesized.get("reason") or "llm_rejected_low_value")[:200]
        logger.info("[ARCHIVE] LLM skipped session archive for %s: %s", scope_ref, skip_reason)
        await buf.upsert_archive_record(
            scope_ref=scope_ref,
            session_id=session_id,
            project=project,
            content_hash=content_hash,
            status="skipped_low_value",
        )
        return {"status": "skipped_low_value", "reason": skip_reason}

    date_str = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d")
    raw_title = str(synthesized.get("title") or "").strip()
    if existing_archive_title:
        # Preserve existing title on re-archive so ON CONFLICT (title, project) updates in-place!
        final_title = existing_archive_title[:500]
    elif raw_title and len(raw_title) >= 6:
        final_title = raw_title[:500]
    else:
        fallback_topic = (session_title or "技术研发会话").strip()[:80]
        final_title = f"会话归档 {date_str} — {fallback_topic}"[:500]

    solution_doc = str(synthesized.get("solution_doc") or "").strip()
    if len(solution_doc) < 80:
        solution_doc = f"## 会话摘要\n\n{digest[:12000]}"
    solution_doc = solution_doc[:60_000]

    overview = str(synthesized.get("overview") or "").strip()[:3_900] or None
    value_summary = str(synthesized.get("value_summary") or "").strip()[:480] or None
    conversation_summary = str(synthesized.get("conversation_summary") or "").strip()[:6_000] or None
    tags = _sanitize_tags(synthesized.get("tags"))

    # Link high-similarity experiences from the same project if already refined
    linked_ids: list[str] = []
    try:
        hits = await sink.recall(
            query=f"{final_title}\n{value_summary or ''}"[:400],
            project=project,
            max_results=3,
        )
        for hit in hits or []:
            if isinstance(hit, dict) and float(hit.get("similarity") or 0.0) >= 0.82:
                hid = str(hit.get("id") or "").strip()
                if hid and hid not in linked_ids:
                    linked_ids.append(hid)
    except Exception:
        logger.debug("[ARCHIVE] Recall for linked experiences failed (non-critical)", exc_info=True)

    upsert_res = await sink.archive_upsert(
        title=final_title,
        solution_doc=solution_doc,
        content_type="session_archive",
        value_summary=value_summary,
        tags=tags,
        overview=overview,
        conversation_summary=conversation_summary,
        raw_conversation=raw_conversation,
        linked_experience_ids=linked_ids or None,
        project=project,
        scope="session",
        scope_ref=scope_ref,
    )

    if isinstance(upsert_res, dict) and upsert_res.get("error"):
        err_msg = str(upsert_res.get("message") or "archive_upsert error")
        logger.warning("[ARCHIVE] archive_upsert failed for %s: %s", scope_ref, err_msg)
        await buf.upsert_archive_record(
            scope_ref=scope_ref,
            session_id=session_id,
            project=project,
            content_hash="",
            status="failed",
        )
        return {"status": "failed", "error": err_msg}

    archive_id = str(upsert_res.get("archive_id") or "")
    action = str(upsert_res.get("action") or "created")
    await buf.upsert_archive_record(
        scope_ref=scope_ref,
        session_id=session_id,
        project=project,
        content_hash=content_hash,
        archive_id=archive_id,
        archive_title=final_title,
        status="archived",
    )
    logger.info(
        "[ARCHIVE] %s session archive id=%s scope_ref=%s project=%s title=%s",
        action,
        archive_id[:8] if archive_id else "?",
        scope_ref,
        project,
        final_title[:60],
    )
    return {
        "status": "archived",
        "action": action,
        "archive_id": archive_id,
        "title": final_title,
        "project": project,
    }


async def process_session_archive(
    *,
    input_data: dict[str, Any],
    config: DaemonConfig,
    sink: TMSink,
    buf: ConversationBuffer,
    background_tasks: set[asyncio.Task[Any]] | None = None,
) -> dict[str, Any]:
    """Unified entry point for ``POST /hooks/archive``."""
    conv_id = str(input_data.get("conversation_id") or "").strip()
    if not conv_id:
        return {"status": "skipped", "reason": "missing_conversation_id"}

    source = str(input_data.get("source") or "paseo").strip().lower() or "paseo"
    scope_ref = f"{source}:{conv_id}"
    title = str(input_data.get("title") or "").strip()
    force = bool(input_data.get("force", False))
    wait = bool(input_data.get("wait", False))
    extract_exp = bool(input_data.get("extract_experience", True))
    create_arch = bool(input_data.get("create_archive", True))

    messages = normalize_archive_messages(input_data.get("messages") or [])
    tool_obs = normalize_tool_observations(input_data.get("tool_observations") or [])

    # Fallback: if caller sent no messages, inspect existing ConversationBuffer rows
    existing_direct = await buf.get_session(conv_id)
    prefixed_id = conv_id if conv_id.startswith(f"{source}-") else f"{source}-{conv_id}"
    base_session_id = conv_id if existing_direct is not None else prefixed_id

    if not messages:
        buffered_msgs = await buf.get_messages(base_session_id)
        messages = normalize_archive_messages(buffered_msgs)
    if not tool_obs:
        tool_obs = normalize_tool_observations(await buf.get_tool_observations(base_session_id))

    from team_memory.utils.query_noise import is_automated_observer_prompt, is_system_helper_session

    if is_system_helper_session(title, project=str(input_data.get("project") or "")) or any(
        is_automated_observer_prompt(str(m.get("content") or ""))
        for m in messages
        if m.get("role") == "user"
    ):
        return {
            "status": "ignored_observer",
            "reason": "automated_observer_session",
            "scope_ref": scope_ref,
            "session_id": base_session_id,
            "experience_queued": False,
            "archive_queued": False,
        }

    content_hash = compute_session_content_hash(messages, tool_obs)
    existing_record = await buf.get_archive_record(scope_ref)
    if (
        not force
        and existing_record is not None
        and existing_record.get("content_hash") == content_hash
        and existing_record.get("status") in ("archived", "skipped_low_value", "experience_only")
    ):
        return {
            "status": "already_processed",
            "scope_ref": scope_ref,
            "session_id": existing_record.get("session_id", base_session_id),
            "archive_id": existing_record.get("archive_id", ""),
            "project": existing_record.get("project", "default"),
        }

    sticky_proj = ""
    existing_sess = existing_direct or await buf.get_session(base_session_id)
    if isinstance(existing_sess, dict):
        sticky_proj = str(existing_sess.get("project") or "")

    project = resolve_archive_project(
        explicit_project=str(input_data.get("project") or ""),
        repo_root=str(input_data.get("repo_root") or ""),
        cwd=str(input_data.get("cwd") or ""),
        workspace_roots=list(input_data.get("workspace_roots") or []),
        messages=messages,
        tool_observations=tool_obs,
        title=title,
        sticky_project=sticky_proj,
        config=config,
    )

    exp_worthy, arch_worthy, score, gate_reason = evaluate_archive_worthiness(
        messages,
        tool_obs,
        title=title,
    )
    if not exp_worthy:
        await buf.upsert_archive_record(
            scope_ref=scope_ref,
            session_id=base_session_id,
            project=project,
            content_hash=content_hash,
            status="skipped_low_value",
        )
        return {
            "status": "skipped",
            "reason": gate_reason,
            "score": score,
            "scope_ref": scope_ref,
            "project": project,
        }

    queued_segments: list[str] = []
    if extract_exp:
        segments = split_into_topic_segments(messages, max_turns_per_segment=10, max_chars_per_segment=14000)
        for seg_idx, seg_msgs in enumerate(segments):
            if len(segments) > 1:
                seg_ok, _seg_score, _ = evaluate_chatgpt_session_value(seg_msgs, title=title)
                if not seg_ok:
                    continue
            seg_session_id = base_session_id if seg_idx == 0 else f"{base_session_id}-s{seg_idx + 1}"
            prev_sess = await buf.get_session(seg_session_id)
            prev_count = await buf.count_messages(seg_session_id)

            await buf.ensure_session(seg_session_id, project, force_update_project=(project != "default"))
            for m_idx, msg in enumerate(seg_msgs):
                role = str(msg.get("role") or "user")
                text = str(msg.get("content") or "")
                if m_idx == 0 and title and role == "user" and title.lower() not in text.lower():
                    text = f"[Session Title: {title}]\n{text}"
                await buf.add_message(seg_session_id, role, text, project=project)

            if seg_idx == 0 and tool_obs:
                existing_obs = await buf.get_tool_observations(seg_session_id)
                if not existing_obs:
                    for obs in tool_obs[:40]:
                        await buf.add_tool_observation(
                            seg_session_id,
                            obs["tool_name"],
                            command_summary=obs.get("command_summary", ""),
                            target_files=obs.get("target_files"),
                            exit_code=obs.get("exit_code"),
                            error_excerpt=obs.get("error_excerpt", ""),
                            succeeded=obs.get("succeeded", True),
                            project=project,
                        )

            new_count = await buf.count_messages(seg_session_id)
            prev_status = str((prev_sess or {}).get("status") or "active")
            has_new_messages = new_count > prev_count
            if force or prev_status in ("active", "skipped") or has_new_messages:
                await buf.mark_needs_refinement(seg_session_id)
                queued_segments.append(seg_session_id)

        try:
            await _try_extract_personal_memory(
                base_session_id,
                buf,
                config,
                min_new_messages=1,
                project=project,
            )
        except Exception:
            logger.debug("[ARCHIVE] Personal memory flush failed (non-critical)", exc_info=True)

    should_run_archive = create_arch and arch_worthy
    if not should_run_archive:
        await buf.upsert_archive_record(
            scope_ref=scope_ref,
            session_id=base_session_id,
            project=project,
            content_hash=content_hash,
            status="experience_only",
        )
        return {
            "status": "accepted",
            "scope_ref": scope_ref,
            "session_id": base_session_id,
            "project": project,
            "score": score,
            "experience_queued": bool(queued_segments),
            "queued_segments": queued_segments,
            "archive_queued": False,
            "archive_reason": gate_reason if not arch_worthy else "disabled",
        }

    existing_archive_title = str((existing_record or {}).get("archive_title") or "")
    await buf.upsert_archive_record(
        scope_ref=scope_ref,
        session_id=base_session_id,
        project=project,
        content_hash="",
        archive_title=existing_archive_title,
        status="archiving",
    )

    coro = synthesize_and_upsert_archive(
        scope_ref=scope_ref,
        session_id=base_session_id,
        project=project,
        session_title=title,
        messages=messages,
        tool_observations=tool_obs,
        content_hash=content_hash,
        existing_archive_title=existing_archive_title,
        config=config,
        sink=sink,
        buf=buf,
    )

    if wait:
        archive_res = await coro
        return {
            "status": "completed",
            "scope_ref": scope_ref,
            "session_id": base_session_id,
            "project": project,
            "score": score,
            "experience_queued": bool(queued_segments),
            "queued_segments": queued_segments,
            "archive_queued": True,
            "archive_result": archive_res,
        }

    task = asyncio.create_task(coro)
    if background_tasks is not None:
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)

    return {
        "status": "accepted",
        "scope_ref": scope_ref,
        "session_id": base_session_id,
        "project": project,
        "score": score,
        "experience_queued": bool(queued_segments),
        "queued_segments": queued_segments,
        "archive_queued": True,
    }
