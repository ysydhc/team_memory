"""Antigravity PreInvocation hook — retrieves L1 memory summaries before model invocation.

Input (from Antigravity stdin):
  {
    "conversationId": "...",
    "workspacePaths": ["/path/to/workspace"],
    "transcriptPath": ".../transcript.jsonl",
    "modelName": "..."
  }

Output:
  {"injectSteps": [{"ephemeralMessage": "<L1 progressive context>"}]} or {}
"""

from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path

from team_memory.daemon.refinement.query_noise import classify_noise_rule
from team_memory.hooks.core.daemon_http import post_hook
from team_memory.hooks.core.output import print_antigravity_ephemeral_message, print_empty
from team_memory.hooks.core.stdin import parse_stdin_json
from team_memory.hooks.core.transcript import (
    inspect_antigravity_turn_state,
    resolve_antigravity_transcript_path,
)
from team_memory.hooks.platforms.antigravity import (
    extract_antigravity_prompt,
    extract_antigravity_workspaces,
)

_CONFIRMATION_WORDS = frozenset({
    "好", "好的", "好的继续", "继续", "继续吧", "继续下一个", "下一个", "接着来",
    "可以", "行", "行吧", "行了", "可以继续", "没问题", "收到", "好的收到", "收到好的",
    "好的好的", "确认", "同意", "明白", "明白了", "知道", "知道了", "了解",
    "开始", "开始吧", "干吧", "执行", "pass", "ok", "okay", "yes", "y",
    "go", "proceed", "continue", "next", "done", "ack", "k",
})

_NOISE_PREFIXES = (
    "review the conversation above and update the skill library",
    "review the conversation above and consider saving to memory",
    "[note: model was just switched",
    "[工作区锁定:",
    "comments on artifact uri:",
    "the following is the codex agent history",
    "the following is a summary of the conversation history",
    "<context_summary>",
    "[genui] your last reply has",
    "auth token:",
    "eyj0exaioijkv1qilcjalgc",
    "traceback (most recent call last):",
    "fast-syntax-check failed on ",
    "diff --git ",
    "当前所有工具调用均被",
    "ios clang syntax check failed",
    "/compact",
    "/clear",
    "/reset",
    "/restart",
    "/exit",
    "/quit",
    "/help",
)

_PYTEST_SESSION_HEADER_RE = re.compile(r"^={3,}\s*test session starts\b", re.IGNORECASE)
_META_SESSION_RE = re.compile(
    r"^(本会话|当前会话|这次会话|本次会话)(做了什么|还有哪些|还要哪些|有哪些|未完成|完成了什么|工作总结|总结)",
)
_BARE_PROJECT_OR_TICKET_RE = re.compile(
    r"^(?:[a-z][a-z0-9_-]{1,30}|[a-z][a-z0-9_-]{1,20}-\d{2,6}(?:\s+[a-z][a-z0-9_-]{1,30})?)$",
    re.IGNORECASE,
)


def is_noise_prompt(prompt: str) -> bool:
    """Check if the user prompt is trivial noise that should bypass memory recall (0ms filter)."""
    if not prompt:
        return True

    # Strip <USER_REQUEST> tags if present
    cleaned = prompt
    for tag in ("<USER_REQUEST>", "</USER_REQUEST>", "<user_request>", "</user_request>"):
        cleaned = cleaned.replace(tag, "")
    cleaned = cleaned.strip()
    if not cleaned or len(cleaned) <= 3:
        return True

    # Punctuation-stripped normalized text
    norm = re.sub(r"[\s\.,!?;:，。！？；：、~_`\-\(\)\[\]]+", "", cleaned).lower()
    if not norm or norm in _CONFIRMATION_WORDS:
        return True

    # Meta prompts & system injections that don't need recall
    lower_cleaned = cleaned.lower()
    if any(lower_cleaned.startswith(p) for p in _NOISE_PREFIXES):
        return True

    if _PYTEST_SESSION_HEADER_RE.match(cleaned):
        return True

    if len(cleaned) <= 60 and _META_SESSION_RE.match(cleaned):
        return True

    if _BARE_PROJECT_OR_TICKET_RE.match(cleaned) and ("_" in cleaned or "-" in cleaned):
        return True

    # Pure single file path or token without natural query
    if (
        (cleaned.startswith("/") or cleaned.startswith("file://") or re.match(r"^[\w\.\-]+/[\w\.\-\/]+$", cleaned))
        and " " not in cleaned
        and len(cleaned) < 300
    ):
        return True

    # Shell commands or command pipelines (e.g., "cd ... && git ...", "make test")
    _shell_starts = (
        "cd ", "git ", "make ", "docker ", "npm ", "pnpm ", "yarn ",
        "cargo ", "python ", "pytest ", "brew ", "curl ", "ssh ", "ls ", "cat "
    )
    _question_markers = ("?", "？", "为什么", "怎么", "如何", "怎样", "请问")
    if cleaned.startswith(_shell_starts) and not any(q in cleaned for q in _question_markers):
        return True

    if classify_noise_rule(cleaned) is not None:
        return True

    return False


def _already_processed_turn(conversation_id: str, prompt: str) -> bool:
    """Return True if this (conversation_id, prompt) was already sent in the current turn."""
    if not conversation_id or not prompt:
        return False
    try:
        safe_id = "".join(c for c in conversation_id if c.isalnum() or c in "-_")[:64]
        state_path = Path(tempfile.gettempdir()) / f"tm-agy-preinv-{safe_id}.txt"
        digest = hashlib.sha256(prompt.encode("utf-8", errors="ignore")).hexdigest()[:24]
        if state_path.is_file() and state_path.read_text(encoding="utf-8").strip() == digest:
            return True
        state_path.write_text(digest, encoding="utf-8")
    except Exception:
        pass
    return False


def main() -> None:
    input_data = parse_stdin_json()
    if not input_data:
        print_empty()
        return

    conversation_id = input_data.get("conversationId") or input_data.get("conversation_id") or ""

    transcript_path = resolve_antigravity_transcript_path(
        input_data.get("transcriptPath") or input_data.get("transcript_path") or "",
        conversation_id,
    )
    has_transcript_file = bool(transcript_path and Path(transcript_path).is_file())
    last_user_step_idx = -1
    tail_prompt = ""

    if has_transcript_file:
        # In Antigravity, PreInvocation fires before EVERY planner step in a tool loop,
        # and stdin `lastUserInput` stays populated throughout all mid-turn steps.
        # Fast O(1) tail inspection skips mid-turn planner steps in <1ms without full parse.
        has_assistant_after_user, last_user_step_idx, tail_prompt = inspect_antigravity_turn_state(
            transcript_path
        )
        if has_assistant_after_user:
            print_empty()
            return

    prompt = extract_antigravity_prompt(input_data) or tail_prompt
    if not prompt or is_noise_prompt(prompt):
        print_empty()
        return

    # Dedup repeated PreInvocation triggers within the same user turn step while
    # allowing identical user text in a subsequent turn (new step_index) to run.
    if has_transcript_file:
        dedup_key = f"{last_user_step_idx}:{prompt}"
        if _already_processed_turn(conversation_id, dedup_key):
            print_empty()
            return
    elif "lastUserInput" in input_data or "last_user_input" in input_data:
        if _already_processed_turn(conversation_id, prompt):
            print_empty()
            return

    workspace_roots = extract_antigravity_workspaces(input_data, prompt=prompt)
    payload = {
        "conversation_id": conversation_id,
        "prompt": prompt,
        "workspace_roots": workspace_roots,
        "source_platform": "antigravity",
    }

    try:
        resp = post_hook("before_prompt", payload)
        result = resp.json()
        l1_context = result.get("l1_context") or result.get("context") or ""
        if l1_context:
            print_antigravity_ephemeral_message(l1_context)
        else:
            print_empty()
    except Exception:
        print_empty()


if __name__ == "__main__":
    main()
